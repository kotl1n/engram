"""
Бенчмарк памяти и скорости: обычный KV-кэш против Engram.

  python bench.py --analytic                       # таблица байтов для разных моделей
  python bench.py --preset small --ctx 4096 16384 65536 --backend disk
"""
import argparse, os, time, tempfile
import torch
from engram import EngramConfig, EngramLM, EngramState, step
from train import PRESETS


def fmt(b):
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if b < 1024:
            return f"{b:.1f}{u}"
        b /= 1024
    return f"{b:.1f}PB"


def _sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def analytic():
    # (имя, n_layer, n_kv_heads*head_dim, d_model) — бейзлайн с GQA, fp16
    models = [("~1B (16L, kv=512)", 16, 512, 2048), ("~8B (32L, kv=1024)", 32, 1024, 4096),
              ("~70B (80L, kv=1024)", 80, 1024, 8192)]
    C, M, dl, ds, k, W = 64, 4, PRESETS["small"]["d_latent"], 64, 8, 2
    print(f"Engram: C={C}, M={M}, d_latent={dl}, d_sig={ds}, top_k={k}\n")
    print(f"{'модель':22} {'ctx':>8} {'KV fp16':>10} | {'Engram VRAM':>12} {'Engram SSD':>11} {'сжатие':>8}")
    for name, L, kv, D in models:
        for n in [8_192, 131_072, 1_048_576]:
            full = n * L * 2 * kv * 2
            window = W * C * L * 2 * kv * 2                       # точный KV последних 2C токенов
            hot = k * M * L * 2 * kv * 2                           # спроецированная память текущего чанка
            index = (n // C) * ds * 2
            vram = window + hot + index
            ssd = (n // C) * M * dl * 2
            print(f"{name:22} {n:>8} {fmt(full):>10} | {fmt(vram):>12} {fmt(ssd):>11} {full/(vram+ssd):>7.0f}x")
    print("\nЧтение с SSD на чанк: top_k*M*d_latent*2 =", fmt(k * M * dl * 2),
          "раз в", C, "токенов (=", fmt(k * M * dl * 2 / C), "на токен)")
    print("Для сравнения, обычный offload KV на SSD 8B@128k читает", fmt(131072 * 32 * 2 * 1024 * 2), "на КАЖДЫЙ токен")


@torch.no_grad()
def measure(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    torch.manual_seed(a.seed)
    if dev == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    rows = []
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False) if a.ckpt else None
    for mode in a.modes:
        if ck is not None and "cfg" in ck:
            cfg = EngramConfig(**(ck["cfg"] | {"mode": mode}))
        else:
            cfg = EngramConfig(vocab_size=50304, mode=mode, **PRESETS[a.preset])
        model = EngramLM(cfg).to(dev, dt).eval()
        if ck is not None and mode == "engram":
            model.load_state_dict({k: v.to(dev, dt) for k, v in ck["model"].items()})
        # Прогрев перед замерами
        with tempfile.TemporaryDirectory() as wdir:
            w_st = EngramState(model, 1, dev, "device", os.path.join(wdir, "warm.npy"), capacity_chunks=8)
            try:
                wx = torch.randint(0, cfg.vocab_size, (1, min(2 * cfg.chunk, 128)), device=dev)
                w_tok = step(w_st, wx)[:, -1].argmax(-1, keepdim=True)
                for _ in range(4):
                    w_tok = step(w_st, w_tok)[:, -1].argmax(-1, keepdim=True)
                _sync(dev)
            finally:
                if w_st.store is not None and hasattr(w_st.store, "close"):
                    w_st.store.close()
                del w_st

        for n in a.ctx:
            if mode == "full" and n > a.full_max:
                rows.append((mode, n, "skip", "", "", "")); continue
            with tempfile.TemporaryDirectory() as tmpd:
                base_dir = a.disk_dir or tmpd
                os.makedirs(base_dir, exist_ok=True)
                path = os.path.join(base_dir, f"engram_{mode}_{n}.npy")
                if dev == "cuda":
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                st = EngramState(model, 1, dev, a.backend if mode == "engram" else "device", path,
                                 capacity_chunks=n // cfg.chunk + 64)
                try:
                    x = torch.randint(0, cfg.vocab_size, (1, n), device=dev)
                    _sync(dev)
                    t0 = time.perf_counter()
                    for i in range(0, n, a.prefill_block):
                        step(st, x[:, i:i + a.prefill_block])
                    _sync(dev)
                    tp = time.perf_counter() - t0
                    tok = x[:, -1:]
                    st.t_wait = 0
                    _sync(dev)
                    t0 = time.perf_counter()
                    for _ in range(a.decode):
                        tok = step(st, tok)[:, -1].argmax(-1, keepdim=True)
                    _sync(dev)
                    td = time.perf_counter() - t0
                    vram = st.vram_state_bytes()
                    stored = st.store.stored_bytes() if st.store else 0
                    peak = f" (peak {fmt(torch.cuda.max_memory_allocated())})" if dev == "cuda" else ""
                    rows.append((mode, n, fmt(vram) + peak, fmt(stored), f"{n/tp:.0f}",
                                 f"{a.decode/td:.1f}  (io wait {1e3*st.t_wait/a.decode:.2f}ms/tok)"))
                    print(rows[-1], flush=True)
                finally:
                    if st.store is not None and hasattr(st.store, "close"):
                        st.store.close()
                    del st
                    if a.disk_dir:
                        for p in (path, path + ".ids.npy"):
                            if os.path.exists(p):
                                os.unlink(p)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    print(f"\n{'mode':8} {'ctx':>8} {'state VRAM':>22} {'engrams':>9} {'prefill tok/s':>14}  decode tok/s")
    for r in rows:
        print(f"{r[0]:8} {r[1]:>8} {r[2]:>22} {r[3]:>9} {r[4]:>14}  {r[5]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analytic", action="store_true")
    ap.add_argument("--preset", default="small")
    ap.add_argument("--modes", nargs="+", default=["full", "engram"])
    ap.add_argument("--ctx", nargs="+", type=int, default=[4096, 16384])
    ap.add_argument("--backend", default="device", choices=["device", "cpu", "disk"])
    ap.add_argument("--disk_dir", default=None)
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--prefill_block", type=int, default=1024)
    ap.add_argument("--full_max", type=int, default=1 << 30)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    analytic() if a.analytic else measure(a)
