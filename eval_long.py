"""
Оценка обученных чекпоинтов на контексте длиннее обучающего через пошаговый инференс.

  python eval_long.py --ckpt runs/pg19_engram/ckpt.pt --val data/pg19_val.bin --ctx 65536 --n 4

Печатает loss по корзинам позиций, VRAM-состояние, объём энграмм и скорость.
"""
import argparse, json, os, tempfile, time
import numpy as np
import torch
import torch.nn.functional as F
from engram import EngramConfig, EngramLM, EngramState, step


def _sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--backend", default="device")
    ap.add_argument("--disk_dir", default=None)
    ap.add_argument("--top_k", type=int, default=0, help="переопределить top_k на инференсе")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = EngramConfig(**ck["cfg"])
    if a.top_k:
        if a.top_k < cfg.reread_k:
            raise ValueError(f"--top_k ({a.top_k}) cannot be smaller than reread_k ({cfg.reread_k})")
        cfg.top_k = a.top_k
    model = EngramLM(cfg)
    model.load_state_dict(ck["model"])
    del ck
    model = (model.to(dev, torch.bfloat16) if dev == "cuda" else model.to(dev, torch.float32)).eval()
    data = np.memmap(a.val, dtype=np.uint16, mode="r")
    if len(data) <= a.ctx + 1:
        raise ValueError(f"val length {len(data)} too small for ctx={a.ctx}")
    g = np.random.default_rng(a.seed)
    starts = g.integers(0, len(data) - a.ctx - 1, size=a.n)
    edges = [0, 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 1 << 30]
    bsum, bcnt = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    t_all, vram, stored = 0.0, 0, 0

    # Прогрев перед сбросом статистики памяти и замерами скорости
    with tempfile.TemporaryDirectory() as wdir:
        w_st = EngramState(model, 1, dev, "device", os.path.join(wdir, "warm.npy"), capacity_chunks=4)
        try:
            step(w_st, torch.zeros((1, min(a.block, max(1, cfg.chunk))), dtype=torch.long, device=dev))
            _sync(dev)
        finally:
            if w_st.store is not None and hasattr(w_st.store, "close"):
                w_st.store.close()
            del w_st

    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    for idx, s0 in enumerate(starts):
        x = torch.from_numpy(data[s0:s0 + a.ctx + 1].astype(np.int64)).to(dev)[None]
        with tempfile.TemporaryDirectory() as tmpd:
            base_dir = a.disk_dir or tmpd
            os.makedirs(base_dir, exist_ok=True)
            disk_path = os.path.join(base_dir, f"engram_eval_{idx}.npy")
            st = EngramState(model, 1, dev, a.backend, disk_path, capacity_chunks=a.ctx // cfg.chunk + 8)
            try:
                losses = []
                for i in range(0, a.ctx, a.block):
                    _sync(dev); t0 = time.perf_counter()
                    lo = step(st, x[:, i:i + a.block])
                    _sync(dev); t_all += time.perf_counter() - t0
                    losses.append(F.cross_entropy(lo[0].float(), x[0, i + 1:i + 1 + lo.shape[1]], reduction="none"))
                tl = torch.cat(losses).cpu().numpy()
                for i in range(len(edges) - 1):
                    seg = tl[edges[i]:edges[i + 1]]
                    bsum[i] += seg.sum(); bcnt[i] += len(seg)
                vram = max(vram, st.vram_state_bytes())
                stored = st.store.stored_bytes() if st.store else 0
            finally:
                if st.store is not None and hasattr(st.store, "close"):
                    st.store.close()
                del st
                if a.disk_dir:
                    for p in (disk_path, disk_path + ".ids.npy"):
                        if os.path.exists(p):
                            os.unlink(p)
    res = dict(ckpt=a.ckpt, mode=cfg.mode, ctx=a.ctx, n=a.n, top_k=cfg.top_k,
               loss=float(bsum.sum() / bcnt.sum()),
               loss_by_pos={f"{edges[i]}-{min(edges[i+1], a.ctx)}": round(float(bsum[i] / bcnt[i]), 4)
                            for i in range(len(edges) - 1) if bcnt[i] > 0},
               state_vram_MB=round(vram / 2**20, 2), engrams_MB=round(stored / 2**20, 2),
               tok_per_s=round(a.n * a.ctx / max(t_all, 1e-9), 1),
               peak_alloc_MB=round((torch.cuda.max_memory_allocated() if dev == "cuda" else 0) / 2**20, 1))
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
