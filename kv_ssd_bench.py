"""
Перечитывание: пересчёт K/V чанка (как раньше) против загрузки K/V, сохранённых при префилле,
из RAM хоста или с SSD (cold: страницы сброшены из кэша ОС, чтение реально идёт с диска).

  python kv_ssd_bench.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin \
      --ctx 16384 32768 --kv_dir /path/on/ssd

Меряет NLL (качество не должно упасть), время префилла и генерации, долю времени на перечитывание,
объём на диске; passkey через пошаговый инференс.
"""
import argparse, json, os, sys, time
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

from convert_hf import load
from engram.qwen import QwenEngramState, qwen_step


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def _warn_if_ram_fs(kv_dir):
    ap_dir = os.path.abspath(kv_dir)
    if os.path.exists("/proc/mounts"):
        best_mp, best_fs = "", ""
        with open("/proc/mounts", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    mp, fs = parts[1], parts[2]
                    if ap_dir == mp or ap_dir.startswith(mp.rstrip("/") + "/") or mp == "/":
                        if len(mp) >= len(best_mp):
                            best_mp, best_fs = mp, fs
        if best_fs in ("tmpfs", "ramfs"):
            print(f"WARNING: --kv_dir {kv_dir} is on {best_fs} ({best_mp}), disk benchmarks will measure RAM!",
                  file=sys.stderr, flush=True)
            return
    if kv_dir.startswith("/tmp"):
        print(f"WARNING: --kv_dir {kv_dir} is under /tmp (often tmpfs/RAM); pass an SSD path for disk benchmarks.",
              file=sys.stderr, flush=True)


@torch.no_grad()
def run(m, x, mode, a, decode=0, compute_nll=True):
    """x [1,T+1]. Префилл T токенов блоками, затем decode шагов по одному токену."""
    T = x.shape[1] - 1
    kv_path = os.path.join(a.kv_dir, f"kv_{os.getpid()}.bin")
    st = QwenEngramState(m, 1, a.device, capacity=T // m.c.chunk + decode // m.c.chunk + 8, rr_cache=a.rr_cache,
                         kv_store=None if mode == "recompute" else mode.split("-")[0],
                         kv_path=kv_path, kv_cold=mode.endswith("cold"), kv_direct_io=a.direct_io)
    try:
        t_pre = 0.0
        nll = [] if compute_nll else None
        preds = []
        lo = None
        for i in range(0, T, a.block):
            sync(a.device); t0 = time.perf_counter()
            lo = qwen_step(st, x[:, i:i + a.block])
            sync(a.device); t_pre += time.perf_counter() - t0
            preds.append(lo[0].argmax(-1))
            if compute_nll:
                nll.append(F.cross_entropy(lo[0].float(), x[0, i + 1:i + 1 + lo.shape[1]], reduction="none"))
        rr_pre, n_pre = st.t_reread, st.n_reread
        nll_cat = torch.cat(nll) if compute_nll else None
        pred_cat = torch.cat(preds)
        res = dict(mode=mode, ctx=T, nll=round(nll_cat.mean().item(), 4) if compute_nll else None,
                   prefill_s=round(t_pre, 1), prefill_tok_s=round(T / max(t_pre, 1e-9), 1),
                   prefill_reread_s=round(rr_pre, 2), prefill_rereads=n_pre)
        if decode:
            tok = lo[:, -1:].argmax(-1)
            sync(a.device); t0 = time.perf_counter()
            for _ in range(decode):
                tok = qwen_step(st, tok)[:, -1:].argmax(-1)
            sync(a.device); t_dec = time.perf_counter() - t0
            res |= dict(decode_ms_tok=round(1000 * t_dec / decode, 2),
                        decode_reread_ms_tok=round(1000 * (st.t_reread - rr_pre) / decode, 2),
                        decode_rereads=st.n_reread - n_pre)
        res |= dict(vram_state_MB=round(st.vram_state_bytes() / 2**20, 1))
        if st.kv is not None:
            res |= dict(kv_store_MB=round(st.kv.stored_bytes() / 2**20, 1), kv_chunk_MB=round(st.kv.nbytes / 2**20, 2),
                        kv_read_MB_s=round(st.kv.bytes_read / 2**20 / max(st.kv.t_read, 1e-9), 0))
        return res, nll_cat, pred_cat
    finally:
        if getattr(st, "kv", None) is not None and hasattr(st.kv, "close"):
            st.kv.close()
        if hasattr(st.store, "close"):
            st.store.close()
        del st
        if mode.startswith("disk") and os.path.exists(kv_path):
            os.unlink(kv_path)


@torch.no_grad()
def passkey(m, a, tok, data, modes):
    g = np.random.default_rng(a.seed + 5)
    hits = {k: 0 for k in modes}
    for _ in range(a.passkey_n):
        key = str(g.integers(10000, 99999))
        needle = tok.encode(f" The secret pass key is {key}. Remember it: {key}. ").ids
        q = tok.encode(" What is the secret pass key? The secret pass key is").ids
        ans = tok.encode(f" {key}").ids
        n_fill = a.passkey_ctx - len(needle) - len(q) - len(ans)
        if n_fill <= 0:
            raise ValueError(f"passkey_ctx={a.passkey_ctx} too small for prompt+needle")
        if len(data) <= n_fill + 1:
            raise ValueError(f"data length {len(data)} too small for n_fill={n_fill}")
        s0 = int(g.integers(0, len(data) - n_fill - 1))
        fill = data[s0:s0 + n_fill].astype(np.int64).tolist()
        p = int(g.uniform(0.1, 0.9) * n_fill)
        seq = fill[:p] + needle + fill[p:] + q + ans
        x = torch.tensor(seq + [0], device=a.device)[None]
        a0 = len(seq) - len(ans)
        for mode in modes:
            _, _, preds = run(m, x, mode, a, compute_nll=False)
            hits[mode] += int(preds[a0 - 1:a0 - 1 + len(ans)].tolist() == ans)
    return {k: v / a.passkey_n for k, v in hits.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter"); ap.add_argument("--data", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[16384, 32768]); ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--decode", type=int, default=64); ap.add_argument("--rr_cache", type=int, default=8)
    ap.add_argument("--modes", nargs="+", default=["recompute", "ram", "disk-cold"])
    ap.add_argument("--kv_dir", default="/tmp/engram_kv"); ap.add_argument("--mem_bias"); ap.add_argument("--reread_k", type=int)
    ap.add_argument("--direct_io", action="store_true", help="использовать O_DIRECT в KVChunkStore (Linux)")
    ap.add_argument("--passkey_n", type=int, default=0); ap.add_argument("--passkey_ctx", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out"); ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if any(mode.startswith("disk") for mode in a.modes):
        _warn_if_ram_fs(a.kv_dir)
    m = load(SimpleNamespace(model=a.model, adapter=a.adapter, device=a.device, mem_bias=a.mem_bias, reread_k=a.reread_k))
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    g = np.random.default_rng(a.seed)
    # Короткий прогрев CUDA/ядер перед замерами
    warm_len = min(len(data) - 1, max(2 * m.c.chunk + 1, 256))
    if warm_len > 1:
        wx = torch.from_numpy(data[:warm_len].astype(np.int64)).to(a.device)[None]
        run(m, wx, "recompute", a, decode=min(a.decode, 4), compute_nll=False)
    with (open(a.out, "a", encoding="utf-8") if a.out else nullcontext()) as out:
        for ctx in a.ctx:
            if len(data) <= ctx + 2:
                raise ValueError(f"data length {len(data)} too small for ctx={ctx}")
            s0 = int(g.integers(0, len(data) - ctx - 2))
            x = torch.from_numpy(data[s0:s0 + ctx + 1].astype(np.int64)).to(a.device)[None]
            for mode in a.modes:
                r, _, _ = run(m, x, mode, a, decode=a.decode)
                print(json.dumps(r), flush=True)
                if out:
                    out.write(json.dumps(r) + "\n"); out.flush()
        if a.passkey_n:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
            r = dict(passkey_ctx=a.passkey_ctx, n=a.passkey_n, **passkey(m, a, tok, data, a.modes))
            print(json.dumps(r), flush=True)
            if out:
                out.write(json.dumps(r) + "\n"); out.flush()
    print("KV_DONE", flush=True)


if __name__ == "__main__":
    main()
