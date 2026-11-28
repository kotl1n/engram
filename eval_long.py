"""
Оценка обученных чекпоинтов на контексте длиннее обучающего через пошаговый инференс.

  python eval_long.py --ckpt runs/pg19_engram/ckpt.pt --val data/pg19_val.bin --ctx 65536 --n 4

Печатает loss по корзинам позиций, VRAM-состояние, объём энграмм и скорость.
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn.functional as F
from engram import EngramConfig, EngramLM, EngramState, step


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--backend", default="device")
    ap.add_argument("--disk_dir", default="/tmp")
    ap.add_argument("--top_k", type=int, default=0, help="переопределить top_k на инференсе")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev)
    cfg = EngramConfig(**ck["cfg"])
    if a.top_k:
        cfg.top_k = a.top_k
    model = EngramLM(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model = model.to(torch.bfloat16).eval()
    data = np.memmap(a.val, dtype=np.uint16, mode="r")
    g = np.random.default_rng(0)
    starts = g.integers(0, len(data) - a.ctx - 1, size=a.n)
    edges = [0, 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 1 << 30]
    bsum, bcnt = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    t_all, vram, stored = 0.0, 0, 0
    for s0 in starts:
        x = torch.from_numpy(data[s0:s0 + a.ctx + 1].astype(np.int64)).to(dev)[None]
        st = EngramState(model, 1, dev, a.backend, f"{a.disk_dir}/engram_eval.npy",
                         capacity_chunks=a.ctx // cfg.chunk + 8)
        (torch.cuda.synchronize() if dev=="cuda" else None); t0 = time.perf_counter()
        losses = []
        for i in range(0, a.ctx, a.block):
            lo = step(st, x[:, i:i + a.block])
            losses.append(F.cross_entropy(lo[0].float(), x[0, i + 1:i + 1 + lo.shape[1]], reduction="none"))
        (torch.cuda.synchronize() if dev=="cuda" else None); t_all += time.perf_counter() - t0
        tl = torch.cat(losses).cpu().numpy()
        for i in range(len(edges) - 1):
            seg = tl[edges[i]:edges[i + 1]]
            bsum[i] += seg.sum(); bcnt[i] += len(seg)
        vram = max(vram, st.vram_state_bytes())
        stored = st.store.stored_bytes() if st.store else 0
        del st
    res = dict(ckpt=a.ckpt, mode=cfg.mode, ctx=a.ctx, n=a.n, top_k=cfg.top_k,
               loss=float(bsum.sum() / bcnt.sum()),
               loss_by_pos={f"{edges[i]}-{min(edges[i+1], a.ctx)}": round(float(bsum[i] / bcnt[i]), 4)
                            for i in range(len(edges) - 1) if bcnt[i] > 0},
               state_vram_MB=round(vram / 2**20, 2), engrams_MB=round(stored / 2**20, 2),
               tok_per_s=round(a.n * a.ctx / t_all, 1),
               peak_alloc_MB=round((torch.cuda.max_memory_allocated() if dev=="cuda" else 0) / 2**20, 1))
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        open(a.out, "a").write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
