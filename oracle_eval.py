"""
Диагностика памяти Engram (mem_mode=kv) на естественном тексте: выбор роутера против оракула.
Оракул для чанка j берёт до K чанков вне окна, где раньше встречались редкие токены, которые чанку j
предстоит предсказать (верхняя граница качества выбора). Если с оракулом loss дальних повторов падает —
проблема в выборе; если нет — модель не научилась пользоваться памятью.

  python oracle_eval.py --ckpt runs/mx_engram_kv13/state.pt --val data/mix_val_code.bin --ctx 4096 --n 4
"""
import argparse, json, os
import numpy as np
import torch
from eval_domains import load, prev_dist, nll_tokens, BUCKETS


def oracle_table(x, C, W, K, common):
    """x [T+1] -> sel [nC,nC] (bool)."""
    T = len(x) - 1
    nC = T // C
    sel = np.zeros((nC, nC), bool)
    last = {}
    occ = {}
    for i, t in enumerate(x[:T].tolist()):
        occ.setdefault(t, []).append(i)
    for j in range(nC):
        tg = x[j * C + 1:(j + 1) * C + 1].tolist()
        score = {}
        for t in tg:
            if t in common:
                continue
            for p in occ.get(t, []):
                i = p // C
                if i <= j - W:
                    score[i] = score.get(i, 0) + 1
        for i in sorted(score, key=lambda i: (-score[i], -i))[:K]:
            sel[j, i] = True
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096]); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--common", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda"
    m = load(a.ckpt, dev)
    base = m._orig_mod if hasattr(m, "_orig_mod") else m
    C, W, K = m.cfg.chunk, m.cfg.window_chunks, m.cfg.top_k
    res = []
    for vpath in a.val:
        dom = os.path.splitext(os.path.basename(vpath))[0].replace("mix_val_", "")
        val = np.memmap(vpath, dtype=np.uint16, mode="r")
        common = set(np.argsort(np.bincount(val, minlength=50304))[::-1][:a.common].tolist())
        for ctx in a.ctx:
            g = np.random.default_rng(a.seed + ctx)
            segs = [val[s:s + ctx + 1].astype(np.int64) for s in g.integers(0, len(val) - ctx - 1, a.n)]
            D = np.concatenate([prev_dist(s[1:]) for s in segs])
            R = np.concatenate([np.array([t not in common for t in s[1:].tolist()]) for s in segs])
            for mode in ("router", "oracle"):
                N = []
                for s in segs:
                    m.oracle_sel = torch.from_numpy(oracle_table(s, C, W, K, common))[None].to(dev) if mode == "oracle" else None
                    nl, _ = nll_tokens(m, s, dev); N.append(nl)
                N = np.concatenate(N)
                rep = {}
                for name, lo, hi in BUCKETS:
                    sl = R & ((D == -1) if lo < 0 else ((D >= lo) & (D < hi)))
                    if sl.sum() >= 50:
                        rep[name] = round(float(N[sl].mean()), 3)
                r = dict(domain=dom, ctx=ctx, sel=mode, nll=round(float(N.mean()), 4), rep=rep)
                print(json.dumps(r), flush=True); res.append(r)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
