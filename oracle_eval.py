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
from eval_domains import load, prev_dist, doc_mask, nll_tokens, BUCKETS


def oracle_table(x, C, W, K, common, eos_id=None):
    """x [T+1] -> sel [nC,nC] (bool)."""
    T = len(x) - 1
    nC = T // C
    sel = np.zeros((nC, nC), bool)
    doc = np.cumsum(x == eos_id) if (eos_id is not None and eos_id >= 0) else np.zeros(len(x), np.int64)
    occ = {}
    for i, t in enumerate(x[:T].tolist()):
        if eos_id is not None and eos_id >= 0 and t == eos_id:
            continue
        occ.setdefault(t, []).append(i)
    for j in range(nC):
        tg = x[j * C + 1:(j + 1) * C + 1].tolist()
        score = {}
        for k_off, t in enumerate(tg):
            if t in common:
                continue
            t_doc = doc[j * C + 1 + k_off]
            for p in occ.get(t, []):
                if doc[p] != t_doc:
                    continue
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
    ap.add_argument("--eos_id", type=int, default=50256, help="токен границы документа (-1 чтобы отключить)")
    ap.add_argument("--oracle_bias", default="router", choices=["router", "zero"],
                    help="смещение внимания для оракула: router (честное) или zero")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    torch._dynamo.reset()
    m = load(a.ckpt, a.device)
    C, W, K = m.cfg.chunk, m.cfg.window_chunks, m.cfg.top_k
    res = []
    try:
        for vpath in a.val:
            dom = os.path.splitext(os.path.basename(vpath))[0].replace("mix_val_", "")
            val = np.memmap(vpath, dtype=np.uint16, mode="r")
            minlen = max(50304, int(val.max()) + 1) if len(val) > 0 else 50304
            common = set(np.argsort(np.bincount(val, minlength=minlen))[::-1][:a.common].tolist())
            if a.eos_id >= 0:
                common.add(a.eos_id)
            for ctx in a.ctx:
                if ctx % C != 0:
                    raise ValueError(f"ctx ({ctx}) must be divisible by chunk ({C})")
                if len(val) < ctx + 2:
                    continue
                g = np.random.default_rng(a.seed + ctx)
                segs = [val[s:s + ctx + 1].astype(np.int64) for s in g.integers(0, len(val) - ctx - 1, a.n)]
                D = np.concatenate([prev_dist(s, a.eos_id)[1:] for s in segs])
                M = np.concatenate([doc_mask(s, a.eos_id) for s in segs])
                R = np.concatenate([np.array([t not in common for t in s[1:].tolist()]) for s in segs])
                for mode in ("router", "oracle"):
                    N = []
                    m.oracle_use_router_bias = (a.oracle_bias == "router") if mode == "oracle" else False
                    try:
                        for s in segs:
                            m.oracle_sel = (torch.from_numpy(oracle_table(s, C, W, K, common, a.eos_id))[None].to(a.device)
                                            if mode == "oracle" else None)
                            nl, _ = nll_tokens(m, s, a.device); N.append(nl)
                    finally:
                        m.oracle_sel = None
                        m.oracle_use_router_bias = False
                    N = np.concatenate(N)
                    rep = {}
                    for name, lo, hi in BUCKETS:
                        sl = M & R & ((D == -1) if lo < 0 else ((D >= lo) & (D < hi)))
                        if sl.sum() >= 50:
                            rep[name] = round(float(N[sl].mean()), 3)
                    r = dict(domain=dom, ctx=ctx, sel=mode, oracle_bias=a.oracle_bias if mode == "oracle" else None,
                             nll=round(float(N[M].mean()), 4), rep=rep)
                    print(json.dumps(r), flush=True); res.append(r)
    finally:
        del m
        torch._dynamo.reset()
        if a.device == "cuda":
            torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
