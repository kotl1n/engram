"""
Одинаковые тесты для моделей с нуля (train.py) на нескольких доменах (prepare_mix.py).

Для каждого домена, длины контекста и модели:
  nll, acc            — средний loss и точность top-1 на всех токенах;
  rep[bucket]         — loss на «редких» токенах (вне top-N частых по валидации) по давности их прошлого
                        появления в контексте: none (впервые), 1-128, 128-1k, 1k-4k, 4k-16k, 16k-64k.
                        Это прямая проверка, достаёт ли модель идентификатор / имя / число из дальнего
                        контекста; для 4k+ корзин у Engram это работа памяти, а не окна.

  python eval_domains.py --ckpt runs/a/ckpt.pt runs/b/ckpt.pt --val data/mix_val_web.bin data/mix_val_code.bin \
      data/mix_val_chat.bin --ctx 4096 16384 --n 4 --out dom.json
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F

from engram import EngramConfig, EngramLM

BUCKETS = [("none", -1, -1), ("1-128", 1, 128), ("128-1k", 128, 1024), ("1k-4k", 1024, 4096),
           ("4k-16k", 4096, 16384), ("16k-64k", 16384, 65536)]


def load(path, dev):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    m = EngramLM(EngramConfig(**sd["cfg"]))
    m.load_state_dict({k: v.float() for k, v in sd["model"].items()})
    m = m.to(dev).eval()
    if m.cfg.attn_impl == "flex" and dev == "cuda":   # flex_attention без компиляции материализует T×T
        m.forward = torch.compile(m.forward)
    return m


def prev_dist(x):
    """x [T] -> расстояние до прошлого появления того же токена (-1, если не было)."""
    last, out = {}, np.full(len(x), -1, np.int64)
    for i, t in enumerate(x.tolist()):
        if t in last:
            out[i] = i - last[t]
        last[t] = i
    return out


@torch.no_grad()
def nll_tokens(m, x, dev):
    """x [T+1] -> nll [T], pred [T] (параллельный проход; head по частям, чтобы не держать логиты целиком)."""
    t = torch.from_numpy(x).to(dev)[None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        logits, _ = m(t[:, :-1])
    y = t[0, 1:]
    nll = torch.empty(len(y), device=dev); pred = torch.empty(len(y), dtype=torch.long, device=dev)
    for i in range(0, len(y), 8192):
        lo = logits[0, i:i + 8192].float()
        nll[i:i + 8192] = F.cross_entropy(lo, y[i:i + 8192], reduction="none")
        pred[i:i + 8192] = lo.argmax(-1)
    del logits
    return nll.cpu().numpy(), (pred == y).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True); ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096]); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--common", type=int, default=1000, help="столько самых частых токенов не считаются редкими")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    res = []
    for vpath in a.val:
        dom = os.path.splitext(os.path.basename(vpath))[0].replace("mix_val_", "")
        val = np.memmap(vpath, dtype=np.uint16, mode="r")
        common = set(np.argsort(np.bincount(val, minlength=50304))[::-1][:a.common].tolist())
        for ctx in a.ctx:
            if len(val) < ctx + 2:
                continue
            g = np.random.default_rng(a.seed + ctx)
            starts = g.integers(0, len(val) - ctx - 1, a.n)
            segs = [val[s:s + ctx + 1].astype(np.int64) for s in starts]
            dists = [prev_dist(s)[1:] for s in segs]     # расстояния считаются с учётом s[0], который модель видела
            rare = [np.array([t not in common for t in s[1:].tolist()]) for s in segs]
            for ck in a.ckpt:
                m = load(ck, a.device)
                N, A = [], []
                for s in segs:
                    nl, ac = nll_tokens(m, s, a.device); N.append(nl); A.append(ac)
                N, A, D, R = map(np.concatenate, (N, A, dists, rare))
                rep = {}
                for name, lo, hi in BUCKETS:
                    sel = R & ((D == -1) if lo < 0 else ((D >= lo) & (D < hi)))
                    if sel.sum() >= 50:
                        rep[name] = [round(float(N[sel].mean()), 3), int(sel.sum())]
                r = dict(domain=dom, ctx=ctx, ckpt=ck, mode=m.cfg.mode, n_layer=m.cfg.n_layer,
                         window_chunks=m.cfg.window_chunks, params_M=round(m.num_params() / 1e6, 1),
                         nll=round(float(N.mean()), 4), acc=round(float(A.mean()), 4), rep=rep)
                print(json.dumps(r), flush=True); res.append(r)
                del m; torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
