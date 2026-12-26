"""compare two eg_check dumps: KL(a || b) per position, top-1 agreement, next-token NLL

usage: kv_cmp.py ref.f32 test.f32 [vocabulary size, default 248320 (Qwen3.5)]
"""
import sys, numpy as np
NV = int(sys.argv[3]) if len(sys.argv) > 3 else 248320
def load(p):
    r = np.fromfile(p, dtype=[('next', '<i4'), ('logits', '<f4', NV)])
    l = r['logits'].astype(np.float64)
    m = l.max(1, keepdims=True)
    lp = l - m - np.log(np.exp(l - m).sum(1, keepdims=True))
    return r['next'], lp, l
na, a, la = load(sys.argv[1])
nb, b, lb = load(sys.argv[2])
assert (na == nb).all()
kl = (np.exp(a) * (a - b)).sum(1)
i = np.arange(len(na))
print("positions %d  KL mean %.5f  median %.5f  p99 %.4f  top1 %.2f%%  nll ref %.4f this %.4f" % (
    len(na), kl.mean(), np.median(kl), np.quantile(kl, .99), 100 * (a.argmax(1) == b.argmax(1)).mean(),
    -a[i, na].mean(), -b[i, nb].mean()))
