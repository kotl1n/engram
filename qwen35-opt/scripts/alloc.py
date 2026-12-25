"""Choose a quantization type for every tensor under a file-size budget.

Predicted KL of a mixed model = sum over tensors of  s_group * mse_type(tensor),
where mse_type is the activation-weighted relative error from tmse and s_group is
fitted from the probes (KL increase when one group is lowered to a probe type).
Greedy allocation on the lower convex hull of (bytes, predicted KL) per tensor.

usage: alloc.py --mse mse.tsv --probes probes.jsonl --base-file Q8_0.gguf \
                --budget-gb 2.74 --types Q3_K,IQ4_XS,Q4_K,Q5_K,Q6_K,Q8_0 --out map.txt
"""
import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groups import groups, KEEP_BF16


def load_mse(path, names):
    """name -> {type: (bytes, mse)}; columns follow the order of the tmse inputs."""
    out = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        t = f[0]
        out[t] = {"n": int(f[1])}
        for k, src in enumerate(names):
            ty, nbytes, mse = f[2 + 3 * k: 5 + 3 * k]
            out[t][src] = (int(nbytes), float(mse))
    return out


def fit_sensitivity(probes, mse, floor_frac=0.02):
    base = next(p for p in probes if p["group"] == "base")["kl"]
    g = groups()
    s = {}
    for name, tensors in g.items():
        num = den = 0.0
        for p in probes:
            if p["group"] != name:
                continue
            dkl = max(p["kl"] - base, 0.0)
            m = sum(mse[t][p["type"]][1] - mse[t]["Q8_0"][1] for t in tensors)
            num += dkl * m
            den += m * m
        if den == 0:
            raise SystemExit(f"no probe for group {name}")
        s[name] = num / den
    # a group measured as harmless still gets a small positive sensitivity
    med = sorted(s.values())[len(s) // 2]
    return base, {k: max(v, floor_frac * med) for k, v in s.items()}


def convex_hull(options):
    """options: [(bytes, cost, type)] -> lower convex hull, ascending bytes, descending cost."""
    pts = []
    for b, c, t in sorted(options):
        if pts and c >= pts[-1][1]:
            continue
        while len(pts) >= 2:
            (b1, c1, _), (b2, c2, _) = pts[-2], pts[-1]
            if (c1 - c2) * (b - b1) <= (c1 - c) * (b2 - b1):
                pts.pop()          # middle point lies above the chord
            else:
                break
        pts.append((b, c, t))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mse", required=True)
    ap.add_argument("--mse-cols", required=True, help="comma list of source names, in tmse input order")
    ap.add_argument("--probes", required=True)
    ap.add_argument("--quants", required=True, help="directory with TYPE.gguf sources")
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--types", default="Q3_K,IQ4_XS,Q4_K,Q5_K,Q6_K,Q8_0")
    ap.add_argument("--budget-gb", type=float, required=True, help="total size of 2-D weights + rest, in 1e9 bytes")
    ap.add_argument("--fixed-mb", type=float, default=None, help="bytes not allocated (1-D tensors, metadata)")
    ap.add_argument("--base-file", help="Q8_0 GGUF whose metadata the final model uses (sets the fixed part)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", help="also write a llama-quantize --tensor-type-file")
    ap.add_argument("--embd-mse", help="tmse output for token_embd quantized with output-head statistics "
                                       "(same columns as --mse-cols); replaces its row and sources")
    ap.add_argument("--embd-src", default="embdH_{type}.gguf", help="file pattern of those sources")
    ap.add_argument("--embd-probes", help="probes.jsonl entries (group embd) measured with those sources")
    a = ap.parse_args()

    cols = a.mse_cols.split(",")
    mse = load_mse(a.mse, cols)
    probes = [json.loads(x) for x in open(a.probes)]
    if a.embd_mse:
        mse["token_embd.weight"] = load_mse(a.embd_mse, cols)["token_embd.weight"]
        probes = [p for p in probes if p["group"] != "embd"] + [json.loads(x) for x in open(a.embd_probes)]

    def source(t, ty):
        if a.embd_mse and t == "token_embd.weight":
            return os.path.join(a.quants, a.embd_src.format(type=ty))
        return os.path.join(a.quants, ty + ".gguf")
    base, sens = fit_sensitivity(probes, mse)
    group_of = {t: g for g, ts in groups().items() for t in ts}
    types = a.types.split(",")

    fixed = a.fixed_mb * 1e6 if a.fixed_mb is not None else None
    if fixed is None:
        total = os.path.getsize(a.base_file or os.path.join(a.quants, "Q8_0.gguf"))
        fixed = total - sum(v["Q8_0"][0] for k, v in mse.items() if k in group_of)
    budget = a.budget_gb * 1e9 - fixed

    hulls = {}
    for t, gname in group_of.items():
        opts = [(mse[t][ty][0], sens[gname] * mse[t][ty][1], ty) for ty in types]
        hulls[t] = convex_hull(opts)

    choice = {t: 0 for t in hulls}
    used = sum(h[0][0] for h in hulls.values())
    if used > budget:
        raise SystemExit(f"budget {a.budget_gb} GB is below the smallest possible {(used+fixed)/1e9:.3f} GB")
    moves = []
    for t, h in hulls.items():
        for i in range(1, len(h)):
            gain = (h[i - 1][1] - h[i][1]) / (h[i][0] - h[i - 1][0])
            moves.append((-gain, t, i))
    moves.sort()
    for _, t, i in moves:
        if choice[t] != i - 1:
            continue
        extra = hulls[t][i][0] - hulls[t][i - 1][0]
        if used + extra > budget:
            continue
        choice[t] = i
        used += extra

    pred = base + sum(hulls[t][choice[t]][1] for t in hulls) - sum(
        sens[group_of[t]] * mse[t]["Q8_0"][1] for t in hulls)
    with open(a.out, "w") as f:
        for t in KEEP_BF16:
            f.write(f"{t} {a.bf16}\n")
        for t in sorted(hulls):
            f.write(f"{t} {source(t, hulls[t][choice[t]][2])}\n")
    if a.recipe:
        # same choice in the format of `llama-quantize --tensor-type-file`
        with open(a.recipe, "w") as f:
            for t in KEEP_BF16:
                f.write(f"^{re.escape(t)}$=bf16\n")
            for t in sorted(hulls):
                f.write(f"^{re.escape(t)}$={hulls[t][choice[t]][2].lower()}\n")
    hist = {}
    for t in hulls:
        hist[hulls[t][choice[t]][2]] = hist.get(hulls[t][choice[t]][2], 0) + 1
    print(f"budget={a.budget_gb}GB planned={(used+fixed)/1e9:.3f}GB predicted_kl={pred:.5f} types={hist}")
    for g, ts in groups().items():
        picks = [hulls[t][choice[t]][2] for t in ts]
        print(f"  {g:12s} s={sens[g]:8.3f}  " + " ".join(f"{p}x{picks.count(p)}" for p in dict.fromkeys(picks)))


if __name__ == "__main__":
    main()
