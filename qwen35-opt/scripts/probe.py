"""Measure how much each tensor group contributes to KL(BF16 || quantized).

Base model = every tensor Q8_0 (except ssm_alpha/beta in BF16). A probe replaces one
group by a lower type and measures the KL increase on the tuning set.

env: W (work dir with build/, quants/, refs/, results/)
usage: probe.py TYPE [TYPE...]      e.g. probe.py Q4_K Q3_K
"""
import json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groups import groups, KEEP_BF16

W = os.environ["W"]
QUANT = os.path.join(W, "quants")
BF16 = os.environ.get("BF16", os.path.join(W, "models/unsloth/Qwen3.5-4B-BF16.gguf"))
REF = os.environ.get("REF", os.path.join(W, "refs/probe.bin"))
OUT = os.path.join(W, "results/probes.jsonl")
MIX = os.path.join(QUANT, "_probe.gguf")


def src(t):
    return os.path.join(QUANT, f"{t}.gguf")


def evaluate(overrides, tag):
    mapping = {name: BF16 for name in KEEP_BF16}
    mapping.update(overrides)
    mpath = MIX + ".map"
    with open(mpath, "w") as f:
        for k, v in mapping.items():
            f.write(f"{k} {v}\n")
    subprocess.run([f"{W}/build/tools/ggufmix", MIX, src("Q8_0"), mpath], check=True, capture_output=True)
    js = MIX + ".json"
    subprocess.run([f"{W}/build/tools/qeval", "cmp", "-m", MIX, "-r", REF, "-j", js, "--chunk", "256"],
                   check=True, capture_output=True)
    res = json.load(open(js))
    os.remove(MIX)
    return res["all"]


done = set()
if os.path.exists(OUT):
    done = {(r["group"], r["type"]) for r in map(json.loads, open(OUT))}

g = groups()
todo = [("base", "Q8_0")] + [(name, t) for t in sys.argv[1:] for name in g]
for name, t in todo:
    if (name, t) in done:
        continue
    t0 = time.time()
    r = evaluate({} if name == "base" else {x: src(t) for x in g[name]}, f"{name}:{t}")
    rec = {"group": name, "type": t, **r}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{name:12s} {t:5s} kl={r['kl']:.5f} top1={r['top1']:.4f} nll={r['nll']:.4f} {time.time()-t0:.0f}s", flush=True)
