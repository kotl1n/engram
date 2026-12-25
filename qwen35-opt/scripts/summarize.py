"""Tables from results/*.json.

usage: summarize.py kl RESULT.json [RESULT.json...]     (qeval cmp outputs)
       summarize.py mc BASE.json RESULT.json [...]      (qeval mc outputs; BASE = BF16)
"""
import json, os, sys


def name(p):
    return os.path.basename(p)[:-5]


def kl(files):
    rs = [json.load(open(f)) for f in files]
    cats = sorted(rs[0]["cat"])
    print("| model | GB | KL | KL p99 | top-1 | NLL (BF16) | tok/s |")
    print("|---|---|---|---|---|---|---|")
    for f, r in zip(files, rs):
        a = r["all"]
        gb = f"{os.path.getsize(r['model'])/1e9:.2f}" if os.path.exists(r["model"]) else "-"
        print(f"| {name(f)} | {gb} | {a['kl']:.4f} | {a['kl_p99']:.3f} | {100*a['top1']:.1f}% "
              f"| {a['nll']:.4f} ({a['nll_ref']:.4f}) | {r['tok_per_s']:.0f} |")
    print("\n| model | " + " | ".join(cats) + " |")
    print("|---|" + "---|" * len(cats))
    for f, r in zip(files, rs):
        print(f"| {name(f)} | " + " | ".join(f"{r['cat'][c]['kl']:.4f}" for c in cats) + " |")


def mc(base_file, files):
    base = json.load(open(base_file))
    tasks = sorted(base["tasks"])
    print("| model | " + " | ".join(f"{t} acc / agree" for t in tasks) + " |")
    print("|---|" + "---|" * len(tasks))
    for f in [base_file] + files:
        r = json.load(open(f))
        cells = []
        for t in tasks:
            a = [x for x in base["items"] if x["task"] == t]
            b = [x for x in r["items"] if x["task"] == t]
            same = sum(x["pred"] == y["pred"] for x, y in zip(a, b)) / max(1, len(b))
            cells.append(f"{100*r['tasks'][t]['acc']:.1f}% / {100*same:.1f}%")
        print(f"| {name(f)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "kl":
        kl(sys.argv[2:])
    else:
        mc(sys.argv[2], sys.argv[3:])
