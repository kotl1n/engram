"""Score greedy GSM8K generations (qeval gen output).

usage: score_gen.py BASE.jsonl [OTHER.jsonl...]
Prints accuracy and, for every file, the share of problems with the same final answer
as the first (reference) file.
"""
import json, os, re, sys


def final_number(text):
    boxed = re.findall(r"\\boxed\s*\{([^{}]*(?:\{[^{}]*\})?[^{}]*)\}", text)
    s = boxed[-1] if boxed else text
    s = s.replace("\\,", "").replace("{,}", "").replace("\\ ", "")
    s = re.sub(r"(?<=\d)[ ,\u00a0\u202f](?=\d{3}\b)", "", s)
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not nums:
        return None
    return float(nums[-1])


def load(p):
    return [json.loads(x) for x in open(p)]


def main():
    base = load(sys.argv[1])
    ref = [final_number(r["output"]) for r in base]
    for p in sys.argv[1:]:
        rows = load(p)
        ans = [final_number(r["output"]) for r in rows]
        acc = sum(a is not None and abs(a - float(r["gold"])) < 1e-6 for a, r in zip(ans, rows)) / len(rows)
        same = sum(a == b for a, b in zip(ans, ref)) / len(rows)
        cut = sum(r.get("stop") == "length" for r in rows)
        toks = sum(r["n_tokens"] for r in rows) / len(rows)
        print(f"{os.path.basename(p)[:-6]:40s} acc={acc:.3f} same_answer={same:.3f} n={len(rows)} "
              f"avg_tokens={toks:.0f} truncated={cut}")


if __name__ == "__main__":
    main()
