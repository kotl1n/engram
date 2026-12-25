"""MMLU (all 57 subjects, interleaved so that any prefix is a stratified sample) and HumanEval.
usage: fetch.py DATA_DIR path/to/fetch_gen.py"""
import collections, json, os, random, subprocess, sys

import pyarrow.parquet as pq

D, fetch_gen = sys.argv[1], sys.argv[2]
p = D + "/mmlu.parquet"
if not os.path.exists(p):
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", p,
                    "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet"], check=True)
rows = pq.read_table(p).to_pylist()
by = collections.defaultdict(list)
for i, r in enumerate(rows):
    by[r["subject"]].append((i, r))
rng = random.Random(2026)
subjects = sorted(by)
for s in subjects:
    rng.shuffle(by[s])
order, k = [], 0
while len(order) < len(rows):
    names = [s for s in subjects if k < len(by[s])]
    rng.shuffle(names)
    order += [by[s][k] for s in names]
    k += 1
L = "ABCD"
with open(D + "/mmlu_all.jsonl", "w") as f:
    for i, r in order:
        q = r["question"] + "\n" + "\n".join(f"{L[j]}. {c}" for j, c in enumerate(r["choices"])) + \
            "\nAnswer with the letter of the correct option."
        ctx = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        f.write(json.dumps({"task": "mmlu", "subject": r["subject"], "row": i, "ctx": ctx,
                            "choices": list(L), "gold": r["answer"]}) + "\n")
print("mmlu", len(order), "subjects", len(subjects))
if not os.path.exists(D + "/humaneval.jsonl"):
    subprocess.run([sys.executable, "-I", fetch_gen, D], check=True)
print("humaneval", sum(1 for _ in open(D + "/humaneval.jsonl")))
