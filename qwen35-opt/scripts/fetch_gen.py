"""Prompts for greedy generation benchmarks: GSM8K (en, ru) and HumanEval. usage: fetch_gen.py OUTDIR"""
import json, os, re, sys, time, urllib.parse, urllib.request

OUT = sys.argv[1]

def rows(ds, cfg, split, offset, length):
    q = urllib.parse.urlencode(dict(dataset=ds, config=cfg, split=split, offset=offset, length=length))
    for attempt in range(6):
        try:
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=90) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:
            err = e; time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{ds}: {err}")

def chat(user):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

def num(s):
    m = re.findall(r"-?\d[\d\s,\u00a0]*(?:\.\d+)?", s)
    return re.sub(r"[\s,\u00a0]", "", m[-1]).rstrip(".") if m else None

gsm, ru, he = [], [], []
for r in rows("openai/gsm8k", "main", "test", 0, 100):
    gsm.append({"task": "gsm8k", "gold": num(r["answer"].split("####")[-1]),
                "prompt": chat(r["question"] + "\nReason step by step, then give the final number inside \\boxed{}.")})
for r in rows("d0rj/gsm8k-ru", "default", "test", 0, 100):
    ru.append({"task": "gsm8k_ru", "gold": num(r["answer"].split("####")[-1]),
               "prompt": chat(r["question"] + "\nРеши задачу по шагам и запиши итоговое число в \\boxed{}.")})
for off in (0, 100):
    for r in rows("openai/openai_humaneval", "openai_humaneval", "test", off, 100):
        he.append({"task": "humaneval", "id": r["task_id"], "entry": r["entry_point"], "code_prefix": r["prompt"],
                   "test": r["test"],
                   "prompt": chat("Complete the following Python function. Answer with the full function "
                                  "in one Python code block.\n\n```python\n" + r["prompt"] + "```")})
for name, data in (("gsm8k", gsm), ("gsm8k_ru", ru), ("humaneval", he)):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for x in data: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(name, len(data), data[0].get("gold"))
