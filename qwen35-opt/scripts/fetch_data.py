"""Fetch small disjoint samples from public HF datasets via the datasets-server rows API.
Three splits of documents (calib = imatrix, tune = bit allocation, test = held-out fidelity)
and multiple-choice tasks. Writes JSONL into OUTDIR."""
import json, os, sys, time, urllib.parse, urllib.request, random

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)

def rows(ds, cfg, split, offset, length):
    q = urllib.parse.urlencode(dict(dataset=ds, config=cfg, split=split, offset=offset, length=length))
    for attempt in range(6):
        try:
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=90) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:
            err = e; time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{ds} {split} {offset}: {err}")

def chat(msgs):
    """Qwen3.5 chat template, non-thinking mode."""
    out = ""
    for role, content in msgs:
        if role == "user":
            out += f"<|im_start|>user\n{content.strip()}<|im_end|>\n"
        else:
            out += f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content.strip()}<|im_end|>\n"
    return out

# offsets per split, far apart so the splits never overlap
OFF = {"calib": 0, "tune": 3000, "test": 6000}
docs = {s: [] for s in OFF}

def add(split, cat, text):
    text = text.strip()
    if len(text) >= 300:
        docs[split].append({"cat": cat, "text": text[:6000]})

def grouped(items, fmt, per_doc):
    for i in range(0, len(items) - per_doc + 1, per_doc):
        yield "\n\n".join(fmt(x) for x in items[i:i + per_doc])

N = {"calib": 1.0, "tune": 0.22, "test": 0.45}   # relative sizes

for split, off in OFF.items():
    k = N[split]
    n = lambda base: max(2, int(round(base * k)))
    for r in rows("wikimedia/wikipedia", "20231101.ru", "train", off, 100):
        if len(r["text"]) > 2500 and sum(d["cat"] == "ru_wiki" for d in docs[split]) < n(28):
            add(split, "ru_wiki", r["text"])
    for r in rows("HuggingFaceFW/fineweb-edu", "default", "train", off, 100):
        if len(r["text"]) > 2000 and sum(d["cat"] == "en_web" for d in docs[split]) < n(28):
            add(split, "en_web", r["text"])
    for r in rows("HuggingFaceFW/fineweb-2", "rus_Cyrl", "train", off, 100):
        if len(r["text"]) > 2000 and sum(d["cat"] == "ru_web" for d in docs[split]) < n(20):
            add(split, "ru_web", r["text"])
    # code: instruction+solution pairs, grouped
    code = rows("iamtarun/python_code_instructions_18k_alpaca", "default", "train", off, 100)
    for i, t in enumerate(grouped(code, lambda r: chat([("user", r["instruction"] + ("\n" + r["input"] if r["input"] else "")),
                                                        ("assistant", "```python\n" + r["output"] + "\n```")]), 4)):
        if i < n(26): add(split, "code", t)
    gs_split = "train" if split != "test" else "test"
    gs = rows("openai/gsm8k", "main", gs_split, off if split != "test" else 700, 100)
    for i, t in enumerate(grouped(gs, lambda r: chat([("user", r["question"]), ("assistant", r["answer"])]), 4)):
        if i < n(14): add(split, "math_en", t)
    gsr = rows("d0rj/gsm8k-ru", "default", "train" if split != "test" else "test", off if split != "test" else 900, 100)
    for i, t in enumerate(grouped(gsr, lambda r: chat([("user", r["question"]), ("assistant", r["answer"])]), 4)):
        if i < n(12): add(split, "math_ru", t)
    # chat: OASST2 prompts + assistant replies (multilingual, ru/en/es/...)
    seen = {"ru": 0, "en": 0}
    pairs = {"ru": [], "en": []}
    oa_split = "train" if split != "test" else "validation"
    start = off if split != "test" else 0
    cache = {}
    for page in range(12):
        batch = rows("OpenAssistant/oasst2", "default", oa_split, start + page * 100, 100)
        if not batch: break
        for r in batch:
            cache[r["message_id"]] = r
            p = cache.get(r["parent_id"])
            if r["role"] == "assistant" and p and r["lang"] in pairs and len(r["text"]) > 200:
                pairs[r["lang"]].append((p["text"], r["text"]))
        if len(pairs["ru"]) >= 60 and len(pairs["en"]) >= 60: break
    for lang in ("ru", "en"):
        for i, t in enumerate(grouped(pairs[lang], lambda x: chat([("user", x[0]), ("assistant", x[1])]), 2)):
            if i < n(14): add(split, "chat_" + lang, t)
    print(split, {c: sum(d["cat"] == c for d in docs[split]) for c in sorted({d["cat"] for d in docs[split]})}, flush=True)

for split, d in docs.items():
    random.Random(1).shuffle(d)
    with open(f"{OUT}/docs_{split}.jsonl", "w") as f:
        for x in d: f.write(json.dumps(x, ensure_ascii=False) + "\n")

# ---------------- multiple choice (held-out) ----------------
rng = random.Random(7)
mc = []
mm = []
for off in range(0, 14000, 700):
    mm += rows("cais/mmlu", "all", "test", off + 11, 10)
L = "ABCD"
for r in mm[:200]:
    q = r["question"] + "\n" + "\n".join(f"{L[i]}. {c}" for i, c in enumerate(r["choices"])) + \
        "\nAnswer with the letter of the correct option."
    mc.append({"task": "mmlu", "ctx": chat([("user", q)]) + "<|im_start|>assistant\n<think>\n\n</think>\n\n",
               "choices": list(L), "gold": r["answer"]})
arc = []
for off in range(0, 1100, 100):
    arc += rows("allenai/ai2_arc", "ARC-Challenge", "test", off, 14)
for r in arc[:150]:
    labels, texts = r["choices"]["label"], r["choices"]["text"]
    if r["answerKey"] not in labels: continue
    mc.append({"task": "arc", "ctx": f"Question: {r['question']}\nAnswer:", "choices": [" " + t for t in texts],
               "gold": labels.index(r["answerKey"]), "norm": "len"})
hs = []
for off in range(0, 10000, 1000):
    hs += rows("Rowan/hellaswag", "default", "validation", off, 15)
for r in hs[:150]:
    ctx = (r["ctx_a"] + " " + r["ctx_b"].capitalize()).strip().replace("[title]", ". ").replace("[step]", "")
    end = [" " + e.strip().replace("[title]", ". ").replace("[step]", "") for e in r["endings"]]
    mc.append({"task": "hellaswag", "ctx": ctx, "choices": end, "gold": int(r["label"]), "norm": "len"})
with open(f"{OUT}/mc.jsonl", "w") as f:
    for x in mc: f.write(json.dumps(x, ensure_ascii=False) + "\n")
print("mc", {t: sum(x["task"] == t for x in mc) for t in ("mmlu", "arc", "hellaswag")})
