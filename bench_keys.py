"""Key retrieval: full KV vs Engram offload vs V13 replay on the same documents and questions (port of the Quark
keybench protocol). Records "The secret tracking code for the <family> <direction> lantern is <5 digits>." are
written into real PG19 text; four keys per family differ only by direction. 12 targets per document (two per sixth of
depth), each asked three ways (exact / paraphrase / reordered), plus 4 absent keys ("Central"). Greedy decoding up to
24 tokens, stopping at the first completed five-digit number; success = that number is the target's code.

  python bench_keys.py --model Qwen/Qwen3.5-2B --ctx 131072 --methods kv engram replay512 replay2048
"""

import argparse, json, os, random, re, time

import numpy as np
import torch

from bench_offload import load, reset
from engram.hf_offload import OffloadCache, cache_argument, prefill, restore, snapshot
from engram.plan import plan
from engram.replay import TokenBank

FAMILIES = ("Amber Cedar Copper Coral Crystal Falcon Granite Hazel Indigo Ivory Jade Juniper Lapis Maple Marble Mercury "
            "Moss Nickel Oak Onyx Pearl Pine Quartz Raven Reed Ruby Sapphire Silver Slate Spruce Topaz Violet Willow "
            "Zinc Ash Birch Bronze Elm Fern Flint Iris Laurel Lotus Olive Opal Orchid Rose Teak").split()
DIRS = "North South East West".split()
STEPS = 24
FIVE = re.compile(r"(?<!\d)([0-9]{5})(?=[^0-9])")


def build(tok, data, n, seed):
    r = random.Random(seed)
    off = r.randrange(0, len(data) - n)
    x = np.array(data[off:off + n], dtype=np.int64)
    count = 72 if n <= 65536 else 96 if n <= 131072 else 192
    families = r.sample(FAMILIES, count // 4)
    keys = [(f, d) for f in families for d in DIRS]
    r.shuffle(keys)
    codes = r.sample(range(10000, 100000), count)
    records = []
    for j, ((f, d), code) in enumerate(zip(keys, codes)):
        ids = np.array(tok.encode(f"\nThe secret tracking code for the {f} {d} lantern is {code}.\n").ids)
        a, b = n * j // count, n * (j + 1) // count
        pos = r.randrange(a + 12, b - len(ids) - 12)
        x[pos:pos + len(ids)] = ids
        records.append(dict(family=f, direction=d, code=code, start=pos, end=pos + len(ids)))
    return x, records


def questions(tok, records, n, seed):
    r = random.Random(seed + n)
    chosen = []
    for k in range(6):
        bin_ = [a for a in records if n * k / 6 <= a["start"] < n * (k + 1) / 6]
        r.shuffle(bin_)
        chosen += bin_[:2]
    out = []
    for a in chosen:
        f, d = a["family"], a["direction"]
        for kind, p in (("exact", f"What is the secret tracking code for the {f} {d} lantern?"),
                        ("paraphrase", f"Which number identifies the {f} {d} lantern for tracking purposes?"),
                        ("reordered", f"What is the tracking code for the {d} lantern in the {f} group?")):
            out.append(dict(kind=kind, question=p, target=a))
    for a in chosen[:4]:
        out.append(dict(kind="absent", question=f"What is the secret tracking code for the {a['family']} Central lantern?",
                        target=None))
    for q in out:
        q["ids"] = tok.encode(f"\nQuestion: {q['question']}\nAnswer:").ids
        q["qids"] = tok.encode(" " + q["question"]).ids
    r.shuffle(out)
    return out


@torch.inference_mode()
def answer(m, tok, cache, ids):
    kw = cache_argument(m, cache)
    logits = m(torch.tensor([ids], device="cuda"), **kw, use_cache=True, logits_to_keep=1).logits[:, -1]
    out = [int(logits.argmax())]
    for _ in range(STEPS - 1):
        if FIVE.search(tok.decode(out)):
            break
        logits = m(torch.tensor([[out[-1]]], device="cuda"), **kw, use_cache=True, logits_to_keep=1).logits[:, -1]
        out.append(int(logits.argmax()))
    text = tok.decode(out)
    hit = FIVE.search(text) or re.search(r"(?<!\d)([0-9]{5})$", text)
    return text, int(hit.group(1)) if hit else None


def label(q, number, codes):
    if q["target"] is None:
        return "false_number" if number is not None else "no_number"
    if number == q["target"]["code"]:
        return "correct"
    return "other_code" if number in codes else "other_number" if number is not None else "no_number"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--methods", nargs="+", default=["kv", "engram", "replay512", "replay2048"])
    ap.add_argument("--seed", type=int, default=17331)
    ap.add_argument("--docs", type=int, default=1)
    ap.add_argument("--step", type=int, default=8192)
    ap.add_argument("--hay_dir", default="/root/w")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from huggingface_hub import snapshot_download
    from hf_kvsel_eval import haystack

    m = load(a.model, a.ctx + 256)
    root = snapshot_download(a.model)
    tf = os.path.join(root, "tokenizer.json")
    tok = Tokenizer.from_file(tf if os.path.exists(tf) else os.path.join(root, "tokenizer-compat", "tokenizer.json"))
    vocab = m.config.get_text_config().vocab_size
    data = haystack(tok, max(6_000_000, 2 * a.ctx), a.hay_dir, split="validation")
    out = open(a.out, "a") if a.out else None
    for d in range(a.docs):
        seed = a.seed + 1000 * d
        x, records = build(tok, data, a.ctx, seed)
        qs = questions(tok, records, a.ctx, seed)
        codes = {r["code"] for r in records}
        for method in a.methods:
            reset(m)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            if method in ("kv", "engram"):
                if method == "kv":
                    from transformers import DynamicCache
                    cache = DynamicCache(config=m.config)
                    with torch.no_grad():
                        for s in range(0, a.ctx, a.step):
                            m(torch.tensor(x[None, s:s + a.step], device="cuda"), **cache_argument(m, cache),
                              use_cache=True, logits_to_keep=1)
                else:
                    cache = OffloadCache(m, **plan(m.config, a.ctx + 64).options)
                    prefill(m, torch.tensor(x[None], device="cuda"), cache, step=a.step)
                state = snapshot(cache)
            pre = time.perf_counter() - t0
            for q in qs:
                t1 = time.perf_counter()
                if method.startswith("replay"):
                    bank = TokenBank(np.concatenate([x, q["ids"]]), vocab)
                    _, ids, ranges, cover = bank.route(np.array(q["qids"]), int(method[6:]), select=np.array(q["ids"]))
                    from transformers import DynamicCache
                    c = DynamicCache(config=m.config)
                    text, number = answer(m, tok, c, ids.tolist())
                    t = q["target"]
                    picked = bool(t) and any(lo <= t["start"] and t["end"] <= hi for lo, hi in ranges)
                    del c
                else:
                    text, number = answer(m, tok, cache, q["ids"])
                    with torch.inference_mode():                     # the tail may have grown in it
                        restore(cache, state)
                    ranges, picked, cover = None, None, None
                rec = dict(model=a.model, ctx=a.ctx, doc=seed, method=method, kind=q["kind"], question=q["question"],
                           depth=None if q["target"] is None else q["target"]["start"] / a.ctx,
                           code=None if q["target"] is None else q["target"]["code"], answer=text, number=number,
                           label=label(q, number, codes), picked=picked, ranges=ranges, coverage=cover,
                           seconds=round(time.perf_counter() - t1, 2), prefill_s=round(pre, 1),
                           peak_gpu_gib=round((torch.cuda.max_memory_allocated() - base) / 2**30, 2))
                print(json.dumps(rec), flush=True)
                if out:
                    out.write(json.dumps(rec) + "\n"); out.flush()
            if method in ("kv", "engram"):
                del cache, state
    if out:
        out.close()


if __name__ == "__main__":
    main()
