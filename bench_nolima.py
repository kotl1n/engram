"""NoLiMa (ICML 2025): needle retrieval with minimal lexical overlap between question and needle, so a word-matching
selector cannot find the answer ("Actually, Yuki lives next to the Semper Opera House." / "Which character has been
to Dresden?"). Full KV vs Engram offload vs V13 replay, plus the replay/cache router (`TokenBank.route`) that is
computed per question from the replay record's coverage.

Data (Adobe Research License, non-commercial research use) is downloaded from the `amodaresi/NoLiMa` dataset at run
time and never stored in this repository. Protocol, simplified from the paper: the main needle set (32 tests, one-
and two-hop questions), the needle inserted at a sentence boundary at a few depths of a shuffled-book haystack, the
paper's task template in the model's chat format without thinking, greedy decoding, success = the answer contains
the needle's character name.

  python bench_nolima.py --model Qwen/Qwen3.5-9B --ctx 32768 --methods kv engram replay2048
"""

import argparse, json, os, random, time

import numpy as np
import torch

from bench_offload import load, reset
from engram.hf_offload import OffloadCache, attention_votes, cache_argument, prefill, restore, snapshot
from engram.plan import plan
from engram.replay import TokenBank

REPO = "amodaresi/NoLiMa"
STEPS = 24


def fill(text, args):
    for i, v in enumerate(args, 1):
        text = text.replace("{%d}" % i, v)
    return text


def chat_parts(name, task):
    """(head, suffix) text of the chat prompt around the haystack, thinking disabled."""
    from transformers import AutoTokenizer

    mark = "\x00HAYSTACK\x00"
    try:
        t = AutoTokenizer.from_pretrained(name)
        msgs = [{"role": "user", "content": task.replace("{haystack}", mark)}]
        try:
            s = t.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            s = t.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    except Exception:
        s = ("<|im_start|>user\n" + task.replace("{haystack}", mark) + "<|im_end|>\n<|im_start|>assistant\n"
             "<think>\n\n</think>\n\n")
    head, suffix = s.split(mark)
    return head, suffix


@torch.inference_mode()
def answer(m, tok, cache, ids, stop):
    kw = cache_argument(m, cache)
    logits = m(torch.tensor([ids], device="cuda"), **kw, use_cache=True, logits_to_keep=1).logits[:, -1]
    out = [int(logits.argmax())]
    while len(out) < STEPS and out[-1] not in stop and "\n" not in tok.decode(out).strip("\n"):
        logits = m(torch.tensor([[out[-1]]], device="cuda"), **kw, use_cache=True, logits_to_keep=1).logits[:, -1]
        out.append(int(logits.argmax()))
    return tok.decode([t for t in out if t not in stop]).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--methods", nargs="+", default=["kv", "engram", "replay2048"])
    ap.add_argument("--depths", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--needles", default="needle_set.json")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--step", type=int, default=8192)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download, snapshot_download

    sets = json.load(open(hf_hub_download(REPO, "needlesets/" + a.needles, repo_type="dataset")))
    books = [open(hf_hub_download(REPO, f"haystack/rand_shuffle_long/rand_book_{i}.txt", repo_type="dataset")).read()
             for i in range(1, 6)]
    m = load(a.model, a.ctx + 256)
    root = snapshot_download(a.model)
    tf = os.path.join(root, "tokenizer.json")
    tok = Tokenizer.from_file(tf if os.path.exists(tf) else os.path.join(root, "tokenizer-compat", "tokenizer.json"))
    vocab = m.config.get_text_config().vocab_size
    eos = m.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos]) | {i for i in (tok.token_to_id("<|im_end|>"),) if i is not None}
    book_ids = [tok.encode(b).ids for b in books]
    r = random.Random(a.seed)

    # Placements: every test of the needle set at every depth, each with its own character and book.
    items = []
    for s in sets:
        for tid, test in s["tests"].items():
            args = test["input_args"]
            for di, depth in enumerate(a.depths):
                char = r.choice(s["character_set"])
                qs = [(k, fill(q, args)) for k, q in s["questions"].items()]
                items.append(dict(set=s["id"], test=tid, reasoning=s["reasoning_type"], depth=depth, char=char,
                                  needle=fill(s["needle"].replace("{CHAR}", char), args), questions=qs,
                                  template=s["task_template"], book=r.randrange(5)))
    out = open(a.out, "a") if a.out else None
    parts = {}
    for it in items:
        if it["template"] not in parts:
            parts[it["template"]] = chat_parts(a.model, it["template"])
        head, suffix_t = parts[it["template"]]
        head_ids = tok.encode(head).ids
        suffixes = [(k, q, tok.encode(suffix_t.replace("{question}", q)).ids, tok.encode(" " + q).ids)
                    for k, q in it["questions"]]
        budget = a.ctx - len(head_ids) - max(len(s[2]) for s in suffixes) - 8
        b = book_ids[it["book"]]
        off = random.Random(f"{a.seed}{it['set']}{it['test']}{it['depth']}").randrange(0, len(b) - budget)
        text = tok.decode(b[off:off + budget])
        cut = text.find(". ", int(len(text) * it["depth"]))
        cut = int(len(text) * it["depth"]) if cut < 0 else cut + 2
        hay = tok.encode(text[:cut] + it["needle"] + " " + text[cut:]).ids[:budget]
        nd = tok.encode(" " + it["needle"]).ids
        at = next((i for i in range(len(hay) - len(nd)) if hay[i + 1:i + len(nd) - 1] == nd[1:-1]), None)
        for method in a.methods:
            reset(m)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            ctx_ids = np.array(head_ids + hay, dtype=np.int64)
            if method in ("kv", "engram", "esparse"):
                if method == "kv":
                    from transformers import DynamicCache
                    cache = DynamicCache(config=m.config)
                    with torch.no_grad():
                        for s0 in range(0, len(ctx_ids), a.step):
                            m(torch.tensor(ctx_ids[None, s0:s0 + a.step], device="cuda"), **cache_argument(m, cache),
                              use_cache=True, logits_to_keep=1)
                else:
                    # esparse: the planner's long-context (sparse, chunk-selecting) settings at this length too.
                    opts = plan(m.config, a.ctx + 64 if method == "engram" else 1 << 20).options
                    if method == "esparse":                   # select 1/8 of the context, no dense tail
                        opts.update(dense_tail_layers=0, capacity=a.ctx + 64, sel_k=max(32, a.ctx // 32 // 8))
                    cache = OffloadCache(m, **opts)
                    prefill(m, torch.tensor(ctx_ids[None], device="cuda"), cache, step=a.step)
                state = snapshot(cache)
            pre = time.perf_counter() - t0
            for kind, q, suf, qids in suffixes:
                runs = [method]
                votes = None
                if method == "esparse":
                    t1 = time.perf_counter()
                    votes = attention_votes(m, cache, suf)
                    vote_s = time.perf_counter() - t1
                    runs += ["areplay2048", "hreplay2048"]
                for run in runs:
                    t1 = time.perf_counter()
                    if run.startswith(("replay", "areplay", "hreplay")):
                        from transformers import DynamicCache
                        bank = TokenBank(np.array(hay + suf), vocab)
                        width = int(run.split("replay")[1])
                        if run.startswith("replay"):
                            _, ids, ranges, cover = bank.route(np.array(qids), width)
                        else:
                            ranges = bank.mixed(np.array(qids), width, votes, chunk=32, offset=len(head_ids),
                                                lexical=0.5 if run.startswith("h") else 0.0)
                            ids = np.concatenate([bank.x[lo:hi] for lo, hi in ranges]).astype(np.int64)
                            cover = bank.coverage(np.array(qids), ranges)
                        c = DynamicCache(config=m.config)
                        text_out = answer(m, tok, c, head_ids + ids.tolist(), stop)
                        picked = at is not None and any(lo <= at and at + len(nd) <= hi for lo, hi in ranges)
                        del c
                    else:
                        text_out = answer(m, tok, cache, suf, stop)
                        with torch.inference_mode():                 # the tail may have grown in it
                            restore(cache, state)
                        ranges, picked, cover = None, None, None
                    rec = dict(model=a.model, ctx=a.ctx, method=run, set=it["set"], test=it["test"],
                               reasoning=it["reasoning"], kind=kind, depth=it["depth"], question=q, char=it["char"],
                               needle_at=at, answer=text_out, correct=it["char"].lower() in text_out.lower(),
                               picked=picked, coverage=None if cover is None else round(cover, 3), ranges=ranges,
                               tokens=len(ctx_ids), seconds=round(time.perf_counter() - t1, 2), prefill_s=round(pre, 1),
                               vote_s=None if votes is None else round(vote_s, 2),
                               peak_gpu_gib=round((torch.cuda.max_memory_allocated() - base) / 2**30, 2))
                    print(json.dumps(rec), flush=True)
                    if out:
                        out.write(json.dumps(rec) + "\n"); out.flush()
            if method in ("kv", "engram", "esparse"):
                del cache, state
    if out:
        out.close()


if __name__ == "__main__":
    main()
