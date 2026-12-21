"""CPU check of V14's evidence selection, no language model: for every question, what the Session would read
before generating. NoLiMa (main or distractor needle set): does the needle sentence reach the 3 sentences the
V14 index picks, which path the Session takes (hybrid/cross, hybrid/person, lexical replay, Engram cache), and
whether the V13 lexical window holds the needle. Key records (the Quark lantern schema written into the same
books): is the target record the first of the picked sentences — the semantic route runs before lexical replay.

  python bench_v14_retrieval.py --ctx 32768 --semantic-dir retrievers --out ret.jsonl
"""

import argparse, json, random, time

import numpy as np

from bench_nolima import REPO, fill

SYSTEM = ("You will answer a question based on the following book snippet. Use the information provided in the book "
          "snippet to answer the question. Your answer should be short and based on either explicitly stated facts "
          "or strong, logical inferences. Return only the final answer with no additional explanation or reasoning.")
FAMILIES = "Amber Cedar Copper Coral Crystal Falcon Granite Hazel Indigo Ivory Jade Juniper Lapis Maple Marble Mercury " \
           "Moss Nickel Oak Onyx Pearl Pine Quartz Raven Reed Ruby Sapphire Silver Slate Spruce Topaz Violet".split()
DIRS = "North South East West".split()


class _T:                                   # just enough of a Session to build its prompt pieces
    def __init__(self, tok):
        self.tok = tok


def route(tok, ev, text, q, template, width=2048, threshold=0.4, k=3):
    """What Session.ask (V14) would read for `q`: the path and the text it would generate from."""
    from engram.fast_doc import ReplayDocument

    head, between, tail = template
    doc = ReplayDocument(len(tok))
    doc.extend(tok.encode(text, add_special_tokens=False))
    suffix = tok.encode(between + q + tail, add_special_tokens=False)
    qids = np.array(tok.encode(" " + q, add_special_tokens=False))
    t0 = time.perf_counter()
    _, ids, ranges, cov = doc.route(suffix, qids, width, threshold, include_tail=True)
    history = sum(b - a for a, b in ranges[:-1])
    window = tok.decode(ids.tolist(), skip_special_tokens=True)
    context = tok.decode(ids[:history].tolist(), skip_special_tokens=True) if history else ""
    parts, method, score = ev.search(q, context, k=k)
    ms = (time.perf_counter() - t0) * 1000
    path = ("hybrid/" + method if method in ("person", "cross") else "replay" if cov >= threshold else "engram")
    return dict(path=path, method=method, score=None if score is None else round(score, 2), coverage=round(cov, 3),
                parts=parts, window=window, ms=round(ms, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="tokenizer only")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--depths", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--needles", default="needle_set.json")
    ap.add_argument("--keys", action="store_true", help="key records instead of NoLiMa")
    ap.add_argument("--semantic-dir", required=True)
    ap.add_argument("--person-names", action="store_true", help="the rare-name heuristic (V14 measured with it)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from engram.semantic import Evidence, Models
    from engram.session import Session, _tokenizer

    tok = _tokenizer(a.model)
    template = Session._template(_T(tok), SYSTEM)
    models = Models(a.semantic_dir, threads=a.threads)
    books = [open(hf_hub_download(REPO, f"haystack/rand_shuffle_long/rand_book_{i}.txt", repo_type="dataset")).read()
             for i in range(1, 6)]
    book_ids = [tok.encode(b, add_special_tokens=False) for b in books]
    r = random.Random(a.seed)
    out = open(a.out, "a") if a.out else None

    def emit(rec):
        rec.pop("window", None)
        print(json.dumps(rec), flush=True)
        if out:
            out.write(json.dumps(rec) + "\n"); out.flush()

    def background(key):
        b = book_ids[r.randrange(5)]
        budget = a.ctx - 400
        off = random.Random(f"{a.seed}{key}").randrange(0, len(b) - budget)
        return tok.decode(b[off:off + budget])

    def insert(text, sentence, depth):
        cut = text.find(". ", int(len(text) * depth))
        cut = int(len(text) * depth) if cut < 0 else cut + 2
        return text[:cut] + sentence + " " + text[cut:]

    if a.keys:
        count = 72 if a.ctx <= 65536 else 96
        text = background("keys")
        keys = [(f, d) for f in r.sample(FAMILIES, count // 4) for d in DIRS]
        r.shuffle(keys)
        codes = r.sample(range(10000, 100000), count)
        for j, ((f, d), code) in enumerate(zip(keys, codes)):     # later records go deeper
            text = insert(text, f"\nThe secret tracking code for the {f} {d} lantern is {code}.\n", (j + 0.5) / count)
        ev = Evidence(models, person_names=a.person_names)
        t0 = time.perf_counter()
        ev.append(text)
        ev.build()
        index_s = time.perf_counter() - t0
        for (f, d), code in r.sample(list(zip(keys, codes)), 12):
            record = f"The secret tracking code for the {f} {d} lantern is {code}."
            for kind, q in (("exact", f"What is the secret tracking code for the {f} {d} lantern?"),
                            ("paraphrase", f"Which number identifies the {f} {d} lantern for tracking purposes?"),
                            ("reordered", f"What is the tracking code for the {d} lantern in the {f} group?"),
                            ("absent", f"What is the secret tracking code for the {f} Central lantern?")):
                x = route(tok, ev, text, q, template)
                emit(dict(ctx=a.ctx, bench="keys", kind=kind, question=q, path=x["path"], method=x["method"],
                          score=x["score"], coverage=x["coverage"], ms=x["ms"], index_s=round(index_s, 1),
                          target_first=bool(x["parts"]) and record in x["parts"][0] and kind != "absent",
                          target_in_parts=any(record in p for p in x["parts"]) and kind != "absent",
                          target_in_window=record in x["window"] and kind != "absent",
                          first=x["parts"][0] if x["parts"] else None))
        return

    sets = json.load(open(hf_hub_download(REPO, "needlesets/" + a.needles, repo_type="dataset")))
    for s in sets:
        for tid, test in s["tests"].items():
            args = test["input_args"]
            for depth in a.depths:
                char = r.choice(s["character_set"])
                needle = fill(s["needle"].replace("{CHAR}", char), args)
                base = insert(background(f"{s['id']}{tid}{depth}"), needle, depth)
                for kind, q in ((k, fill(q, args)) for k, q in s["questions"].items()):
                    text, dist = base, None
                    if s.get("distractors") and s["distractors"].get(kind):
                        dist = fill(s["distractors"][kind], args)
                        text = insert(text, dist, random.Random(f"{tid}{depth}{kind}").uniform(0.05, 0.95))
                    if dist or kind == next(iter(s["questions"])):   # the index is rebuilt only when the text changes
                        ev = Evidence(models, person_names=a.person_names)
                        t0 = time.perf_counter()
                        ev.append(text)
                        ev.build()
                        index_s = time.perf_counter() - t0
                    x = route(tok, ev, text, q, template)
                    joined = "\n".join(x["parts"])
                    emit(dict(ctx=a.ctx, bench=a.needles, set=s["id"], test=tid, kind=kind, depth=depth, question=q,
                              char=char, path=x["path"], method=x["method"], score=x["score"],
                              coverage=x["coverage"], ms=x["ms"], index_s=round(index_s, 1),
                              needle_in_parts=needle in joined or (char in joined and args[0] in joined),
                              distractor_in_parts=bool(dist) and dist in joined,
                              needle_in_window=needle in x["window"], parts=x["parts"]))
    if out:
        out.close()


if __name__ == "__main__":
    main()
