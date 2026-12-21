"""V14 Session on NoLiMa with a real GPU model: for every placement one Session reads the haystack (text), and each
question is asked three ways from the same state: the whole Engram cache (replay off), the V13 router (replay on,
no semantic index), and V14 (replay on with the MiniLM / MS MARCO sentence index). Same protocol as
bench_nolima.py (main or distractor needle set, depths, shuffled books), the paper's instructions as the system
prompt, success = the needle's character name in the answer.

  python bench_v14.py --model Qwen/Qwen3.5-9B --ctx 32768 --semantic-dir /root/w/retrievers --out v14.jsonl
"""

import argparse, json, random, time

from bench_nolima import REPO, fill

SYSTEM = ("You will answer a question based on the following book snippet. Use the information provided in the book "
          "snippet to answer the question. Your answer should be short and based on either explicitly stated facts "
          "or strong, logical inferences. Return only the final answer with no additional explanation or reasoning.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--depths", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--needles", default="needle_set.json")
    ap.add_argument("--semantic-dir", required=True)
    ap.add_argument("--person-names", action="store_true", help="the rare-name heuristic (V14 measured with it)")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from engram.semantic import Evidence, Models
    from engram.session import Session, load_model

    sets = json.load(open(hf_hub_download(REPO, "needlesets/" + a.needles, repo_type="dataset")))
    books = [open(hf_hub_download(REPO, f"haystack/rand_shuffle_long/rand_book_{i}.txt", repo_type="dataset")).read()
             for i in range(1, 6)]
    m, tok = load_model(a.model, a.ctx + 4096)
    models = Models(a.semantic_dir)
    book_ids = [tok.encode(b, add_special_tokens=False) for b in books]
    r = random.Random(a.seed)
    out = open(a.out, "a") if a.out else None
    for s in sets:
        for tid, test in s["tests"].items():
            args = test["input_args"]
            for depth in a.depths:
                char = r.choice(s["character_set"])
                needle = fill(s["needle"].replace("{CHAR}", char), args)
                b = book_ids[r.randrange(5)]
                budget = a.ctx - 400
                off = random.Random(f"{a.seed}{s['id']}{tid}{depth}").randrange(0, len(b) - budget)
                base = tok.decode(b[off:off + budget])
                cut = base.find(". ", int(len(base) * depth))
                cut = int(len(base) * depth) if cut < 0 else cut + 2
                base = base[:cut] + needle + " " + base[cut:]
                qs = [(k, fill(q, args)) for k, q in s["questions"].items()]
                # Distractor set: each question has its own distractor (it repeats the question's key word), so
                # each question gets its own haystack with that sentence at a random other depth.
                groups = [(None, qs)] if not s.get("distractors") else [(k, [(k, q)]) for k, q in qs]
                for dkey, group in groups:
                    text = base
                    if dkey is not None and s["distractors"].get(dkey):
                        dist = fill(s["distractors"][dkey], args)
                        d = text.find(". ", int(len(text) * random.Random(f"{tid}{depth}{dkey}").uniform(0.05, 0.95)))
                        text = text[:d + 2] + dist + " " + text[d + 2:] if d >= 0 else text
                    sess = Session(m, tok, a.ctx + 2048, system=SYSTEM)
                    ev = sess.evidence = Evidence(models, person_names=a.person_names)       # Session.read feeds the sentence index too
                    t0 = time.perf_counter()
                    n = sess.read(text)
                    ev.build()
                    index_s = time.perf_counter() - t0
                    for kind, q in group:
                        for run in ("engram", "v13", "v14"):
                            sess.replay = run != "engram"
                            sess.evidence = ev if run == "v14" else None
                            ans = sess.ask(q, max_new_tokens=24)
                            rec = dict(model=a.model, ctx=a.ctx, needles=a.needles, method=run, set=s["id"],
                                       test=tid, kind=kind, depth=depth, char=char, question=q, tokens=n,
                                       answer=ans.text, path=ans.path, coverage=round(ans.coverage, 3),
                                       correct=char.lower() in ans.text.lower(), seconds=round(ans.seconds, 2),
                                       index_s=round(index_s, 1), semantic_mib=round(ev.nbytes() / 2**20, 2))
                            print(json.dumps(rec), flush=True)
                            if out:
                                out.write(json.dumps(rec) + "\n"); out.flush()
                    del sess
    if out:
        out.close()


if __name__ == "__main__":
    main()
