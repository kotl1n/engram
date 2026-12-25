"""Needle retrieval prompts: a sentence with a code hidden in filler documents, asked about at the end.

usage: make_passkey.py docs.jsonl out.jsonl [n_chars=48000] [n=8] [seed=11]
(docs.jsonl has a "text" field; 4 characters are about one token)
"""
import json, random, sys

pool = [json.loads(x)["text"] for x in open(sys.argv[1])]
out, n_chars, n, seed = sys.argv[2], *(int(a) for a in (sys.argv[3:] + ["48000", "8", "11"][len(sys.argv) - 3:]))
rng = random.Random(seed)
objs = ["vault", "garage door", "storage locker", "server room", "mail box", "gym cabinet", "lab freezer", "boat shed"]
with open(out, "w") as o:
    for i in range(n):
        docs = pool[:]
        rng.shuffle(docs)
        body, size = [], 0
        for d in docs:
            body.append(d[:4000])
            size += len(body[-1])
            if size >= n_chars:
                break
        code, obj = str(rng.randint(10000, 99999)), objs[i % len(objs)]
        body.insert(int(len(body) * (0.05 + 0.8 * (i + 0.5) / n)), f"Note: the access code for the {obj} is {code}.")
        prompt = "\n\n".join(body) + (f"\n\nQuestion: According to the note above, what is the access code for the {obj}?"
                                      f"\nAnswer: The access code for the {obj} is")
        o.write(json.dumps({"prompt": prompt, "expect": code}) + "\n")
