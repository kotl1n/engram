"""Several needles in one long context, one question about each: the right one has to be picked.

usage: make_passkey_multi.py docs.jsonl out.jsonl [n_chars=48000] [contexts=3] [needles=6] [seed=23]
"""
import json, random, sys

pool = [json.loads(x)["text"] for x in open(sys.argv[1])]
out = sys.argv[2]
n_chars, n_ctx, n_needle, seed = (int(a) for a in (sys.argv[3:] + ["48000", "3", "6", "23"][len(sys.argv) - 3:]))
rng = random.Random(seed)
objs = ["vault", "garage door", "storage locker", "server room", "mail box", "gym cabinet", "lab freezer",
        "boat shed", "tool chest", "bike rack"]
with open(out, "w") as o:
    for _ in range(n_ctx):
        docs = pool[:]
        rng.shuffle(docs)
        body, size = [], 0
        for d in docs:
            body.append(d[:4000])
            size += len(body[-1])
            if size >= n_chars:
                break
        names = rng.sample(objs, n_needle)
        codes = [str(c) for c in rng.sample(range(10000, 100000), n_needle)]
        order = list(range(n_needle))
        rng.shuffle(order)
        # from the back, so that earlier insertions do not move later ones
        for slot in range(n_needle - 1, -1, -1):
            i = order[slot]
            body.insert(int(len(body) * (0.05 + 0.85 * (slot + 0.5) / n_needle)),
                        f"Note: the access code for the {names[i]} is {codes[i]}.")
        context = "\n\n".join(body)
        for name, code in zip(names, codes):
            prompt = (f"\n\nQuestion: According to the notes above, what is the access code for the {name}?"
                      f"\nAnswer: The access code for the {name} is")
            o.write(json.dumps({"context": context, "prompt": prompt, "expect": code}) + "\n")
