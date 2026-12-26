"""The same MMLU questions in Russian (NLPCoreTeam/mmlu_ru, machine translation), matched through the English files."""
import csv, json, os, sys

src, data, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

def norm(s):
    return " ".join(s.split())

def table(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.reader(f))

items = [json.loads(x) for x in open(data)][:n]
cache, done, miss = {}, [], []
for k, it in enumerate(items):
    sub = it["subject"]
    if sub not in cache:
        en = table(os.path.join(src, "en/test", sub + "_test.csv"))
        ru = table(os.path.join(src, "ru/test_yandextranslated", sub + "_test_yandextranslated.csv"))
        assert len(en) == len(ru), sub
        cache[sub] = (en, ru, {})
        for i, r in enumerate(en):
            cache[sub][2].setdefault(tuple(norm(c) for c in r[:5]), i)
    en, ru, index = cache[sub]
    head, tail = it["ctx"].split("<|turn>user\n", 1)
    user, tail = tail.split("<turn|>", 1)
    body = user.rsplit("\nAnswer with the letter of the correct option.", 1)[0]
    parts, rest = [], body
    for L in "DCBA":
        rest, opt = rest.rsplit("\n%s. " % L, 1)
        parts.insert(0, opt)
    i = index.get(tuple(norm(c) for c in [rest] + parts))
    if i is None or "ABCD".index(en[i][5].strip()) != it["gold"] or ru[i][5] != en[i][5]:
        miss.append(k)
        continue
    r = ru[i]
    user_ru = r[0] + "\n" + "\n".join("%s. %s" % (L, c) for L, c in zip("ABCD", r[1:5])) + "\nОтветьте буквой правильного варианта."
    done.append(dict(it, task="mmlu_ru", index=k, ctx=head + "<|turn>user\n" + user_ru + "<turn|>" + tail))
with open(out, "w") as f:
    for x in done:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
print("asked", len(items), "matched", len(done), "missed", len(miss), miss[:10])
print(repr(done[0]["ctx"]))
print(repr(done[1]["ctx"][:400]))
