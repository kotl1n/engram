"""Summarise tensor types/sizes of GGUF files: python ggtypes.py a.gguf b.gguf ..."""
import os, sys, re, collections
if os.environ.get("LLAMA_SRC"):  # else the installed gguf package
    sys.path.insert(0, os.path.join(os.environ["LLAMA_SRC"], "gguf-py"))
import gguf
tables = []
for path in sys.argv[1:]:
    r = gguf.GGUFReader(path)
    rows = collections.OrderedDict()
    for t in r.tensors:
        key = re.sub(r"\.\d+\.", ".N.", t.name)
        ty = t.tensor_type.name
        rows.setdefault(key, collections.Counter())[ty] += 1
    tot = sum(t.n_bytes for t in r.tensors)
    elems = sum(int(t.n_elements) for t in r.tensors)
    print(f"== {path.split('/')[-1]}: {len(r.tensors)} tensors, {tot/1e9:.3f} GB, {elems/1e9:.3f} G params, {tot*8/elems:.2f} bpw")
    tables.append(rows)
keys = list(tables[0])
for k in keys:
    print(f"{k:42s}", " | ".join(",".join(f"{a}x{b}" for a, b in tb.get(k, {}).items()) for tb in tables))
