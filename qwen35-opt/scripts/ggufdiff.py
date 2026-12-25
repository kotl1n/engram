"""Compare tensor types and bytes of two GGUF files (tensors of the first one)."""
import sys
sys.path.insert(0, sys.argv[3])
from gguf import GGUFReader

a, b = GGUFReader(sys.argv[1]), GGUFReader(sys.argv[2])
bt = {t.name: t for t in b.tensors}
diff = []
for t in a.tensors:
    u = bt.get(t.name)
    if u is None:
        diff.append((t.name, "missing"))
    elif t.tensor_type != u.tensor_type:
        diff.append((t.name, f"type {t.tensor_type.name} vs {u.tensor_type.name}"))
    elif t.data.tobytes() != u.data.tobytes():
        diff.append((t.name, f"bytes differ ({t.tensor_type.name})"))
print(f"{len(a.tensors)} tensors compared, {len(diff)} differ; only in second: {len(set(bt) - {t.name for t in a.tensors})}")
for d in diff[:20]:
    print(" ", *d)
