import os; os.environ["TRITON_INTERPRET"] = "1"
import torch, triton, math
from engram.kv_pages import KVPages
from engram.mapped_decode import _fill_misses_q4
torch.manual_seed(0)
g, n, c, d = 2, 7, 32, 64
k = torch.randn(1, g, n, c, d) * torch.linspace(0.2, 5, d); v = torch.randn_like(k)
for kb, vb, vg in ((4, 4, 32), (4, 2, 32), (2, 2, 32), (4, 2, 64)):
  store = KVPages(k.flatten(2, 3), 3, c, kb, value_bits=vb, value_group=vg)
  store.append(k, v)
  addr = torch.tensor([[t.data_ptr() for t in p] for p in store.pages], dtype=torch.int64)
  chunks = torch.tensor([[6, 0, 4], [1, 5, 2]]); slots_idx = torch.tensor([[0, 2, 1], [1, 0, 2]]); miss = torch.ones_like(chunks, dtype=torch.bool)
  K = torch.zeros(g, 3, c, d, dtype=torch.bfloat16); V = torch.zeros_like(K)
  _fill_misses_q4[(3, g)](addr, chunks, slots_idx, miss, K, V, 3, 3, 3, c, d, store.value_group, triton.next_power_of_2(c * d), kb, vb)
  rows = torch.arange(g).repeat_interleave(3)
  rk, rv = store.read(rows, chunks.reshape(-1))
  for r in range(g):
      for j in range(3):
          s = slots_idx[r, j]
          assert torch.allclose(K[r, s].float(), rk[r * 3 + j].bfloat16().float(), atol=0, rtol=1e-2), (r, j, (K[r, s].float() - rk[r * 3 + j].float()).abs().max())
          assert torch.allclose(V[r, s].float(), rv[r * 3 + j].bfloat16().float(), atol=0, rtol=1e-2)
print("low-bit mapped fill matches portable read")

# packed slot cache: copy packed chunks into a cache laid out as one page, then unpack hits from it
from engram.mapped_decode import _copy_packed
for kb, vb in ((4, 4), (4, 2)):
    store = KVPages(k.flatten(2, 3), 3, c, kb, value_bits=vb)
    store.append(k, v)
    addr = torch.tensor([[t.data_ptr() for t in p] for p in store.pages], dtype=torch.int64)
    cap = 5
    nk, nv, gk, gv = c * d * kb // 8, c * d * vb // 8, d, c * d // store.value_group
    parts = [torch.zeros(g, cap, nk, dtype=torch.uint8), torch.zeros(g, cap, nv, dtype=torch.uint8)]
    for _ in range(2):
        parts += [torch.zeros(g, cap, gk, dtype=torch.float16), torch.zeros(g, cap, gv, dtype=torch.float16)]
    table = torch.tensor([[t.data_ptr() for t in parts]], dtype=torch.int64)
    chunks = torch.tensor([[6, 0, 4], [1, 5, 2]]); slots_idx = torch.tensor([[4, 2, 1], [0, 3, 2]])
    miss = torch.ones_like(chunks, dtype=torch.bool)
    _copy_packed[(3, g)](addr, chunks, slots_idx, miss, table, 3, cap, 3, nk, nv, gk, gv, 512)
    K = torch.zeros(g, 3, c, d, dtype=torch.bfloat16); V = torch.zeros_like(K)
    order = torch.arange(3).expand(g, -1).contiguous()
    _fill_misses_q4[(3, g)](table, slots_idx, order, miss, K, V, 3, 3, cap, c, d, store.value_group,
                            triton.next_power_of_2(c * d), kb, vb)
    rk, rv = store.read(torch.arange(g).repeat_interleave(3), chunks.reshape(-1))
    assert torch.allclose(K.float(), rk.view(g, 3, c, d).bfloat16().float(), atol=0, rtol=1e-2)
    assert torch.allclose(V.float(), rv.view(g, 3, c, d).bfloat16().float(), atol=0, rtol=1e-2)
print("packed slot cache round trip matches portable read")
