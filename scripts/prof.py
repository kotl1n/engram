"""Где тратится время шага обучения: данные / forward / backward."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np
from engram import EngramConfig, EngramLM
from engram.data import recall_batch
from train import PRESETS
mode, T, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = "cuda"
m = EngramLM(EngramConfig(vocab_size=256, mode=mode, **PRESETS["small"])).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
g = np.random.default_rng(0)
t = time.perf_counter()
for _ in range(5): x, y = recall_batch(B, T, 8, device=dev, gen=g)
print("data", (time.perf_counter() - t) / 5)
def sync(): torch.cuda.synchronize()
for i in range(8):
    sync(); t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = m(x, y)
    sync(); t1 = time.perf_counter()
    loss.backward(); opt.step(); opt.zero_grad()
    sync(); t2 = time.perf_counter()
    if i >= 3: print(f"fwd {t1-t0:.3f} bwd+opt {t2-t1:.3f}")
print("peak GB", torch.cuda.max_memory_allocated() / 1e9)
print(torch.cuda.get_device_name(), torch.backends.cuda.flash_sdp_enabled())
