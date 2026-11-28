import os, sys, numpy as np, torch, torch.nn.functional as F, subprocess, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from tokenizers import Tokenizer
from engram.qwen import QwenEngram
S = os.environ.get('ENGRAM_WORK', '.')  # папка с lin/ (HF-модель), llama.cpp/ (собранный), lin-f32.gguf, engram_zs.bin
T = 1536
tok = Tokenizer.from_file(f'{S}/lin/tokenizer.json')
text = open(f'{S}/llama.cpp/README.md').read() + open(f'{S}/llama.cpp/src/llama-graph.cpp').read()
ids = tok.encode(text).ids[:T]
np.asarray(ids, np.int32).tofile(f'{S}/toks.bin')
m = QwenEngram.from_pretrained(f'{S}/lin', dtype=torch.float32, reread_k=0).eval()
x = torch.tensor(ids)[None]
res = {}
with torch.no_grad():
    for name, topk in (("no-memory", 0), ("memory", 8)):
        m.c.top_k = topk
        lg = m(x)[0]
        res[name] = F.cross_entropy(lg[:-1], x[0, 1:], reduction='none').numpy()
del m
import gc; gc.collect()
for name, extra in (("no-memory", ["--no-memory"]), ("memory", [])):
    subprocess.run([f'{S}/llama.cpp/build/bin/llama-engram', '-m', f'{S}/lin-f32.gguf', '-a', f'{S}/engram_zs.bin',
                    '--eval-tokens', f'{S}/toks.bin', '--dump', f'{S}/nll_{name}.bin', '-t', '4'] + extra,
                   check=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    lc = np.fromfile(f'{S}/nll_{name}.bin', dtype=np.float32)
    pt = res[name]
    d = np.abs(lc - pt)
    far = slice(256, None)
    print(f"{name:10s} PyTorch NLL {pt.mean():.4f} | llama.cpp {lc.mean():.4f} | max|d| {d.max():.4f} mean|d| {d.mean():.5f} | "
          f"после 256 ток.: PyTorch {pt[far].mean():.4f} llama.cpp {lc[far].mean():.4f}")
print("эффект памяти: PyTorch %.4f, llama.cpp %.4f" % (res['memory'][256:].mean() - res['no-memory'][256:].mean(),
      np.fromfile(f'{S}/nll_memory.bin', np.float32)[256:].mean() - np.fromfile(f'{S}/nll_no-memory.bin', np.float32)[256:].mean()))
