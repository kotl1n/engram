import argparse
import gc
import json
import os
import struct
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from tokenizers import Tokenizer
from engram.qwen import QwenEngram


def read_engram_header(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"ENGRAM01":
            raise ValueError(f"bad magic in {path}: {magic!r}")
        (n,) = struct.unpack("<I", f.read(4))
        return json.loads(f.read(n).decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("ENGRAM_WORK", "."))
    ap.add_argument("--model", help="HF model directory (default: <work>/lin)")
    ap.add_argument("--gguf", help="GGUF model file (default: <work>/lin-f32.gguf)")
    ap.add_argument("--adapter", help="Exported engram.bin file (default: <work>/engram_zs.bin)")
    ap.add_argument("--pt-adapter", help="Optional PyTorch adapter directory containing engram_adapter.pt")
    ap.add_argument("--bin", help="Path to llama-engram binary (default: <work>/llama.cpp/build/bin/llama-engram)")
    ap.add_argument("--tol", type=float, default=0.005, help="Max allowed mean|d| NLL per token")
    a = ap.parse_args()

    S = a.work
    model_dir = a.model or f"{S}/lin"
    gguf_path = a.gguf or f"{S}/lin-f32.gguf"
    eng_bin = a.adapter or f"{S}/engram_zs.bin"
    llama_bin = a.bin or f"{S}/llama.cpp/build/bin/llama-engram"

    hdr = read_engram_header(eng_bin)
    T = 1536
    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    with open(f"{S}/llama.cpp/README.md", "r", encoding="utf-8") as f:
        text = f.read()
    with open(f"{S}/llama.cpp/src/llama-graph.cpp", "r", encoding="utf-8") as f:
        text += f.read()
    ids = tok.encode(text).ids[:T]
    np.asarray(ids, "<i4").tofile(f"{S}/toks.bin")

    kw = {
        k: hdr[k]
        for k in ("chunk", "sinks", "slots", "write_layer", "route_every", "d_sig",
                  "mem_offset", "mem_bias", "window_chunks")
        if k in hdr
    }
    m = QwenEngram.from_pretrained(model_dir, dtype=torch.float32, reread_k=0, **kw).eval()
    if a.pt_adapter:
        m.load_engram(a.pt_adapter)
    x = torch.tensor(ids)[None]
    res = {}
    with torch.no_grad():
        for name, topk in (("no-memory", 0), ("memory", hdr.get("top_k", 8))):
            m.c.top_k = topk
            lg = m(x)[0]
            res[name] = F.cross_entropy(lg[:-1], x[0, 1:], reduction="none").numpy()
    del m
    gc.collect()

    failed = False
    for name, extra in (("no-memory", ["--no-memory"]), ("memory", [])):
        subprocess.run(
            [
                llama_bin, "-m", gguf_path, "-a", eng_bin,
                "--eval-tokens", f"{S}/toks.bin", "--dump", f"{S}/nll_{name}.bin", "-t", "4",
            ] + extra,
            check=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        )
        lc = np.fromfile(f"{S}/nll_{name}.bin", dtype="<f4")
        pt = res[name]
        if lc.shape != pt.shape or not np.isfinite(lc).all():
            print(f"FAIL {name}: shape {lc.shape} vs {pt.shape}, finite={np.isfinite(lc).all()}", file=sys.stderr)
            failed = True
            continue
        d = np.abs(lc - pt)
        far = slice(256, None)
        mean_d = float(d.mean())
        print(
            f"{name:10s} PyTorch NLL {pt.mean():.4f} | llama.cpp {lc.mean():.4f} | "
            f"max|d| {d.max():.4f} mean|d| {mean_d:.5f} | "
            f"после 256 ток.: PyTorch {pt[far].mean():.4f} llama.cpp {lc[far].mean():.4f}"
        )
        if mean_d > a.tol:
            print(f"FAIL {name}: mean|d|={mean_d:.5f} > tol={a.tol:.5f}", file=sys.stderr)
            failed = True

    if not failed:
        nll_mem = np.fromfile(f"{S}/nll_memory.bin", "<f4")
        nll_nomem = np.fromfile(f"{S}/nll_no-memory.bin", "<f4")
        print(
            "эффект памяти: PyTorch %.4f, llama.cpp %.4f"
            % (res["memory"][256:].mean() - res["no-memory"][256:].mean(),
               nll_mem[256:].mean() - nll_nomem[256:].mean())
        )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
