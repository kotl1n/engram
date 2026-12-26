"""Tensor groups of Gemma 4 12B used for sensitivity probing (same interface as qwen35-opt)."""

N_LAYERS = 48
FULL = [i for i in range(N_LAYERS) if i % 6 == 5]   # full attention: one KV head of 512, tied K = V
SLIDING = [i for i in range(N_LAYERS) if i % 6 != 5]  # 1024-token sliding window: 8 KV heads of 256

KEEP_BF16 = []   # no tiny matrices here


def chunks(xs, k):
    n = len(xs)
    return [xs[n * j // k: n * (j + 1) // k] for j in range(k)]


def groups():
    g = {"embd": ["token_embd.weight"]}          # also the output head (tied)
    for name in ("ffn_up", "ffn_gate", "ffn_down"):
        for j, layers in enumerate(chunks(list(range(N_LAYERS)), 4)):
            g[f"{name}_{j}"] = [f"blk.{i}.{name}.weight" for i in layers]
    for j, layers in enumerate(chunks(SLIDING, 4)):
        g[f"swa_qkv_{j}"] = [f"blk.{i}.{n}.weight" for i in layers for n in ("attn_q", "attn_k", "attn_v")]
    for j, layers in enumerate(chunks(SLIDING, 2)):
        g[f"swa_out_{j}"] = [f"blk.{i}.attn_output.weight" for i in layers]
    for j, layers in enumerate(chunks(FULL, 2)):
        g[f"full_qk_{j}"] = [f"blk.{i}.{n}.weight" for i in layers for n in ("attn_q", "attn_k")]
    g["full_out"] = [f"blk.{i}.attn_output.weight" for i in FULL]
    return g
