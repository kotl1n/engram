"""Tensor groups of Qwen3.5-4B used for sensitivity probing."""

N_LAYERS = 32
FULL = [i for i in range(N_LAYERS) if i % 4 == 3]     # gated full attention
LINEAR = [i for i in range(N_LAYERS) if i % 4 != 3]   # Gated DeltaNet

# tiny 2560x32 tensors: always kept in BF16
KEEP_BF16 = [f"blk.{i}.{n}.weight" for i in LINEAR for n in ("ssm_alpha", "ssm_beta")]


def chunks(xs, k):
    n = len(xs)
    return [xs[n * j // k: n * (j + 1) // k] for j in range(k)]


def groups():
    g = {"embd": ["token_embd.weight"]}
    for name in ("ffn_up", "ffn_gate", "ffn_down"):
        for j, layers in enumerate(chunks(list(range(N_LAYERS)), 4)):
            g[f"{name}_{j}"] = [f"blk.{i}.{name}.weight" for i in layers]
    for j, layers in enumerate(chunks(LINEAR, 3)):
        g[f"lin_qkv_{j}"] = [f"blk.{i}.attn_qkv.weight" for i in layers]
    for j, layers in enumerate(chunks(LINEAR, 2)):
        g[f"lin_gate_{j}"] = [f"blk.{i}.attn_gate.weight" for i in layers]
    for j, layers in enumerate(chunks(LINEAR, 3)):
        g[f"lin_out_{j}"] = [f"blk.{i}.ssm_out.weight" for i in layers]
    for j, layers in enumerate(chunks(FULL, 2)):
        g[f"att_qkv_{j}"] = [f"blk.{i}.{n}.weight" for i in layers for n in ("attn_q", "attn_k", "attn_v")]
    g["att_out"] = [f"blk.{i}.attn_output.weight" for i in FULL]
    return g
