"""Trace the first Qwen3 attention layer on a 32k multiquery prompt without loading the full model."""
import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, rotate_half

from engram.disk_decode import DiskPrefix
from ruler_eval import Builder, task


def sequence(model_dir, text, ctx):
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    data = np.array(tok.encode(text.read_text()).ids)
    rng = np.random.default_rng([21, ctx, 4])
    tokens, answer, _, _ = task("niah_multiquery", Builder(tok, data, rng), ctx, rng)
    return torch.tensor(tokens), answer


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--cold", action="store_true", help="request file page eviction before each step")
    p.add_argument("--ram-keys", action="store_true")
    p.add_argument("--ctx", type=int, default=32768)
    a = p.parse_args()
    if a.ctx < 2048:
        p.error("the fixed 1024-token window comparison requires --ctx >= 2048")
    ids, answer = sequence(a.model, a.text, a.ctx)
    unique, inverse = ids.unique(return_inverse=True)
    cfg = Qwen3Config.from_pretrained(a.model)
    weights = json.loads((a.model / "model.safetensors.index.json").read_text())["weight_map"]
    def weight(name, rows=None):
        with safe_open(a.model / weights[name], framework="pt") as f:
            t = f.get_tensor(name)
            if rows is not None:
                t = t[rows]
            return t.float()

    def norm(x, w):
        return F.rms_norm(x, (x.shape[-1],), weight(w), eps=cfg.rms_norm_eps)
    embedding = weight("model.embed_tokens.weight", unique)
    if not embedding.abs().amax(-1).gt(0).all():
        raise ValueError("missing checkpoint embedding rows")
    x = norm(embedding, "model.layers.0.input_layernorm.weight")
    attn = "model.layers.0.self_attn."
    rot = Qwen3RotaryEmbedding(cfg)
    cos, sin = rot(x, torch.arange(len(ids))[None])
    def project(which):
        y = F.linear(x, weight(attn + which + "_proj.weight")).unflatten(-1, (-1, cfg.head_dim))
        if which != "v":
            y = norm(y, attn + which + "_norm.weight")
        y = y[inverse].transpose(0, 1)[None]
        return y if which == "v" else y * cos[:, None] + rotate_half(y) * sin[:, None]

    k, v, q = project("k"), project("v"), project("q")
    prefix = answer - 4
    with tempfile.TemporaryDirectory() as tmp:
        store = DiskPrefix(k[:, :, :prefix], v[:, :, :prefix], Path(tmp) / "v", 32,
                           disk_keys=not a.ram_keys, index=not a.ram_keys)
        paths = [store.path] if a.ram_keys else [store.path, store.key_path]

        def drop_file_pages():
            if a.cold:
                for path in paths:
                    with open(path, "rb") as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

        if a.cold:
            for path in paths:
                with open(path, "rb") as f:
                    os.fsync(f.fileno())
        # Reuse the file index for the fixed-budget diagnostic, or compute its min/max in RAM.
        if store.index is None:
            full_chunks = k[:, :, :prefix // 32 * 32].unflatten(2, (-1, 32))[0]
            bounds = (full_chunks.amin(2), full_chunks.amax(2))
        else:
            bounds = store.index[:2]
        group_diameter = v.amax(2) - v.amin(2)
        diameter = group_diameter.repeat_interleave(cfg.num_attention_heads // cfg.num_key_value_heads, 1)
        worst_fraction = 0.0
        reads, errors, dense_ms, adaptive_ms = [], [], [], []
        omitted = {f"{method}{n}": [] for method in ("quest", "oracle") for n in (64, 128)}
        scale = 1 / math.sqrt(cfg.head_dim)
        for i in range(prefix, len(ids) - 1):
            inputs = (q[:, :, i:i+1], k[:, :, prefix:i+1], v[:, :, prefix:i+1], scale)
            # Same sink (1 chunk), window (32 chunks), and per-head budget as the 32k study.
            query = q[0, :, i].reshape(store.shape[0], -1, cfg.head_dim)
            logits = query @ k[0, :, :i+1].transpose(1, 2)
            probs = (logits * scale).softmax(-1)
            end = max(1, i // 32 - 32 + 1)
            mass = probs[:, :, 32:end*32].unflatten(-1, (-1, 32)).sum(-1)
            lo, hi = (bound[:, 1:end] for bound in bounds)
            quest = query.clamp_min(0) @ hi.transpose(1, 2) + query.clamp_max(0) @ lo.transpose(1, 2)
            for n in (64, 128):
                for method, score in (("quest", quest), ("oracle", mass)):
                    idx = score.topk(min(n, score.shape[-1])).indices
                    lost = mass.sum(-1) - mass.gather(-1, idx).sum(-1)
                    omitted[f"{method}{n}"].extend(lost.flatten().tolist())
            if i == prefix:
                store.attend(*inputs, epsilon=0)
            drop_file_pages()
            t = time.perf_counter()
            ref = store.attend(*inputs, epsilon=0)
            dense_ms.append(1000 * (time.perf_counter() - t))
            store.bytes_read = store.key_bytes_read = 0
            drop_file_pages()
            t = time.perf_counter()
            out = store.attend(*inputs, epsilon=.01)
            adaptive_ms.append(1000 * (time.perf_counter() - t))
            reads.append([store.key_bytes_read, store.bytes_read])
            error = (out - ref).abs()
            errors.append(float(error.max()))
            worst_fraction = max(worst_fraction, float((error / diameter[:, None].clamp_min(1e-12)).max()))
        if worst_fraction > .01001:
            raise AssertionError(f"coordinate bound exceeded: {worst_fraction}")
        print(json.dumps(dict(ctx=a.ctx, ram_keys=a.ram_keys, cold_hint=a.cold, prefix=prefix, steps=len(reads), dense_bytes=2*prefix*store.width*store.shape[0],
                              mean_kv_bytes=np.mean(reads, axis=0).tolist(), max_abs=max(errors),
                              dense_ms=np.median(dense_ms), adaptive_ms=np.median(adaptive_ms),
                              max_error_over_coordinate_range=worst_fraction,
                              mean_omitted={key: np.mean(val) for key, val in omitted.items()})))


if __name__ == "__main__":
    main()
