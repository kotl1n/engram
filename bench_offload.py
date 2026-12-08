"""
Сквозная генерация с кэшем префикса на CPU (engram/hf_offload.py) против полного внимания.
  скорость: случайные токены длины --ctx, мс/токен для gpu (кэш на GPU, sdpa), cpu_full (весь префикс с CPU на
            каждом шаге), cpu_sel (выбранные чанки);
  качество: passkey-задачи (ruler_eval) длины --qctx, ответ генерируется жадно, сравнение с правильным.

  python bench_offload.py --model Qwen/Qwen3-4B --pool pool.pt --ctx 32768 131072 --qctx 32768 --n 20
"""
import argparse, json, os, time
import numpy as np
import torch

from engram.hf_offload import cache_argument, offload, slot_miss_rate


def load(name, ctx):
    from transformers import AutoModelForCausalLM, AutoConfig
    cfg = AutoConfig.from_pretrained(name)
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg       # multimodal configs nest the text model
    rp = dict(getattr(tc, "rope_parameters", None) or getattr(tc, "rope_scaling", None) or {})
    original = rp.get("original_max_position_embeddings", 32768 if tc.model_type == "qwen3"
                      and tc.max_position_embeddings == 40960 else tc.max_position_embeddings)
    if ctx > original:
        theta = rp.get("rope_theta", getattr(tc, "rope_theta", 1e6))
        rp.update(rope_type="yarn", rope_theta=theta, factor=ctx / original,
                  original_max_position_embeddings=original)
        if hasattr(tc, "rope_parameters"):
            tc.rope_parameters = rp
        else:
            tc.rope_scaling = rp
        tc.max_position_embeddings = ctx
    # With GQA, PyTorch's default SDPA dispatch can pick the math backend, which materializes the full attention
    # matrix (>93 GiB for a 64k prefill on Qwen3-4B). Flash/memory-efficient kernels need 12 GiB there.
    torch.backends.cuda.enable_math_sdp(False)
    m = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    # Qwen4: the per-layer n-gram embedding table (~41 GB) is only gathered from and runs on its weight's device;
    # keep it in host RAM and move everything else to the GPU.
    tables = [(mod, mod.ngram_embedding) for mod in m.modules() if hasattr(mod, "ngram_embedding")]
    for mod, _ in tables:
        del mod.ngram_embedding
    m.cuda()
    for mod, emb in tables:
        mod.ngram_embedding = emb
    return m.eval()
