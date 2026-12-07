"""Compact FlexAttention block metadata for GPU-resident KV."""

import math

import torch
from torch.nn import functional as F

from engram.kv_chunks import pool_reps, quest_scores


@torch.no_grad()
def block_plan(query, key, cfg, layer_index, scale):
    block, chunk = cfg["prefill_block"], cfg["chunk"]
    sink, window = cfg["sink_chunks"], cfg["window_chunks"]
    b, h, length, dim = query.shape
    kv = key.shape[1]
    n = math.ceil(length / chunk)
    keys = F.pad(key, (0, 0, 0, n * chunk - length)).unflatten(-2, (n, chunk)).float()
    score = cfg["score"]
    if score == "quest":
        lo, hi = keys.amin(3), keys.amax(3)
    elif score == "pool":
        pool = cfg["pool"][str(layer_index)]
        reps = pool_reps(keys, pool["P"].to(key.device))
        temp = pool["t"].to(key.device).float().exp()
    else:
        means = keys.mean(3)
    del keys
    starts = torch.arange(0, length, block, device=query.device) // chunk
    indices = torch.arange(n, device=query.device)
    mode = cfg["per_group"]
    parts, counts = [], []
    for at in range(0, starts.numel(), 16):
        q = query[:, :, at * block:(at + 16) * block:block].float().unflatten(1, (kv, -1))
        if score == "quest":
            g = quest_scores(q, lo, hi)
        elif score == "pool":
            g = (torch.einsum("bgrtd,bgnmd->bgrtnm", q, reps) * scale).logsumexp(-1) * temp
        else:
            g = torch.einsum("bgrtd,bgnd->bgrtn", q, means)
        if mode == "head":
            g = g.flatten(1, 2)
        elif score == "pool":
            g = g.logsumexp(2) if mode else g.logsumexp((1, 2))[:, None]
        else:
            g = g.sum(2) if mode else g.sum((1, 2))[:, None]
        first = starts[at:at + 16]
        left = (first - window + 1).clamp_min(sink)
        allowed = (indices >= sink) & (indices < left[:, None]) & (indices < first[:, None])
        values, picked = g.masked_fill(~allowed, -torch.inf).topk(min(cfg["sel_k"], n))
        picked = picked.masked_fill(~values.isfinite(), n)
        window_ids = left[:, None] + torch.arange(window + block // chunk, device=query.device)
        window_ids = window_ids.masked_fill((window_ids >= n) | (window_ids >= first[:, None] + block // chunk), n)
        sink_ids = torch.arange(min(sink, n), device=query.device).expand(first.numel(), -1)
        fixed = torch.cat((sink_ids, window_ids), dim=-1).expand(*picked.shape[:-1], -1)
        combined = torch.cat((fixed, picked), dim=-1).sort(dim=-1).values
        valid = combined < n
        counts.append(valid.sum(dim=-1, dtype=torch.int32))
        parts.append(combined.masked_fill(~valid, 0).to(torch.int32))
    count, ids = torch.cat(counts, -1), torch.cat(parts, -2)
    if mode is True:
        count, ids = (x.repeat_interleave(h // kv, dim=1) for x in (count, ids))
    return count, ids


def attend(flex, query, key, value, cfg, layer_index, scale):
    from torch.nn.attention.flex_attention import BlockMask

    count, ids = block_plan(query, key, cfg, layer_index, scale)

    def causal(_batch, _head, q, k):
        return q >= k

    block, chunk = cfg["prefill_block"], cfg["chunk"]
    mask = BlockMask.from_kv_blocks(count, ids, BLOCK_SIZE=(block, chunk), mask_mod=causal,
                                   seq_lengths=(query.shape[-2], key.shape[-2]), compute_q_blocks=False)
    return flex(query, key, value, block_mask=mask, enable_gqa=query.shape[1] != key.shape[1], scale=scale,
                kernel_options={"BLOCK_M": min(block, 64), "BLOCK_N": min(chunk, 64)})
