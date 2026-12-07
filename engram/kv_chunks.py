"""Scoring primitives shared by the resident, RAM and disk KV paths."""

import torch


def quest_scores(query, lower, upper):
    """Per-head upper bound on q·k in each chunk.

    query: [batch, kv_groups, heads_per_group, queries, dim]
    lower and upper: [batch, kv_groups, chunks, dim].
    """
    query = query.to(upper.dtype)
    return (
        torch.einsum("bgrtd,bgnd->bgrtn", query.clamp_min(0), upper)
        + torch.einsum("bgrtd,bgnd->bgrtn", query.clamp_max(0), lower)
    ).float()


def pool_reps(keys, probes):
    """Attention-pool [B,G,N,C,D] into [B,G,N,M,D]."""
    weights = torch.einsum("bgncd,gmd->bgncm", keys, probes.float()) * keys.shape[-1] ** -0.5
    return torch.einsum("bgncm,bgncd->bgnmd", weights.softmax(3), keys)


def pack_bounds(lower, upper, bits, group=32):
    """Quest bounds in `bits` per value with outward rounding, so the packed box still contains every key.

    lower/upper [B, G, N, D] -> (low codes, high codes [B, G, N, D*bits/8] uint8, minimum and step [B, G, N, D/group])."""
    import math
    group = math.gcd(group, lower.shape[-1])
    lo = lower.float().unflatten(-1, (-1, group))
    hi = upper.float().unflatten(-1, (-1, group))
    base = lo.amin(-1, keepdim=True)
    step = ((hi.amax(-1, keepdim=True) - base) / (2 ** bits - 1)).clamp_min(1e-8)
    top = 2 ** bits - 1
    lc = ((lo - base) / step).floor().clamp(0, top).to(torch.uint8).flatten(-2)
    hc = ((hi - base) / step).ceil().clamp(0, top).to(torch.uint8).flatten(-2)
    if bits == 4:
        lc, hc = (c[..., 0::2] | (c[..., 1::2] << 4) for c in (lc, hc))
    # fp32: an fp16 base/step could round the box inward and break the bound.
    return lc, hc, base.squeeze(-1), step.squeeze(-1)


def unpack_bounds(lc, hc, base, step, bits):
    """Inverse of `pack_bounds`: float32 [B, G, N, D] lower and upper bounds."""
    if bits == 4:
        lc, hc = (torch.stack([c & 15, c >> 4], -1).flatten(-2) for c in (lc, hc))
    group = lc.shape[-1] // base.shape[-1]
    out = []
    for c in (lc, hc):
        out.append((c.float().unflatten(-1, (-1, group)) * step[..., None] + base[..., None]).flatten(-2))
    return out
