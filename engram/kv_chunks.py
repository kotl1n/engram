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


def quest_scores_packed(query, lc, hc, base, step, bits):
    """`quest_scores` straight from packed bounds, without materializing float bounds.

    Per group of channels: sum_d q+ hi + q- lo = base * sum_d q + step * sum_d (q+ hc + q- lc), so the codes enter
    one small matmul per group. query [B, G, R, T, D]."""
    if bits == 4:
        lc, hc = (torch.stack([c & 15, c >> 4], -1).flatten(-2) for c in (lc, hc))
    k = base.shape[-1]
    dtype = torch.bfloat16 if query.is_cuda else torch.float32                  # codes <= 255 are exact in bf16
    q = query.float().unflatten(-1, (k, -1))                                    # [B, G, R, T, K, Gs]
    hi = torch.einsum("bgrtkd,bgnkd->bgrtnk", q.clamp_min(0).to(dtype), hc.unflatten(-1, (k, -1)).to(dtype))
    lo = torch.einsum("bgrtkd,bgnkd->bgrtnk", q.clamp_max(0).to(dtype), lc.unflatten(-1, (k, -1)).to(dtype))
    codes = (hi.float() + lo.float()) * step[:, :, None, None]
    return (codes + q.sum(-1)[..., None, :] * base[:, :, None, None]).sum(-1)


def pack_reps(reps, bits):
    """Symmetric codes for pooled representatives [B, G, N, M, D]: (codes int8 [..., D] or packed 4-bit [..., D/2],
    scale fp32 [B, G, N, M]). A dot product q.r is scale * (q . codes)."""
    top = 2 ** (bits - 1) - 1
    r = reps.float()
    scale = (r.abs().amax(-1) / top).clamp_min(1e-8)
    codes = (r / scale[..., None]).round().clamp(-top, top).to(torch.int8)
    if bits == 4:
        u = (codes + 8).to(torch.uint8)
        codes = u[..., 0::2] | (u[..., 1::2] << 4)
    return codes, scale


def rep_dots_packed(query, codes, scale, bits):
    """q . r for packed representatives. query [B, G, R, T, D] -> [B, G, R, T, N, M]."""
    if bits == 4:
        codes = torch.stack([(codes & 15).to(torch.int8) - 8, (codes >> 4).to(torch.int8) - 8], -1).flatten(-2)
    dtype = torch.bfloat16 if query.is_cuda else torch.float32                  # |codes| <= 127 is exact in bf16
    dots = torch.einsum("bgrtd,bgnmd->bgrtnm", query.to(dtype), codes.to(dtype)).float()
    return dots * scale[:, :, None, None]
