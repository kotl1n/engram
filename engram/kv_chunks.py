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
