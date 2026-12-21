"""Paged KV offload for decoder-only Hugging Face models with full attention."""

import inspect
import math
import weakref
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from transformers.cache_utils import Cache, DynamicLayer

from engram.kv_chunks import (pack_bounds, pack_reps, pool_reps, quest_scores, quest_scores_packed, rep_dots_packed,
                               unpack_bounds)
from engram.kv_pages import KVPages, PackedSlotCache, SlotCache


NAME = "engram_offload"


@dataclass(frozen=True)
class Options:
    chunk: int = 32
    window_chunks: int = 32
    sink_chunks: int = 1
    sel_k: int = 256
    score: str = "quest"
    pool: object = None
    mode: str = "sparse"
    gpu_slots: int = 0
    packed_slots: bool = False                                                  # keep the GPU slot cache packed (mapped low-bit)
    sum_dtype: torch.dtype = torch.float32
    capacity: int | None = None
    prefill_block: int = 0
    prefill_queries: int = 4
    dense_tail_layers: int = 0          # last full-attention layers that attend to the whole archive
    page_chunks: int = 2048
    kv_int8: bool = False
    summary_bits: int = 0                                                       # 0 = sum_dtype; 8 or 4 = packed Quest bounds
    kv_bits: int = 0                                                            # 0 native, 8, 4 (Q4_1-like), 2 (KIVI-like)
    value_bits: int = 0                                                         # 0: same as kv_bits; else 2 or 4 (K4/V2)
    value_group: int = 0                                                        # channels per value scale; 0: 64 at 4 bits, 32 at 2
    summary_group: int = 0
    summary_top_groups: int = 8
    spill_directory: str | None = None
    ram_pages: int = 0
    mapped_decode: bool = False

    def __post_init__(self):
        if min(self.chunk, self.window_chunks, self.page_chunks, self.summary_top_groups, self.prefill_queries) < 1:
            raise ValueError("chunk, window_chunks, page_chunks, summary_top_groups and prefill_queries must be positive")
        if min(self.sink_chunks, self.sel_k, self.gpu_slots, self.prefill_block, self.ram_pages, self.dense_tail_layers) < 0:
            raise ValueError("sink, selection and storage sizes must be nonnegative")
        if self.summary_group < -1:
            raise ValueError("summary_group must be -1 (adaptive), 0 (flat), or a positive group size")
        if self.mode not in ("full", "sparse") or self.score not in ("quest", "mean", "pool"):
            raise ValueError("invalid offload mode or score")
        if self.score == "pool" and self.pool is None:
            raise ValueError("pool scoring requires representatives")
        if self.summary_group and self.score != "quest":
            raise ValueError("hierarchical selection requires Quest summaries")
        if self.summary_bits not in (0, 4, 8) or (self.summary_bits and (self.score == "mean" or self.summary_group)):
            raise ValueError("summary_bits must be 0, 4 or 8 and needs flat Quest or pool summaries")
        if self.kv_bits not in (0, 2, 4, 8) or (self.kv_int8 and self.kv_bits not in (0, 8)):
            raise ValueError("kv_bits must be 0, 2, 4 or 8")
        if self.packed_slots and not (self.mapped_decode and self.kv_bits in (2, 4)):
            raise ValueError("packed_slots needs mapped_decode with 2- or 4-bit pages")
        if self.mapped_decode and (self.kv_int8 or self.kv_bits not in (0, 2, 4) or self.spill_directory or self.summary_group
                                   or (self.mode == "sparse" and not self.sel_k)):
            raise ValueError("mapped decode requires native, 4-bit or 2-bit RAM pages with flat summaries")


def _options(**kwargs):
    if isinstance(kwargs.get("pool"), str):
        kwargs["pool"] = torch.load(kwargs["pool"], map_location="cpu", weights_only=True)
    return Options(**kwargs)


def _flash_available(q, k, v):
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16) or q.shape[-1] % 8:
        return False
    params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, q.shape[1] != k.shape[1])
    return torch.backends.cuda.can_use_flash_attention(params)


def _part(q, k, v, scale, causal=False, mask=None):
    """Attention and log normalizer for one disjoint partition."""
    if not k.shape[-2]:
        return None
    if mask is None and _flash_available(q, k, v):
        out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, causal, False, scale=scale)
        return out.float(), lse
    b, h, t, d = q.shape
    g = k.shape[1]
    math_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    logits = (q.to(math_dtype).reshape(b, g, h // g, t, d) @ k.to(math_dtype)[:, :, None].transpose(-2, -1))
    logits = logits.reshape(b, h, t, -1) * scale
    if causal:
        logits = logits.masked_fill(torch.ones_like(logits[0, 0], dtype=torch.bool).triu(k.shape[-2] - t + 1), -torch.inf)
    if mask is not None:
        logits = logits.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else logits + mask
    lse = logits.logsumexp(-1)
    weights = (logits - lse.masked_fill(~lse.isfinite(), 0)[..., None]).exp()
    y = weights.reshape(b, g, h // g, t, -1) @ v.to(math_dtype)[:, :, None]
    return y.reshape(q.shape), lse


def _merge(first, second):
    if first is None or second is None:
        return first if second is None else second
    a, lse_a = first
    b, lse_b = second
    lse = torch.logaddexp(lse_a, lse_b)
    denom = lse.masked_fill(~lse.isfinite(), 0)
    return a * (lse_a - denom).exp()[..., None] + b * (lse_b - denom).exp()[..., None], lse


class SummaryBuffer:
    """Append summaries along the chunk axis without reallocating at every chunk."""
    def __init__(self, reserve=0):
        self.reserve = reserve
        self.length = 0
        self.parts = ()

    def append(self, *parts):
        end = self.length + parts[0].shape[2]
        old_cap = self.parts[0].shape[2] if self.parts else 0
        if end > old_cap:
            cap = max(end, self.reserve, old_cap + max(old_cap // 4, 1))
            buffers = tuple(x.new_empty(*x.shape[:2], cap, *x.shape[3:]) for x in parts)
            for new, old in zip(buffers, self.parts):
                new[:, :, :self.length].copy_(old[:, :, :self.length])
            self.parts = buffers
        for buf, x in zip(self.parts, parts):
            buf[:, :, self.length:end].copy_(x)
        self.length = end

    def views(self):
        return tuple(x[:, :, :self.length] for x in self.parts)


class OffloadLayer(DynamicLayer):
    """A resident tail plus append-only prefix pages. Each cache owns its own layer state."""
    is_croppable = False

    def __init__(self, cfg, index):
        super().__init__()
        self.cfg, self.index = cfg, index
        self.store = self.slots = None
        self.prefilling = False
        self.probe = None                        # a list while `attention_votes` collects chunk choices
        self.coarse = self.coarse_tail = None
        self.tail_length = 0
        self.failed = False
        self._ref = weakref.ref(self)

    def _init_buffers(self, key, value):
        cfg = self.cfg
        if cfg.mapped_decode and not key.is_cuda:
            raise ValueError("mapped decode requires a CUDA device")
        self.device, self.dtype = key.device, key.dtype
        self.is_initialized = True
        self._key = key.new_empty(*key.shape[:-2], 0, key.shape[-1])
        self._value = value.new_empty(*value.shape[:-2], 0, value.shape[-1])
        hint = math.ceil((cfg.capacity or key.shape[-2]) / cfg.chunk)
        # Equal pages that just cover the hint: 70k tokens in two 64k-token pages would pin 1.9x the RAM it needs.
        page = math.ceil(max(1, hint) / math.ceil(max(1, hint) / cfg.page_chunks))
        self.summary_group = max(1, math.isqrt(hint)) if cfg.summary_group == -1 else cfg.summary_group
        self.store = KVPages(key, page, cfg.chunk, cfg.kv_bits or (8 if cfg.kv_int8 else 0), cfg.spill_directory, cfg.ram_pages,
                             mapped=cfg.mapped_decode, value_bits=cfg.value_bits,
                             value_group=cfg.value_group)
        self.summaries = SummaryBuffer(hint)
        self.coarse = SummaryBuffer(math.ceil(hint / self.summary_group)) if self.summary_group else None
        self.sink_key, self.sink_value = self._key, self._value
        # Mapped decode with fewer slots than sel_k streams the selection each step instead of caching it.
        if cfg.gpu_slots and cfg.sel_k and cfg.mode == "sparse" and not (cfg.mapped_decode and cfg.gpu_slots < cfg.sel_k):
            count = max(cfg.gpu_slots, cfg.sel_k)
            self.slots = (PackedSlotCache(self.store, count) if cfg.packed_slots else
                          SlotCache(key, count, cfg.chunk, key.device if cfg.mapped_decode else "cpu"))
        if cfg.score == "pool" and cfg.mode == "sparse":
            weights = cfg.pool[str(self.index)]
            self.probes = weights["P"].to(key.device)
            self.temperature = weights["t"].to(key.device).float().exp().reshape(key.shape[1], -1, 1, 1)

    @property
    def prefix_length(self):
        return self.store.length * self.cfg.chunk if self.store is not None else 0

    def _publish(self):
        self.keys = self._key[..., :self.tail_length, :]
        self.values = self._value[..., :self.tail_length, :]
        self.keys._engram_layer = self._ref
        return self.keys, self.values

    def update(self, key_states, value_states, *args, **kwargs):
        if self.failed:
            raise RuntimeError("reset the offload cache after failed compaction")
        if self.store is None:
            self._init_buffers(key_states, value_states)
        if key_states.shape[:2] != self._key.shape[:2]:
            raise ValueError("offload caches require a fixed batch and KV head count")
        count = key_states.shape[-2]
        if count == 1 and self.tail_length >= self.cfg.window_chunks * self.cfg.chunk:
            self.compact(for_next_token=True)
        n = self.tail_length
        if n + count > self._key.shape[-2]:
            cap = max(self._key.shape[-2] * 2, n + count, 2 * self.cfg.chunk)
            for name in ("_key", "_value"):
                old = getattr(self, name)
                buf = old.new_empty(*old.shape[:-2], cap, old.shape[-1])
                buf[..., :n, :].copy_(old[..., :n, :])
                setattr(self, name, buf)
        self._key[..., n:n + count, :].copy_(key_states)
        self._value[..., n:n + count, :].copy_(value_states)
        self.tail_length = n + count
        return self._publish()

    def get_seq_length(self, *args, **kwargs):
        return self.prefix_length + self.tail_length

    def get_mask_sizes(self, query_length, *args, **kwargs):
        count = query_length.shape[0] if isinstance(query_length, torch.Tensor) else query_length
        return self.get_seq_length() + count, 0

    def reset(self):
        self.__init__(self.cfg, self.index)

    def snapshot(self):
        """State to return to later with `restore`, e.g. to ask several questions about one prefilled document."""
        if self.store is None:
            return None
        if self.coarse is not None:
            raise ValueError("snapshots need flat summaries (no summary_group)")
        n = self.tail_length
        return dict(tail=n, key=self._key[..., :n, :].clone(), value=self._value[..., :n, :].clone(),
                    sink=(self.sink_key, self.sink_value), chunks=self.store.length, summaries=self.summaries.length)

    def restore(self, state):
        if state is None:
            self.reset()
            return
        self.store.truncate(state["chunks"])
        self.summaries.length = state["summaries"]
        self.sink_key, self.sink_value = state["sink"]
        n = state["tail"]
        if self._key.shape[-2] < n:
            self._key = self._key.new_empty(*self._key.shape[:-2], n, self._key.shape[-1])
            self._value = torch.empty_like(self._key)
        self._key[..., :n, :].copy_(state["key"])
        self._value[..., :n, :].copy_(state["value"])
        self.tail_length = n
        self.failed = False
        if self.slots is not None:
            self.slots.clear()
        self._publish()

    def crop(self, *args, **kwargs):
        raise ValueError("paged offload does not support cache cropping")

    def reorder_cache(self, *args, **kwargs):
        raise ValueError("paged offload requires a fixed batch order")

    batch_repeat_interleave = batch_select_indices = reorder_cache

    def _summarize(self, key):
        dtype = self.cfg.sum_dtype
        if self.cfg.score == "quest":
            if self.cfg.summary_bits:
                return pack_bounds(key.amin(3), key.amax(3), self.cfg.summary_bits)
            return key.amin(3).to(dtype), key.amax(3).to(dtype)
        if self.cfg.score == "mean":
            return (key.float().mean(3).to(dtype),)
        reps = pool_reps(key.float(), self.probes)
        if self.cfg.summary_bits:
            return pack_reps(reps, self.cfg.summary_bits)
        return (reps.to(dtype),)

    def _append_summaries(self, key):
        if self.cfg.mode == "full":
            return
        parts = self._summarize(key)
        group = self.summary_group
        if not group:
            self.summaries.append(*parts)
            return
        self.summaries.append(*(part.cpu() for part in parts))
        if self.cfg.summary_group == -1 and self.summaries.length >= (2 * group) ** 2:
            # Rebuild only at geometric thresholds. Reduce the fine summaries in RAM.
            self.summary_group = group = math.isqrt(self.summaries.length)
            self.coarse = SummaryBuffer()
            self.coarse_tail = None
            lo, hi = self.summaries.views()
        elif self.coarse_tail is not None:
            lo, hi = (torch.cat((old, new), dim=2) for old, new in zip(self.coarse_tail, parts))
        else:
            lo, hi = parts
        n = lo.shape[2] // group * group
        if n:
            self.coarse.append(lo[:, :, :n].unflatten(2, (-1, group)).amin(3).to(key.device),
                               hi[:, :, :n].unflatten(2, (-1, group)).amax(3).to(key.device))
        self.coarse_tail = (tuple(part[:, :, n:].to(key.device, copy=True) for part in (lo, hi))
                            if n < lo.shape[2] else None)

    def compact(self, shrink=False, for_next_token=False):
        if self.store is None:
            return
        cfg = self.cfg
        current = self.tail_length if for_next_token else self.tail_length - 1
        chunks = current // cfg.chunk - cfg.window_chunks + 1
        if chunks <= 0:
            return
        if self.failed:
            raise RuntimeError("reset the offload cache after failed compaction")
        self.failed = True
        # Keep sink outside the lossy archive for sparse attention, and exclude it from selection.
        sink_count = min(chunks, max(cfg.sink_chunks - self.store.length, 0)) * cfg.chunk
        if sink_count:
            self.sink_key = torch.cat((self.sink_key, self._key[..., :sink_count, :]), dim=-2)
            self.sink_value = torch.cat((self.sink_value, self._value[..., :sink_count, :]), dim=-2)
        tokens = chunks * cfg.chunk
        for start in range(0, tokens, self.store.page_chunks * cfg.chunk):
            stop = min(start + self.store.page_chunks * cfg.chunk, tokens)
            key = self._key[..., start:stop, :].unflatten(-2, (-1, cfg.chunk))
            value = self._value[..., start:stop, :].unflatten(-2, (-1, cfg.chunk))
            self._append_summaries(key)
            self.store.append(key, value)
        self.tail_length -= tokens
        for name in ("_key", "_value"):
            old = getattr(self, name)
            tail = old[..., tokens:tokens + self.tail_length, :]
            if shrink:
                cap = self.tail_length + 2 * cfg.chunk
                buf = old.new_empty(*old.shape[:-2], cap, old.shape[-1])
                buf[..., :self.tail_length, :].copy_(tail)
                setattr(self, name, buf)
            else:
                old[..., :self.tail_length, :].copy_(tail.clone())
        self._publish()
        self.failed = False

    def _scores(self, query, parts, scale):
        groups = self._key.shape[1]
        q = query.unflatten(1, (groups, -1))
        if self.cfg.score == "quest":
            if self.cfg.summary_bits:
                return quest_scores_packed(q, *parts, self.cfg.summary_bits).sum(2)
            return quest_scores(q, *parts).sum(2)
        if self.cfg.summary_bits:
            scores = rep_dots_packed(q, *parts, self.cfg.summary_bits) * scale
            return (scores.logsumexp(-1) * self.temperature).logsumexp(2)
        q = q.to(parts[0].dtype)
        if self.cfg.score == "mean":
            return torch.einsum("bgrtd,bgnd->bgrtn", q, parts[0]).float().sum(2)
        scores = torch.einsum("bgrtd,bgnmd->bgrtnm", q, parts[0]).float() * scale
        return (scores.logsumexp(-1) * self.temperature).logsumexp(2)

    def _hierarchical(self, query, limits, scale):
        """Choose coarse groups and re-score their CPU-resident fine summaries."""
        group = self.summary_group
        parts = self.coarse.views()
        if self.coarse_tail is not None:
            low, high = self.coarse_tail
            tail = low.amin(2, keepdim=True), high.amax(2, keepdim=True)
            parts = tuple(torch.cat((a, b), 2) for a, b in zip(parts, tail)) if parts else tail
        score = self._scores(query, parts, scale)
        coarse_ids = torch.arange(score.shape[-1], device=query.device)
        valid = ((coarse_ids + 1) * group > self.cfg.sink_chunks) & (coarse_ids * group < limits[..., None])
        count = min(score.shape[-1], max(self.cfg.summary_top_groups, math.ceil(self.cfg.sel_k / group) + 2))
        coarse_ids = score.masked_fill(~valid, -torch.inf).topk(count).indices
        ids = (coarse_ids[..., None] * group + torch.arange(group, device=query.device)).flatten(-2)
        valid = (ids >= self.cfg.sink_chunks) & (ids < limits[..., None]) & (ids < self.store.length)
        cpu_ids = ids.clamp_max(self.store.length - 1).cpu()
        b = torch.arange(query.shape[0])[:, None, None, None]
        g = torch.arange(self._key.shape[1])[None, :, None, None]
        lo, hi = (part[b, g, cpu_ids].to(query.device, non_blocking=True) for part in self.summaries.views())
        q = query.unflatten(1, (self._key.shape[1], -1)).to(lo.dtype)
        score = (torch.einsum("bgrtd,bgtnd->bgrtn", q.clamp_min(0), hi)
                 + torch.einsum("bgrtd,bgtnd->bgrtn", q.clamp_max(0), lo)).float().sum(2)
        return score.masked_fill(~valid, -torch.inf), ids

    def select(self, query, limits, scale, tail_parts=()):
        """Select chunks with shared choices per KV group and per query block."""
        score, ids = self._candidates(query, limits, scale, tail_parts)
        if score is None:
            return None, None
        values, order = score.topk(min(self.cfg.sel_k, score.shape[-1]))
        return ids.gather(-1, order), values.isfinite()

    def votes(self, query, scale, top=8):
        """Chunk votes [store.length] for `query` [b, heads, t, d]: every KV group's `top` summary-scored archived
        chunks for every query token, normalized so that the layer casts one vote in total."""
        n = self.store.length
        limits = torch.full((1,), n, device=query.device)
        score, ids = self._candidates(query, limits, scale)
        score = score[..., :n] if self.coarse is None else score
        m = min(top, score.shape[-1])
        best = score.topk(m).indices
        picked = ids.gather(-1, best) if self.coarse is not None else best
        ok = score.gather(-1, best).isfinite()
        v = torch.bincount(picked[ok].flatten(), minlength=n)[:n].float()
        return v / v.sum().clamp_min(1)

    def _candidates(self, query, limits, scale, tail_parts=()):
        """Scores [b, g, queries, chunks] of every candidate chunk, -inf outside [sink, limit), and their ids."""
        cfg = self.cfg
        device = query.device
        scores, pending = [], []
        if self.store.length:
            if self.coarse is not None:
                score, ids = self._hierarchical(query, limits, scale)
            else:
                score = self._scores(query, self.summaries.views(), scale)
                ids = torch.arange(self.store.length, device=device).expand_as(score)
            scores.append(score)
            pending.append(ids)
        if tail_parts:
            score = self._scores(query, tail_parts, scale)
            scores.append(score)
            pending.append(self.store.length + torch.arange(score.shape[-1], device=device).expand_as(score))
        if not scores:
            return None, None
        score = torch.cat(scores, dim=-1) if len(scores) > 1 else scores[0]
        ids = torch.cat(pending, dim=-1) if len(pending) > 1 else pending[0]
        return score.masked_fill((ids < cfg.sink_chunks) | (ids >= limits[..., None]), -torch.inf), ids

    def read_archived(self, ids):
        b, g, count = ids.shape
        if self.slots is not None and ids.shape[2] <= self.slots.keys.shape[1] and self.coarse is None and not self.cfg.mapped_decode:
            k, v = self.slots.read(self.store, ids.reshape(b * g, count))
            return k.reshape(b, g, -1, k.shape[-1]), v.reshape(b, g, -1, v.shape[-1])
        rows = torch.arange(b * g).repeat_interleave(count)
        k, v = self.store.read(rows, ids.reshape(-1).cpu())
        return k.reshape(b, g, -1, k.shape[-1]), v.reshape(b, g, -1, v.shape[-1])

    def _mapped_dense(self, q, k, v, scale, bucket=1024):
        """Decode over the whole archive with the mapped streaming kernel. The chunk list is padded to a multiple of
        `bucket` (masked in the kernel), so the kernels compile once per `bucket` chunks, not once per chunk."""
        from engram.mapped_decode import attend

        b, g = k.shape[:2]
        sink, n = self.cfg.sink_chunks, self.store.length
        count = max(0, n - sink)
        if not count:
            return self._dense(q, k, v, scale, None)
        width = -(-count // bucket) * bucket
        ids = torch.arange(sink, sink + width, device=q.device).clamp_max(n - 1)
        return attend(q, k, v, self.sink_key, self.sink_value, self.store, None, ids.expand(b, g, -1), scale,
                      valid=count)

    def _exact_sink(self, offset, keys, values):
        """The sink also stays in full precision outside the archive: use it in place of its lossy copy."""
        n = self.sink_key.shape[-2] - offset
        if not self.store.bits or n <= 0:
            return keys, values
        n = min(n, keys.shape[-2])
        keys, values = keys.clone(), values.clone()
        keys[..., :n, :] = self.sink_key[..., offset:offset + n, :].to(keys.dtype)
        values[..., :n, :] = self.sink_value[..., offset:offset + n, :].to(values.dtype)
        return keys, values

    def _dense(self, q, k, v, scale, mask):
        b, h, t, d = q.shape
        g = k.shape[1]
        prefix = self.prefix_length
        flash_type = _flash_available(q, k, v)
        if not prefix and t == k.shape[-2] and mask is None and (flash_type or b * h * t * t <= 4_194_304):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=h != g)
        # Keep CPU/FP32 score tiles bounded. Flash stores per-query normalizers instead of scores.
        part_tokens = max(self.store.page_chunks * self.cfg.chunk, k.shape[-2])
        step = t if flash_type and mask is None else max(
            1, min(t, 4_194_304 // (b * h * part_tokens))
        )
        if mask is not None and mask.shape[-2] == 1:
            mask = mask.expand(*mask.shape[:-2], t, mask.shape[-1])
        first_query = k.shape[-2] - t
        result = torch.empty_like(q)
        for start in range(0, t, step):
            stop = min(start + step, t)
            z = first_query + stop
            qq = q[..., start:stop, :]
            merged = None
            for offset, keys, values in self.store.blocks():
                end = offset + keys.shape[1]
                local_mask = None if mask is None else mask[..., start:stop, offset:end]
                keys, values = self._exact_sink(offset, keys.reshape(b, g, -1, d), values.reshape(b, g, -1, d))
                merged = _merge(merged, _part(qq, keys, values, scale, mask=local_mask))
            if mask is None:
                merged = _merge(merged, _part(qq, k[..., :z, :], v[..., :z, :], scale, causal=True))
            else:
                merged = _merge(merged, _part(qq, k, v, scale, mask=mask[..., start:stop, prefix:]))
            result[..., start:stop, :] = merged[0]
        return result

    def _decode(self, q, k, v, scale):
        cfg = self.cfg
        n = self.store.length
        count = min(cfg.sel_k, n - cfg.sink_chunks)
        if n <= cfg.sink_chunks or count == n - cfg.sink_chunks:
            if not (cfg.kv_int8 or cfg.kv_bits):
                return self._dense(q, k, v, scale, None)
        if count > 0:
            limits = torch.full((1,), n, device=q.device)              # torch.tensor(..., device) would sync the stream
            # Flat selection has no padding since all rows have the same prefix length.
            ids, valid = self.select(q, limits, scale)
            if self.coarse is None:
                ids = ids[:, :, 0, :count]
                valid = None
            else:
                ids, valid = ids[:, :, 0], valid[:, :, 0]
                ids = ids.masked_fill(~valid, 0)
        else:
            ids = valid = None
        if cfg.mapped_decode and ids is not None:
            from engram.mapped_decode import attend
            return attend(q, k, v, self.sink_key, self.sink_value, self.store, self.slots, ids, scale)
        if ids is not None and valid is None:
            # One softmax over sink + selected + tail: three partitions and two merges cost ~5x the kernel launches.
            ks, vs = self.read_archived(ids)
            kk = torch.cat([self.sink_key.to(k.dtype), ks.to(k.dtype), k], -2)
            vv = torch.cat([self.sink_value.to(v.dtype), vs.to(v.dtype), v], -2)
            return _part(q, kk, vv, scale)[0]
        merged = _merge(_part(q, self.sink_key, self.sink_value, scale), _part(q, k, v, scale))
        if ids is not None:
            ks, vs = self.read_archived(ids)
            mask = None if valid is None else valid.repeat_interleave(cfg.chunk, -1).repeat_interleave(
                q.shape[1] // k.shape[1], dim=1
            )[:, :, None]
            merged = _merge(merged, _part(q, ks, vs, scale, mask=mask))
        return merged[0]

    def _batched_prefill(self, q, k, v, scale):
        """Block-sparse prefill with every query block batched: sink + selected + window chunks, then the diagonal.

        Archived pages stream to the GPU once per call and the chunks each block needs are gathered there, so the
        cost is one transfer of the prefix plus two flash calls instead of a CPU gather and several calls per block.
        Returns None when the shapes do not fit (short history, hierarchy, unaligned chunks); the caller falls back.
        """
        cfg = self.cfg
        b, g, length, d = k.shape
        h, t = q.shape[1], q.shape[-2]
        block, c = cfg.prefill_block, cfg.chunk
        start = length - t
        first = self.store.length + start // c                  # global chunk index of the first query
        w = cfg.window_chunks - 1
        if (self.coarse is not None or block % c or start % c or not _flash_available(q, k, v)
                or first - w < cfg.sink_chunks + cfg.sel_k):
            return None
        nb = -(-t // block)
        pad = nb * block - t
        heads = torch.arange(0, nb * block, block, device=q.device)
        blocks = first + heads // c                             # global chunk of each block start
        n_full = length // c * c
        tail_parts = self._summarize(k[..., :n_full, :].unflatten(-2, (-1, c))) if n_full else ()
        # Score candidates with several queries of each block, its last included: the last prompt token predicts the
        # first answer token, so a block choice made only from its first query can miss what the end of the prompt
        # asks for. Every candidate lies before the block, so later queries choosing for earlier ones reads no future.
        picks = torch.linspace(0, block - 1, cfg.prefill_queries, device=q.device).round().long()
        where = (heads[:, None] + picks).clamp(max=t - 1)                         # [nb, R]
        score, cand = self._candidates(q[..., where.flatten(), :], (blocks - w).repeat_interleave(len(picks)),
                                       scale, tail_parts)
        score = score.log_softmax(-1).unflatten(2, (nb, len(picks))).amax(3)     # each query's share, best per block
        ids = cand[:, :, :1].expand(-1, -1, nb, -1).gather(-1, score.topk(cfg.sel_k).indices)   # [b, g, nb, sel_k]
        rows = b * g
        sink = torch.arange(cfg.sink_chunks, device=q.device).expand(rows, nb, -1)
        window = (blocks[:, None] - w + torch.arange(w, device=q.device)).expand(rows, nb, -1)
        need = torch.cat([sink, ids.reshape(rows, nb, -1), window], -1)            # [rows, nb, K]
        count = need.shape[-1]
        gk = k.new_empty(rows, nb, count, c, d)
        gv = torch.empty_like(gk)

        def take(c0, keys, values):
            hit = (need >= c0) & (need < c0 + keys.shape[1])
            r, i, j = hit.nonzero(as_tuple=True)
            if r.numel():
                col = need[r, i, j] - c0
                gk[r, i, j], gv[r, i, j] = keys[r, col], values[r, col]

        lo = int(need.min())
        for offset, keys, values in self.store.blocks(lo):
            take(offset // c, keys.view(rows, -1, c, d), values.view(rows, -1, c, d))
        if n_full:
            take(self.store.length, k[..., :n_full, :].reshape(rows, -1, c, d), v[..., :n_full, :].reshape(rows, -1, c, d))
        # Batch the query blocks: [b * nb, heads, block, d].
        qb = F.pad(q, (0, 0, 0, pad)).view(b, h, nb, block, d).transpose(1, 2).reshape(b * nb, h, block, d)
        kb, vb = (x.view(b, g, nb, count * c, d).transpose(1, 2).reshape(b * nb, g, count * c, d) for x in (gk, gv))
        del gk, gv
        merged = _part(qb, kb, vb, scale)
        del kb, vb
        kd, vd = (F.pad(x[..., start:, :], (0, 0, 0, pad)).view(b, g, nb, block, d).transpose(1, 2)
                  .reshape(b * nb, g, block, d) for x in (k, v))
        merged = _merge(merged, _part(qb, kd, vd, scale, causal=True))
        out = merged[0].view(b, nb, h, block, d).transpose(1, 2).reshape(b, h, nb * block, d)
        return out[..., :t, :].to(q.dtype)

    def _sparse_prefill(self, q, k, v, scale):
        """One retrieval decision for each query block, followed by causal attention on gathered KV."""
        cfg = self.cfg
        b, g, length, d = k.shape
        t = q.shape[-2]
        start = length - t
        block = cfg.prefill_block
        fast = self._batched_prefill(q, k, v, scale)
        if fast is not None:
            return fast
        # The local band for the whole block starts at the first query's local window.
        begins = list(range(start, length, block))
        loc = [max(0, (a // cfg.chunk - cfg.window_chunks + 1) * cfg.chunk) for a in begins]
        n_full = length // cfg.chunk * cfg.chunk
        tail_parts = self._summarize(k[..., :n_full, :].unflatten(-2, (-1, cfg.chunk))) if n_full else ()
        outputs = torch.empty_like(q)
        rows = torch.arange(b * g)
        # Limit proposal scratch space to a small group of blocks regardless of context length.
        for i in range(0, len(begins), 16):
            starts, local = begins[i:i + 16], loc[i:i + 16]
            limits = torch.tensor([self.store.length + x // cfg.chunk for x in local], device=q.device)
            # The first query can select for later queries without leaking future information.
            representatives = q[..., starts[0] - start:starts[-1] - start + 1:block, :]
            ids, valid = self.select(representatives, limits, scale, tail_parts)
            if self.coarse is not None and ids is not None:
                ids = ids.masked_fill(~valid, 0)
            cpu_ids = ids.cpu() if ids is not None else None
            for j, (a, left) in enumerate(zip(starts, local)):
                z = min(a + block, length)
                qq = q[..., a - start:z - start, :]
                sink_end = max(0, cfg.sink_chunks * cfg.chunk - self.prefix_length)
                # Exclude the sink from the local range if it overlaps, and never include future keys.
                sink_before = min(left, sink_end)
                merged = _merge(_part(qq, self.sink_key, self.sink_value, scale),
                                _part(qq, k[..., :sink_before, :], v[..., :sink_before, :], scale))
                merged = _merge(merged, _part(qq, k[..., left:a, :], v[..., left:a, :], scale))
                merged = _merge(merged, _part(qq, k[..., a:z, :], v[..., a:z, :], scale, causal=True))
                count = min(cfg.sel_k, max(0, self.store.length + left // cfg.chunk - cfg.sink_chunks))
                if count and cpu_ids is not None:
                    chosen = cpu_ids[:, :, j, :count].reshape(b * g, count)
                    keep = valid[:, :, j, :count]
                    flat = chosen.flatten()
                    archive = (flat < self.store.length).nonzero(as_tuple=True)[0]
                    shape = (b * g * count, cfg.chunk, d)
                    if archive.numel() == flat.numel():
                        sk, sv = self.store.read(rows[archive // count], flat[archive])
                    else:
                        sk, sv = k.new_zeros(shape), v.new_zeros(shape)
                        if archive.numel():
                            keys, values = self.store.read(rows[archive // count], flat[archive])
                            sk[archive.to(q.device)], sv[archive.to(q.device)] = keys, values
                        resident = (flat >= self.store.length).nonzero(as_tuple=True)[0]
                        r = rows[resident // count].to(q.device)
                        col = (flat[resident] - self.store.length).clamp(0, n_full // cfg.chunk - 1).to(q.device)
                        dst = resident.to(q.device)
                        sk[dst] = k[..., :n_full, :].unflatten(-2, (-1, cfg.chunk)).reshape(b * g, -1, cfg.chunk, d)[r, col]
                        sv[dst] = v[..., :n_full, :].unflatten(-2, (-1, cfg.chunk)).reshape(b * g, -1, cfg.chunk, d)[r, col]
                    mask = None if self.coarse is None else keep.repeat_interleave(
                        cfg.chunk, -1
                    ).repeat_interleave(q.shape[1] // g, dim=1)[:, :, None]
                    merged = _merge(merged, _part(qq, sk.reshape(b, g, -1, d), sv.reshape(b, g, -1, d), scale, mask=mask))
                outputs[..., a - start:z - start, :] = merged[0]
        return outputs


class OffloadCache(Cache):
    """Hugging Face cache for independent sessions with fixed batch membership."""
    def __init__(self, model, **kwargs):
        cfg = _options(**kwargs)
        config = _register(model)
        super().__init__(layers=_layers(cfg, config))


try:                                                              # Transformers with indexed attention (Qwen4)
    from transformers.cache_utils import DynamicCompressedLayer as _Compressed
except ImportError:
    _Compressed = DynamicLayer


class IndexedOffloadLayer(OffloadLayer, _Compressed):
    """Offload for attention whose model picks keys itself (Qwen4 QSA): the native indexer keeps its compressed keys
    on the GPU (DynamicCompressedLayer streams), and attention reads exactly the tokens it selects, from GPU slots
    or from the RAM pages."""

    def _append_summaries(self, key):
        return                                                    # the native indexer replaces chunk summaries

    def snapshot(self):
        state = super().snapshot()
        if state is not None:
            copy = lambda d: {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in d.items()}
            state["indexer"] = (copy(getattr(self, "compressed_states", {})), copy(getattr(self, "compression_tails", {})))
        return state

    def restore(self, state):
        super().restore(state)
        if state is not None and hasattr(self, "compressed_states"):
            states, tails = state["indexer"]
            self.compressed_states = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in states.items()}
            self.compression_tails = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in tails.items()}

    def _init_buffers(self, key, value):
        if self.cfg.packed_slots:
            raise ValueError("packed_slots is not supported for indexed attention layers")
        super()._init_buffers(key, value)
        if self.slots is None and self.cfg.gpu_slots and not self.cfg.mapped_decode:     # mapped: stream instead
            self.slots = SlotCache(key, self.cfg.gpu_slots, self.cfg.chunk, "cpu")

    def _table(self, positions, decode):
        """Archived keys and values that cover `positions`, and where each archived position lands in them."""
        b, g = self._key.shape[:2]
        c, d = self.cfg.chunk, self._key.shape[-1]
        if decode or self.store.mapped:
            chunks = torch.unique(positions // c)
            rows = b * g
            if self.store.mapped:                                 # prefill too: only the chunks the indexer picked
                k, v = self._mapped_read(chunks, rows, use_slots=decode)
            elif self.slots is not None and chunks.numel() <= self.slots.keys.shape[1]:
                k, v = self.slots.read(self.store, chunks.expand(rows, -1))
            else:
                ids = chunks.cpu()
                k, v = self.store.read(torch.arange(rows).repeat_interleave(ids.numel()), ids.repeat(rows))
            lut = torch.full((self.store.length,), -1, dtype=torch.long, device=positions.device)
            lut[chunks] = torch.arange(chunks.numel(), device=positions.device)
            k, v = k.reshape(b, g, -1, d), v.reshape(b, g, -1, d)
            if int(chunks[0]) == 0:                               # chunks are sorted: the sink chunk leads the table
                k, v = self._exact_sink(0, k, v)
            return k, v, lambda p: lut[p // c] * c + p % c
        blocks = [self._exact_sink(o, keys.reshape(b, g, -1, d), values.reshape(b, g, -1, d))
                  for o, keys, values in self.store.blocks()]
        k = torch.cat([keys for keys, _ in blocks], -2)
        v = torch.cat([values for _, values in blocks], -2)
        return k, v, lambda p: p

    def _mapped_read(self, chunks, rows, use_slots=True):
        """Gather chunks from mapped RAM pages with one kernel that unpacks on the GPU. The count is padded to a power
        of two (repeating the first chunk) so the kernel compiles for a few shapes only."""
        import math
        import triton
        from engram.mapped_decode import _fill_misses, _fill_misses_q4

        n = chunks.numel()
        count = max(64, triton.next_power_of_2(n))
        padded = torch.cat((chunks, chunks[:1].expand(count - n))).expand(rows, -1).contiguous()
        if use_slots and self.slots is not None and count <= self.slots.keys.shape[1]:
            dst, miss = self.slots.plan(padded, self.store.length)
            keys, values = self.slots.keys, self.slots.values
        else:                                                     # stream every chunk into scratch buffers
            dst = torch.arange(count, device=chunks.device).expand(rows, -1).contiguous()
            miss = torch.ones_like(dst, dtype=torch.bool)
            keys = self._key.new_empty(rows, count, self.cfg.chunk, self.store.dim)
            values = torch.empty_like(keys)
        store, width = self.store, self.store.chunk * self.store.dim
        if store.bits in (2, 4):
            _fill_misses_q4[(count, rows)](store.device_addresses, padded, dst, miss, keys, values, count,
                                           keys.shape[1], store.page_chunks, store.chunk, store.dim,
                                           store.value_group, triton.next_power_of_2(width), store.bits,
                                           store.value_bits)
        else:
            _fill_misses[(count, rows)](store.device_addresses, padded, dst, miss, keys, values, count,
                                        keys.shape[1], store.page_chunks, width, triton.next_power_of_2(width), 2)
        store.record_mapped_read()
        row = torch.arange(rows, device=chunks.device)[:, None]
        return keys[row, dst[:, :n]], values[row, dst[:, :n]]

    def _indexed(self, q, k, v, scale, indices, block=512):
        """Softmax over exactly the selected tokens of each query. `indices` holds absolute positions, -1 unused."""
        b, h, t, d = q.shape
        g = k.shape[1]
        prefix = self.prefix_length
        idx = indices.long().reshape(b, t, -1)
        valid = idx >= 0
        pos = idx.clamp_min(0)
        archived = valid & (pos < prefix)
        if archived.any():
            ak, av, place = self._table(pos[archived], decode=t == 1 and not self.prefilling)
            table_k, table_v = torch.cat((ak.to(k.dtype), k), -2), torch.cat((av.to(v.dtype), v), -2)
            local = torch.where(archived, place(torch.where(archived, pos, 0)), pos - prefix + ak.shape[-2])
        else:
            table_k, table_v, local = k, v, pos - prefix
        local = local.masked_fill(~valid, 0)
        qg = q.view(b, g, h // g, t, d)
        out = q.new_empty(b, g, h // g, t, d)
        batch = torch.arange(b, device=q.device)[:, None, None]
        for start in range(0, t, block):
            stop = min(start + block, t)
            sel = local[:, start:stop]
            kb = table_k.transpose(1, 2)[batch, sel].permute(0, 3, 1, 2, 4)            # [b, g, queries, K, d]
            vb = table_v.transpose(1, 2)[batch, sel].permute(0, 3, 1, 2, 4)
            scores = torch.einsum("bgrtd,bgtkd->bgrtk", qg[..., start:stop, :], kb).float() * scale
            scores = scores.masked_fill(~valid[:, None, None, start:stop], -torch.inf)
            weights = scores.softmax(-1).nan_to_num(0).to(vb.dtype)
            out[..., start:stop, :] = torch.einsum("bgrtk,bgtkd->bgrtd", weights, vb)
        return out.reshape(b, h, t, d)


def _layers(cfg, config):
    """Paged offload for full-attention layers; hybrid models keep the stock state for their linear-attention layers."""
    from transformers.cache_utils import LinearAttentionLayer

    import dataclasses
    import inspect

    def linear():
        states = getattr(config, "number_of_conv_states", 1)
        if "number_of_states" in inspect.signature(LinearAttentionLayer).parameters:
            return LinearAttentionLayer(number_of_states=states)
        if states != 1:
            raise ValueError("Installed transformers only supports one convolution state")
        return LinearAttentionLayer()

    kinds = getattr(config, "layer_types", None) or ["full_attention"] * config.num_hidden_layers
    full = [i for i, kind in enumerate(kinds) if kind == "full_attention"]          # indexed layers select natively
    if cfg.dense_tail_layers > len(full):
        raise ValueError("dense_tail_layers exceeds the number of full-attention layers")
    # Reading everything in a few late layers is cheap next to their share of quality, and those layers need no
    # summaries or slots.
    tail = set(full[len(full) - cfg.dense_tail_layers:]) if cfg.dense_tail_layers else set()
    dense = dataclasses.replace(cfg, mode="full", gpu_slots=0, prefill_block=0)
    return [IndexedOffloadLayer(cfg, i) if kind == "indexed_attention" else
            OffloadLayer(dense if i in tail else cfg, i) if kind == "full_attention" else
            linear()
            for i, kind in enumerate(kinds)]


def _register(model):
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    if any(kind not in ("full_attention", "linear_attention", "indexed_attention")
           for kind in (getattr(cfg, "layer_types", None) or ())):
        raise ValueError("paged offload supports full or indexed attention layers, optionally mixed with linear attention")
    _skip_topk_masks(model)
    _block_indexers(model)
    AttentionInterface.register(NAME, offload_attention)
    AttentionMaskInterface.register(NAME, _offload_mask)
    model.set_attn_implementation(NAME)
    return cfg


def _skip_topk_masks(model):
    """Models with a native token indexer (Qwen4 QSA) turn its selection into a dense [queries, keys] mask before
    attention. Offload attends from the indices themselves, so skip the mask: at 1M keys it would not fit."""
    import sys

    for module in model.modules():
        source = sys.modules.get(type(module).__module__)
        build = getattr(source, "build_attention_mask_from_topk", None)
        if build is None or getattr(build, "_engram", False):
            continue

        def skip(config, *args, _build=build, **kwargs):
            return None if config._attn_implementation == NAME else _build(config, *args, **kwargs)

        skip._engram = True
        source.build_attention_mask_from_topk = skip


def _block_indexers(model, score_bytes=2 << 30):
    """Qwen4's indexer scores every query against every compressed key in fp32 ([queries, heads, groups]): a 8k-token
    prefill step at 1M context would need 34 GB. Run it over query blocks instead, each block seeing the cache as a
    smaller prefill step would; the selection is identical and the prefill step can stay large."""
    for module in model.modules():
        if not type(module).__name__.endswith("QSAIndexer") or getattr(module.forward, "_engram", False):
            continue
        native = module.forward

        def forward(hidden_states, position_embeddings, attention_mask, cache=None, _native=native, _m=module,
                    **kwargs):
            t = hidden_states.shape[1]
            groups = max(1, attention_mask.shape[-1] // _m.compress_ratio)
            per_query = _m.index_n_heads * groups * 4 * 3                  # scores, relu and the head sum, fp32
            block = max(_m.compress_ratio, score_bytes // per_query // _m.compress_ratio * _m.compress_ratio)
            if t <= block or attention_mask.dim() != 2:
                return _native(hidden_states, position_embeddings, attention_mask, cache, **kwargs)
            cos, sin = position_embeddings
            end = attention_mask.shape[-1] - t
            out = []
            for s0 in range(0, t, block):
                s1 = min(s0 + block, t)
                out.append(_native(hidden_states[:, s0:s1], (cos[:, s0:s1], sin[:, s0:s1]),
                                   attention_mask[:, :end + s1], cache, **kwargs))
            return torch.cat(out, -2)

        forward._engram = True
        module.forward = forward


def _offload_mask(*args, **kwargs):
    # HF supplies positions and optional overlays here. Leave the normal causal case implicit.
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    if not args and kwargs.get("attention_mask") is None and kwargs.get("allow_is_causal_skip", True):
        return None
    return ALL_MASK_ATTENTION_FUNCTIONS["sdpa"](*args, **kwargs)


def offload_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    ref = getattr(key, "_engram_layer", None)
    layer = ref() if ref is not None else None
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    t = query.shape[-2]
    if layer is not None and layer.probe is not None and layer.store is not None and layer.store.length \
            and layer.cfg.mode != "full" and not isinstance(layer, IndexedOffloadLayer):
        layer.probe.append(layer.votes(query, scale))
    if layer is None:
        if attention_mask is None and 1 < t < key.shape[-2]:
            k = torch.arange(key.shape[-2], device=query.device)
            attention_mask = k <= k[-t:, None]
        result = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, scale=scale, dropout_p=dropout,
            is_causal=attention_mask is None and t > 1, enable_gqa=query.shape[1] != key.shape[1]
        )
    elif dropout:
        raise ValueError("paged offload is an inference cache")
    elif isinstance(layer, IndexedOffloadLayer):
        if kwargs.get("indices") is None:          # never fall back to chunk selection with empty summaries
            raise RuntimeError("indexed attention layer called without the model's token indices")
        result = layer._indexed(query, key, value, scale, kwargs["indices"])
    elif (layer.cfg.mode == "full" and layer.cfg.mapped_decode and attention_mask is None and t == 1
          and not layer.prefilling and layer.store is not None):
        result = layer._mapped_dense(query, key, value, scale)
    elif attention_mask is not None or layer.cfg.mode == "full":
        result = layer._dense(query, key, value, scale, attention_mask)
    elif t == 1 and not (layer.prefilling or kwargs.get("engram_prefill", False)):
        result = layer._decode(query, key, value, scale)
    elif layer.cfg.prefill_block:
        result = layer._sparse_prefill(query, key, value, scale)
    else:
        result = layer._dense(query, key, value, scale, None)
    return result.to(query.dtype).transpose(1, 2).contiguous(), None


def cache_argument(model, cache):
    """Use the Transformers 5 cache argument while accepting the 4.x forward API."""
    name = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    return {name: cache}


@torch.no_grad()
def offload(model, cache, chunk=32, window_chunks=32, sink_chunks=1, sel_k=256, score="quest", pool=None,
            mode="sparse", gpu_slots=0, sum_dtype=torch.float32, capacity=None, **kwargs):
    """Move an existing DynamicCache to paged offload in place and return it."""
    cfg = _options(chunk=chunk, window_chunks=window_chunks, sink_chunks=sink_chunks, sel_k=sel_k, score=score,
                   pool=pool, mode=mode, gpu_slots=gpu_slots, sum_dtype=sum_dtype, capacity=capacity, **kwargs)
    if any(type(layer) is not DynamicLayer for layer in cache.layers):
        raise ValueError("offload expects a DynamicCache with ordinary attention layers")
    config = _register(model)
    if not cache.layers:
        cache.layers[:] = [OffloadLayer(cfg, i) for i in range(config.num_hidden_layers)]
    for i, old in enumerate(cache.layers):
        if isinstance(old, OffloadLayer):
            continue
        layer = OffloadLayer(cfg, i)
        if isinstance(getattr(old, "keys", None), torch.Tensor) and old.keys.numel():
            # Compact old K/V directly to avoid a second full-size device cache.
            layer._init_buffers(old.keys, old.values)
            tokens = max(0, math.ceil(old.keys.shape[-2] / cfg.chunk) - cfg.window_chunks) * cfg.chunk
            for start in range(0, tokens, layer.store.page_chunks * cfg.chunk):
                stop = min(start + layer.store.page_chunks * cfg.chunk, tokens)
                k, v = (x[..., start:stop, :].unflatten(-2, (-1, cfg.chunk)) for x in (old.keys, old.values))
                layer._append_summaries(k)
                layer.store.append(k, v)
            sink = min(tokens, cfg.sink_chunks * cfg.chunk)
            layer.sink_key, layer.sink_value = (x[..., :sink, :].clone() for x in (old.keys, old.values))
            layer.update(old.keys[..., tokens:, :], old.values[..., tokens:, :])
        cache.layers[i] = layer
    return cache


@torch.no_grad()
def compact(model, cache, shrink=False):
    """Archive completed chunks outside the resident window."""
    for layer in cache.layers:
        if isinstance(layer, OffloadLayer):
            layer.compact(shrink)


@torch.no_grad()
def prefill(model, ids, cache, step=32768, **kwargs):
    """Prefill in bounded steps. By default, attention is exact and streamed."""
    if step < 1 or ids.ndim != 2 or not ids.shape[1]:
        raise ValueError("prefill requires nonempty [batch, tokens] ids and a positive step")
    if not any(isinstance(x, OffloadLayer) for x in cache.layers):
        kwargs.setdefault("capacity", ids.shape[1])
        offload(model, cache, **kwargs)
    elif kwargs:
        raise ValueError("configure the existing offload cache when creating it")
    cache_kw = cache_argument(model, cache)
    # A layer flag rather than a forward kwarg: hybrid models pass kwargs on to their convolution kernels.
    layers = [layer for layer in cache.layers if isinstance(layer, OffloadLayer)]
    for layer in layers:
        layer.prefilling = True
    try:
        for start in range(0, ids.shape[1], step):
            end = start + step
            out = model(ids[:, start:end], **cache_kw, use_cache=True, logits_to_keep=1)
            compact(model, cache, shrink=end >= ids.shape[1])
    finally:
        for layer in layers:
            layer.prefilling = False
    return out.logits[:, -1]


@torch.inference_mode()
def attention_votes(model, cache, ids, top=8):
    """Where the model looks for question `ids` (a token list continuing the cached history): per archived chunk
    of `cache.layers[...].cfg.chunk` tokens, the summed votes of every sparse offload layer's top chunks for every
    question token (see `OffloadLayer.votes`). The cache is returned to its state before the call. Only layers in
    sparse mode have chunk summaries; indexed layers (Qwen4) are skipped."""
    layers = [layer for layer in cache.layers if isinstance(layer, OffloadLayer)
              and not isinstance(layer, IndexedOffloadLayer)]
    state = snapshot(cache)
    for layer in layers:
        layer.probe = []
    try:
        model(torch.tensor([list(ids)], device=model.device), **cache_argument(model, cache), use_cache=True,
              logits_to_keep=1)
        votes = [v for layer in layers for v in layer.probe]
    finally:
        for layer in layers:
            layer.probe = None
        restore(cache, state)
    if not votes:
        return None
    n = min(len(v) for v in votes)
    return torch.stack([v[:n] for v in votes]).sum(0).cpu().numpy()


def slot_miss_rate(cache):
    slots = [layer.slots for layer in cache.layers if isinstance(layer, OffloadLayer) and layer.slots is not None]
    total = sum(slot.total for slot in slots)
    return sum(int(slot.miss) for slot in slots) / total if total else None


def _copy_state(v):
    if isinstance(v, torch.Tensor):
        return v.clone()
    if isinstance(v, dict):
        return {k: _copy_state(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_copy_state(x) for x in v]
    return v


def _put_state(live, v):
    """Write a saved linear-attention state back, in place where shapes match (tensors stay at their static
    addresses for CUDA graphs); the attributes differ between transformers versions, so all are handled alike."""
    if isinstance(v, torch.Tensor):
        if isinstance(live, torch.Tensor) and live.shape == v.shape and live.dtype == v.dtype:
            return live.copy_(v)
        return v.clone()
    if isinstance(v, dict):
        live = live if isinstance(live, dict) else {}
        for k in list(live):
            if k not in v:
                del live[k]
        for k, x in v.items():
            live[k] = _put_state(live.get(k), x)
        return live
    if isinstance(v, list):
        return [_put_state(live[i] if isinstance(live, list) and i < len(live) else None, x) for i, x in enumerate(v)]
    return v


def _to(v, device):
    if isinstance(v, torch.Tensor):
        return v.to(device)
    if isinstance(v, dict):
        return {k: _to(x, device) for k, x in v.items()}
    if isinstance(v, list):
        return [_to(x, device) for x in v]
    return v


def cache_state(cache):
    """Everything a prefilled cache holds, as CPU tensors and plain values, for `torch.save` (see `load_cache`).
    RAM pages are referenced, not copied; offload layers with coarse summaries are not supported."""
    out = []
    for layer in cache.layers:
        if isinstance(layer, OffloadLayer):
            if layer.store is None:
                out.append(None)
                continue
            if layer.coarse is not None:
                raise ValueError("saving needs flat summaries (no summary_group)")
            if layer.store.mapped:
                torch.cuda.synchronize(layer.device)
            st, n = layer.store, layer.tail_length
            state = dict(kind="offload", shape=(*layer._key.shape[:2], layer._key.shape[-1]), dtype=layer.dtype,
                         chunks=st.length, pages=list(st.pages), summaries=[x.cpu() for x in layer.summaries.views()],
                         tail_key=layer._key[..., :n, :].cpu(), tail_value=layer._value[..., :n, :].cpu(),
                         sink=(layer.sink_key.cpu(), layer.sink_value.cpu()))
            if isinstance(layer, IndexedOffloadLayer):
                state["indexer"] = (_to(dict(getattr(layer, "compressed_states", {})), "cpu"),
                                    _to(dict(getattr(layer, "compression_tails", {})), "cpu"))
            out.append(state)
        else:                                                   # linear-attention and plain layers: every attribute
            out.append(dict(kind="other", attrs={k: _to(_copy_state(v), "cpu") for k, v in vars(layer).items()}))
    return out


@torch.no_grad()                    # normal tensors: usable both in and out of inference mode afterwards
def load_cache(cache, states, device):
    """Fill a new, empty `OffloadCache` (built with the same options for the same model) from `cache_state`."""
    if len(states) != len(cache.layers):
        raise ValueError("the saved cache is for a model with a different number of layers")
    for layer, state in zip(cache.layers, states):
        if state is None:
            continue
        if state["kind"] == "other":
            for k, v in state["attrs"].items():
                setattr(layer, k, _put_state(getattr(layer, k, None), _to(v, device)))
            continue
        if not isinstance(layer, OffloadLayer):
            raise ValueError("the saved cache was made with other offload options")
        b, g, d = state["shape"]
        empty = torch.empty(b, g, 0, d, dtype=state["dtype"], device=device)
        layer._init_buffers(empty, empty)
        st = layer.store
        for saved in state["pages"]:
            st._new_page()
            for dst, src in zip(st.pages[-1], saved):
                dst.copy_(src)
        st.length = state["chunks"]
        if state["summaries"] and state["summaries"][0].shape[2]:
            layer.summaries.append(*(x.to(device) for x in state["summaries"]))
        layer._key, layer._value = state["tail_key"].to(device), state["tail_value"].to(device)
        layer.tail_length = layer._key.shape[-2]
        layer.sink_key, layer.sink_value = (x.to(device) for x in state["sink"])
        if "indexer" in state:
            layer.compressed_states, layer.compression_tails = (_to(x, device) for x in state["indexer"])
        layer._publish()
    return cache


def snapshot(cache):
    """Capture a cache (OffloadCache or DynamicCache, hybrids included) after prefilling a document, so that several
    questions can each start from it: `state = snapshot(cache)`, ask, `restore(cache, state)`, ask the next one."""
    from transformers.cache_utils import LinearAttentionLayer

    states = []
    for layer in cache.layers:
        if isinstance(layer, OffloadLayer):
            states.append(layer.snapshot())
        elif isinstance(layer, LinearAttentionLayer):
            states.append({k: _copy_state(v) for k, v in vars(layer).items()})
        elif getattr(layer, "keys", None) is not None and getattr(layer, "is_initialized", False):
            states.append(dict(length=layer.keys.shape[-2]))
        else:
            states.append(None)
    return states


def restore(cache, states):
    from transformers.cache_utils import LinearAttentionLayer

    for layer, state in zip(cache.layers, states):
        if isinstance(layer, OffloadLayer):
            layer.restore(state)
        elif isinstance(layer, LinearAttentionLayer):
            for k, v in state.items():
                setattr(layer, k, _put_state(getattr(layer, k, None), v))
        elif state is not None:
            drop = layer.keys.shape[-2] - state["length"]                # newer HF crops by a negative count
            if drop:
                layer.keys, layer.values = layer.keys[..., :state["length"], :], layer.values[..., :state["length"], :]

