"""Single-sequence Qwen3 inference with a frozen prompt on CPU/disk (transformers 4.57)."""
import os
import tempfile
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from engram.kv_chunks import quest_scores


def _write_heads(path, tensor):
    with open(path, "xb") as f:
        for head in tensor[0]:
            head.detach().cpu().contiguous().view(torch.uint8).numpy().tofile(f)


def _chunk_index(key, chunk):
    # A real key supplies a lower bound even for a single exceptional token.
    # Min/max coordinates supply an upper bound for every token in the chunk.
    summaries = []
    for batch in key[0].split(256 * chunk, dim=1):
        k = batch.float()
        pad = (-k.shape[1]) % chunk
        if pad:
            k = torch.cat((k, k[:, -1:].expand(-1, pad, -1)), 1)
        k = k.unflatten(1, (-1, chunk))
        idx = k.square().sum(-1).argmax(-1, keepdim=True)
        representative = k.gather(2, idx[..., None].expand(-1, -1, -1, k.shape[-1])).squeeze(2)
        summaries.append(torch.stack((k.amin(2), k.amax(2), representative)).cpu())
    return torch.cat(summaries, 2)


def _runs(selected, chunk, length):
    # Reading up to two intervening chunks saves a seek and another small matmul.
    # Including their weights can only decrease omitted mass.
    chunks = selected.nonzero().flatten().numpy()
    adjacent = np.split(chunks, np.where(np.diff(chunks) > 3)[0] + 1)
    return [(int(r[0]) * chunk, min(length, (int(r[-1]) + 1) * chunk))
            for r in adjacent if len(r)]


class DiskPrefix:
    """Frozen prefix in native dtype, with disk-backed V and optionally disk-backed K."""
    def __init__(self, key, value, path, chunk, disk_keys=False, index=False):
        if key.shape != value.shape or key.shape[0] != 1 or chunk < 1:
            raise ValueError("expected matching B=1 KV tensors and a positive chunk size")
        if index and not disk_keys:
            raise ValueError("chunk index requires disk-backed keys")
        self.shape = key.shape[1:]
        self.dtype = key.dtype
        self.width = key.shape[-1] * key.element_size()
        self.chunk = chunk
        self.path = path
        self.bytes_read = 0
        self.key_bytes_read = 0
        self._screen_cooldown = 0
        self.key_path = str(path) + ".keys"
        if disk_keys:
            _write_heads(self.key_path, key)
            self.keys = None
        else:
            self.keys = key[0].detach().to("cpu").contiguous()
        self.index = _chunk_index(key, chunk) if index else None
        _write_heads(path, value)

    def _blocks(self, f, group, start, stop):
        _, length, dim = self.shape
        f.seek((group * length + start) * self.width)
        block_tokens = max(1, (8 << 20) // self.width)
        for i in range(start, stop, block_tokens):
            j = min(i + block_tokens, stop)
            buf = torch.empty((j - i, dim), dtype=self.dtype)
            raw = memoryview(buf.view(torch.uint8).numpy()).cast("B")
            if f.readinto(raw) != raw.nbytes:
                raise IOError("truncated prefix file")
            yield i, j, buf

    def _prefix_logits(self, q):
        q = q.float()
        if self.keys is not None and self.keys.dtype == torch.float32:
            return torch.bmm(q, self.keys.transpose(1, 2))
        groups, length, _ = self.shape
        logits = torch.empty(groups, q.shape[1], length, dtype=torch.float32)
        if self.keys is not None:
            block_tokens = max(1, (8 << 20) // self.width)
            for i in range(0, length, block_tokens):
                slab = self.keys[:, i:i + block_tokens].float()
                logits[:, :, i:i + block_tokens] = q @ slab.transpose(1, 2)
            return logits
        with open(self.key_path, "rb", buffering=0) as f:
            for group in range(groups):
                for i, j, block in self._blocks(f, group, 0, length):
                    logits[group, :, i:j] = q[group] @ block.float().T
                    self.key_bytes_read += (j - i) * self.width
        return logits

    def _screen(self, q, suffix_logits, scale, epsilon):
        lo, hi, rep = self.index
        q = q.float()
        upper = quest_scores(q[None, :, :, None], lo[None], hi[None])[0, :, :, 0] * scale
        witnesses = (q @ rep.transpose(1, 2)) * scale
        lower_z = torch.cat((witnesses, suffix_logits), -1).double().logsumexp(-1, keepdim=True)
        # Using chunk even for a partial chunk rounds its upper bound upwards.
        relative = (upper.double() - lower_z).exp() * self.chunk
        ordered, indices = relative.sort(dim=-1)
        keep = torch.zeros_like(relative, dtype=torch.bool)
        keep.scatter_(-1, indices, ordered.cumsum(-1) > epsilon)
        return keep.any(1)

    def _screened_attention(self, q, sk, sv, scale, selected):
        # Merge the selected file extents and suffix by online softmax.
        groups, length, _ = self.shape
        q = q.float()
        logits = (q @ sk.float().transpose(1, 2)) * scale
        peak = logits.amax(-1, keepdim=True)
        weights = (logits - peak).exp()
        z = weights.sum(-1, keepdim=True)
        total = weights @ sv.float()
        with open(self.key_path, "rb", buffering=0) as kf, open(self.path, "rb", buffering=0) as vf:
            for group in range(groups):
                for start, stop in _runs(selected[group], self.chunk, length):
                    keys = self._blocks(kf, group, start, stop)
                    vals = self._blocks(vf, group, start, stop)
                    for (i, j, k), (_, _, v) in zip(keys, vals):
                        logits = (q[group] @ k.float().T) * scale
                        new_peak = torch.maximum(peak[group], logits.amax(-1, keepdim=True))
                        factor = (peak[group] - new_peak).exp()
                        weights = (logits - new_peak).exp()
                        total[group] = total[group] * factor + weights @ v.float()
                        z[group] = z[group] * factor + weights.sum(-1, keepdim=True)
                        peak[group] = new_peak
                        self.key_bytes_read += (j - i) * self.width
                        self.bytes_read += (j - i) * self.width
        return total / z

    def attend(self, query, key, value, scale, epsilon):
        """Suffix K/V includes current token. Select prompt chunks independently per query head."""
        groups, length, dim = self.shape
        heads = query.shape[1]
        q = query[0, :, 0].reshape(groups, -1, dim)
        if self.index is not None and epsilon:
            if self._screen_cooldown:
                self._screen_cooldown -= 1
            else:
                qc = q.cpu()
                sk = key[0].cpu()
                suffix_logits = (qc.float() @ sk.float().transpose(1, 2)) * scale
                selected = self._screen(qc, suffix_logits, scale, epsilon)
                if selected.sum() < 0.5 * selected.numel():
                    result = self._screened_attention(qc, sk, value[0].cpu(), scale, selected)
                    return result.reshape(1, 1, heads, dim).to(query)
                # A failed screen already paid for three matmuls and a sort.
                # Recheck periodically as the query distribution can change.
                self._screen_cooldown = 7
        prefix_logits = self._prefix_logits(q.cpu())
        suffix_logits = torch.bmm(q.float(), key[0].float().transpose(1, 2)).cpu()
        prob = (torch.cat((prefix_logits, suffix_logits), -1) * scale).softmax(-1)
        prefix, suffix = prob.split([length, key.shape[2]], -1)
        selected = None
        if epsilon:
            mass = F.pad(prefix, (0, (-length) % self.chunk)).unflatten(-1, (-1, self.chunk)).sum(-1)
            ordered, indices = mass.sort(dim=-1)
            keep = torch.zeros_like(mass, dtype=torch.bool)
            keep.scatter_(-1, indices, ordered.double().cumsum(-1) > epsilon)
            # All heads sharing a KV head reuse its disk reads.
            selected = keep.any(dim=1)
        result = torch.bmm(suffix.to(value.device), value[0].float()).cpu()
        with open(self.path, "rb", buffering=0) as f:
            for group in range(groups):
                # Near-dense selection costs more in seeks and indexing than it saves.
                if selected is None or selected[group].sum() >= 0.9 * selected.shape[1]:
                    runs = [(0, length)]
                    retained = None
                else:
                    runs = _runs(selected[group], self.chunk, length)
                    retained = suffix[group].sum(-1)
                for start, stop in runs:
                    for i, j, block in self._blocks(f, group, start, stop):
                        weights = prefix[group, :, i:j]
                        result[group] += weights @ block.float()
                        self.bytes_read += (j - i) * self.width
                        if retained is not None:
                            retained += weights.sum(-1)
                if retained is not None:
                    result[group] /= retained[:, None]
        return result.reshape(1, 1, heads, dim).to(query)


def _attention(module, query, key, value, attention_mask, scaling=None, disk_session=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if disk_session is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    layers, directory, chunk, epsilon, disk_keys, prefill = disk_session
    layer = module.layer_idx
    if prefill:
        layers[layer] = DiskPrefix(key, value, os.path.join(directory, str(layer)), chunk, disk_keys, index=disk_keys and epsilon > 0)
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    return layers[layer].attend(query, key, value, scaling, epsilon), None


@contextmanager
def disk_decode(model, directory, chunk=32, epsilon=0.01, disk_keys=False, stats=None):
    """Yield step(ids) returning last-token logits. First call is an unpadded prompt,
    subsequent calls each append one token. An optional dict receives byte counts at exit.
    Use a dedicated eval-mode Qwen3 instance.
    """
    from transformers import AttentionInterface, DynamicCache
    from transformers.masking_utils import AttentionMaskInterface, ALL_MASK_ATTENTION_FUNCTIONS
    if model.config.model_type != "qwen3" or set(model.config.layer_types) != {"full_attention"} or model.training:
        raise ValueError("requires eval-mode Qwen3 with full-attention layers")
    if not 0 <= epsilon < 1 or chunk <= 0:
        raise ValueError("expected 0 <= epsilon < 1 and positive chunk")
    name = "engram_disk_prefix"
    AttentionInterface.register(name, _attention)
    AttentionMaskInterface.register(name, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    original = model.config._attn_implementation
    layers = {}
    cache = DynamicCache(config=model.config)
    length = 0
    failed = False
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        @torch.inference_mode()
        def step(ids):
            nonlocal length, failed
            if failed:
                raise RuntimeError("start a new session after a failed forward")
            if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1] or (length and ids.shape[1] != 1):
                raise ValueError("expected one unpadded prompt, followed by individual tokens")
            prefill = length == 0
            pos = torch.arange(length, length + ids.shape[1], device=ids.device)
            failed = True
            out = model(ids, position_ids=pos[None], use_cache=not prefill,
                        past_key_values=None if prefill else cache, logits_to_keep=1,
                        disk_session=(layers, tmp, chunk, epsilon, disk_keys, prefill))
            length += ids.shape[1]
            failed = False
            return out.logits[:, -1]
        try:
            model.set_attn_implementation(name)
            yield step
        finally:
            if stats is not None:
                def size(t):
                    return 0 if t is None else t.numel() * t.element_size()
                stats.update(key_file_reads=sum(s.key_bytes_read for s in layers.values()),
                             value_file_reads=sum(s.bytes_read for s in layers.values()),
                             cpu_prefix_bytes=sum(size(s.keys) + size(s.index) for s in layers.values()),
                             prefix_file_bytes=sum(s.shape[0] * s.shape[1] * s.width * (2 if s.keys is None else 1)
                                                   for s in layers.values()))
            failed = True
            cache = None
            layers.clear()
            model.set_attn_implementation(original)
