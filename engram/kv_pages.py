"""Append-only KV pages shared by dense and sparse RAM offload."""

import tempfile
from pathlib import Path

import torch


class KVPages:
    def __init__(self, keys, page_chunks, chunk, quantized=False, spill_directory=None, ram_pages=0, mapped=False):
        self.page_chunks = page_chunks
        self.rows = keys.shape[0] * keys.shape[1]
        self.chunk, self.dim = chunk, keys.shape[-1]
        self.dtype, self.device = keys.dtype, keys.device
        self.quantized = quantized
        self.mapped = mapped
        self.addresses = []
        self.device_addresses = None
        self.events = {}
        self.pages = []
        self.length = 0
        self.ram_pages = ram_pages
        self.directory = None if spill_directory is None else tempfile.TemporaryDirectory(dir=spill_directory)

    def record_mapped_read(self):
        stream = torch.cuda.current_stream(self.device)
        event = self.events.get(stream)
        if event is None:
            event = self.events[stream] = torch.cuda.Event()
        event.record(stream)

    def __del__(self):
        # The mapped pointers are invisible to PyTorch's host allocator.
        # Wait before returning the pinned pages to the allocator.
        for event in getattr(self, "events", {}).values():
            event.synchronize()

    def _allocate(self, name, shape, dtype):
        if self.directory is None or len(self.pages) < self.ram_pages:
            return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=self.mapped)
        path = Path(self.directory.name) / f"{len(self.pages)}-{name}"
        return torch.from_file(str(path), shared=True, size=torch.Size(shape).numel(), dtype=dtype).view(shape)

    def _new_page(self):
        shape = (self.rows, self.page_chunks, self.chunk, self.dim)
        dtype = torch.int8 if self.quantized else self.dtype
        page = [self._allocate(name, shape, dtype) for name in ("key", "value")]
        if self.quantized:
            page.extend(self._allocate(name, (*shape[:-1], 1), torch.float32)
                        for name in ("key-scale", "value-scale"))
        if self.mapped:
            from engram.mapped_decode import mapped_address
            self.addresses.append([mapped_address(tensor, self.device) for tensor in page])
            self.device_addresses = torch.tensor(self.addresses, dtype=torch.int64, device=self.device)
        self.pages.append(page)

    def append(self, key, value):
        """Append complete chunks, with the chunk axis at -3."""
        remaining = key.shape[-3]
        key = key.reshape(self.rows, remaining, self.chunk, self.dim)
        value = value.reshape_as(key)
        written = 0
        while written < remaining:
            offset = self.length % self.page_chunks
            if not offset:
                self._new_page()
            count = min(remaining - written, self.page_chunks - offset)
            target = slice(offset, offset + count)
            source = slice(written, written + count)
            for i, tensor in enumerate((key, value)):
                data = tensor[:, source]
                if self.quantized:
                    data = data.float()
                    scale = data.abs().amax(-1, keepdim=True) / 127
                    codes = (data / scale.masked_fill(scale == 0, 1)).round().clamp(-127, 127).to(torch.int8)
                    self.pages[-1][i][:, target].copy_(codes)
                    self.pages[-1][i + 2][:, target].copy_(scale)
                else:
                    self.pages[-1][i][:, target].copy_(data)
            written += count
            self.length += count

    def read(self, rows, chunks):
        """Gather arbitrary pairs using CPU indices, preserving order and duplicates."""
        shape = (rows.numel(), self.chunk, self.dim)
        keys, values = (torch.empty(shape, dtype=self.dtype, device="cpu", pin_memory=self.device.type == "cuda")
                        for _ in range(2))
        pages = chunks // self.page_chunks
        for ix in pages.unique().tolist():
            positions = (pages == ix).nonzero(as_tuple=True)[0]
            row, offset = rows[positions], chunks[positions] % self.page_chunks
            page = self.pages[ix]
            for i, target in enumerate((keys, values)):
                data = page[i][row, offset]
                if self.quantized:
                    data = (data.float() * page[i + 2][row, offset]).to(self.dtype)
                target[positions] = data
        return keys.to(self.device, non_blocking=True), values.to(self.device, non_blocking=True)

    def blocks(self, first=0):
        """Yield consecutive prefix blocks on the attention device."""
        for ix in range(first // self.page_chunks, len(self.pages)):
            page = self.pages[ix]
            base = ix * self.page_chunks
            start, stop = max(first - base, 0), min(self.page_chunks, self.length - base)
            tensors = []
            for i in range(2):
                data = page[i][:, start:stop].to(self.device, non_blocking=True)
                if self.quantized:
                    scale = page[i + 2][:, start:stop].to(self.device, non_blocking=True)
                    data = (data.float() * scale).to(self.dtype)
                tensors.append(data.flatten(1, 2))
            yield base * self.chunk + start * self.chunk, *tensors


class SlotCache:
    """Fixed-size per-KV-row LRU. The index tensors live on the planning device."""
    def __init__(self, keys, count, chunk, planning_device):
        rows = keys.shape[0] * keys.shape[1]
        self.keys = keys.new_empty(rows, count, chunk, keys.shape[-1])
        self.values = torch.empty_like(self.keys)
        self.rows = torch.arange(rows, device=planning_device)[:, None]
        self.owner = torch.full((rows, count), -1, dtype=torch.long, device=planning_device)
        self.age = torch.zeros_like(self.owner)
        self.where = self.owner.new_full((rows, 1), -1)
        self.miss = self.owner.new_zeros(())
        self.total = 0
        self.step = 0

    def plan(self, selected, length):
        """Return destination slots and a miss mask. A selected resident slot cannot be evicted."""
        if length >= self.where.shape[1]:
            where = self.where.new_full((self.where.shape[0], max(length + 1, 2 * self.where.shape[1])), -1)
            where[:, :self.where.shape[1]] = self.where
            self.where = where
        hit_slots = self.where.gather(1, selected + 1)
        miss = hit_slots < 0
        self.step += 1
        self.total += selected.numel()
        self.miss.add_(miss.sum())
        # Protect hits and use the least recently used slots for misses.
        # CUDA scatter_reduce has no Bool kernel: reduce in uint8, then compare.
        protected = torch.zeros_like(self.age, dtype=torch.uint8)
        protected.scatter_reduce_(1, hit_slots.clamp_min(0), (~miss).to(torch.uint8), reduce="amax")
        protected = protected.bool()
        victims = self.age.masked_fill(protected, torch.iinfo(self.age.dtype).max).topk(
            selected.shape[1], largest=False
        ).indices
        dst = torch.where(miss, victims.gather(1, (miss.cumsum(1) - 1).clamp_min(0)), hit_slots)
        evicted = self.owner.gather(1, dst)
        self.where.scatter_(1, torch.where(miss, evicted + 1, 0), -1)
        self.where.scatter_(1, selected + 1, dst)
        self.owner.scatter_(1, dst, selected)
        self.age.scatter_(1, dst, self.step)
        return dst, miss

    def read(self, store, selected):
        ids = selected.cpu()
        dst, miss = self.plan(ids, store.length)
        rows, cols = miss.nonzero(as_tuple=True)
        if rows.numel():
            k, v = store.read(rows, ids[rows, cols])
            row = rows.to(store.device)
            slot = dst[rows, cols].to(store.device)
            self.keys[row, slot], self.values[row, slot] = k, v
        rows = self.rows.to(store.device)
        dst = dst.to(store.device)
        return self.keys[rows, dst], self.values[rows, dst]
