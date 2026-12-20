"""Append-only KV pages shared by dense and sparse RAM offload."""

import tempfile
from pathlib import Path

import torch


def _group(d, size=32):
    import math
    return math.gcd(size, d)


def pack_chunks(x, bits, keys, group=32):
    """Low-bit codes for chunks x [N, C, D] with an asymmetric scale and minimum per group.

    Keys are grouped per channel across the chunk's C tokens (KIVI: key outliers sit in fixed channels);
    values per token across groups of up to 32 channels. Returns (codes uint8 [N, bytes], scale fp16 [N, groups], minimum)."""
    n, c, d = x.shape
    x = x.float()
    vg = _group(d, group)
    g = x.transpose(1, 2) if keys else x.reshape(n, c, d // vg, vg)             # [N, D, C] or [N, C, D/G, G]
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = (hi - lo) / (2 ** bits - 1)
    codes = ((g - lo) / scale.masked_fill(scale == 0, 1)).round().clamp(0, 2 ** bits - 1).to(torch.uint8)
    codes = codes.reshape(n, -1, 8 // bits)
    packed = codes[..., 0].clone()
    for i in range(1, 8 // bits):
        packed |= codes[..., i] << (i * bits)
    return packed, scale.reshape(n, -1).half(), lo.reshape(n, -1).half()


def unpack_chunks(packed, scale, lo, bits, keys, c, d, dtype, group=32):
    """Inverse of `pack_chunks`: [N, C, D] in `dtype`."""
    n = packed.shape[0]
    mask = 2 ** bits - 1
    codes = torch.stack([(packed >> (i * bits)) & mask for i in range(8 // bits)], -1).reshape(n, -1)
    if keys:
        x = codes.view(n, d, c).float() * scale.float()[..., None] + lo.float()[..., None]
        return x.transpose(1, 2).to(dtype)
    vg = _group(d, group)
    x = codes.view(n, c, d // vg, vg).float() * scale.float().view(n, c, -1, 1) + lo.float().view(n, c, -1, 1)
    return x.reshape(n, c, d).to(dtype)


def bytes_per_value(bits, chunk=32):
    """Stored bytes per K or V element, including scales (bits 0 means native 16-bit)."""
    if bits in (0, 16):
        return 2.0
    if bits == 8:
        return 1.0 + 4.0 / 128                                                   # int8 plus an fp32 scale per vector
    return bits / 8 + 4.0 / 32                                                  # codes plus fp16 scale and min per 32


def _register(tensor):
    """Pin host memory in place at its exact size. pin_memory=True rounds up to a power of two (150 GB RSS for 72 GB
    at 512k), and pageable pages cut copies to ~1.6 GB/s, which made archiving ~30% of a 128k prefill."""
    if not tensor.numel():
        return
    import weakref
    runtime = torch.cuda.cudart()
    if int(runtime.cudaHostRegister(tensor.data_ptr(), tensor.numel() * tensor.element_size(), 3)) == 0:   # portable | mapped
        weakref.finalize(tensor, runtime.cudaHostUnregister, tensor.data_ptr())


def _copy_rows(dst, src, non_blocking=False):
    """Copy [rows, n, ...] between devices. A slice of a page is strided across rows, and a strided host side makes
    PyTorch bounce through a pageable buffer; every row on its own is contiguous, so copy row by row instead."""
    if dst.is_contiguous() and src.is_contiguous():
        return dst.copy_(src, non_blocking=non_blocking)
    for d, s in zip(dst, src):
        d.copy_(s, non_blocking=non_blocking)
    return dst


def _to_device(src, device):
    if src.is_contiguous():
        return src.to(device, non_blocking=True)
    return _copy_rows(torch.empty(src.shape, dtype=src.dtype, device=device), src, non_blocking=True)


class KVPages:
    def __init__(self, keys, page_chunks, chunk, quantized=False, spill_directory=None, ram_pages=0, mapped=False,
                 value_bits=0, value_group=0):
        self.page_chunks = page_chunks
        self.rows = keys.shape[0] * keys.shape[1]
        self.chunk, self.dim = chunk, keys.shape[-1]
        self.dtype, self.device = keys.dtype, keys.device
        self.bits = 8 if quantized is True else int(quantized or 0)                # 0 native, 8 int8, 4 or 2 low-bit
        if self.bits not in (0, 2, 4, 8):
            raise ValueError("kv bits must be 0, 2, 4 or 8")
        # Values usually tolerate fewer bits than keys (whose outliers sit in fixed channels): e.g. K4/V2.
        self.value_bits = value_bits or self.bits
        if self.value_bits != self.bits and (self.bits not in (2, 4) or self.value_bits not in (2, 4)):
            raise ValueError("separate value bits need 2- or 4-bit pages")
        if mapped and self.bits not in (0, 2, 4):
            raise ValueError("mapped pages support native, 4-bit or 2-bit KV")
        # Channels per value scale/minimum. 0 picks 64 for 4-bit values (5% less RAM, same KL on Qwen3/3.5) and 32 for
        # 2-bit values, where 64 doubles the KL.
        self.value_group = _group(self.dim, value_group or (64 if self.value_bits == 4 else 32))
        if self.bits in (2, 4) and (self.value_group * self.value_bits % 8 or chunk * self.bits % 8):
            raise ValueError("low-bit pages need chunk and value groups whose codes fill whole bytes")
        self.quantized = self.bits == 8
        self.mapped = mapped
        self.addresses = []
        self.device_addresses = None
        self.events = {}
        self.pages = []
        self.length = 0
        self.ram_pages = ram_pages
        self.directory = None if spill_directory is None else tempfile.TemporaryDirectory(dir=spill_directory)

    def bits_of(self, i):
        """Bits of the keys (i = 0) or the values (i = 1)."""
        return self.value_bits if i else self.bits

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
            page = torch.empty(shape, dtype=dtype, device="cpu")
            if self.device.type == "cuda":
                _register(page)
            return page
        path = Path(self.directory.name) / f"{len(self.pages)}-{name}"
        return torch.from_file(str(path), shared=True, size=torch.Size(shape).numel(), dtype=dtype).view(shape)

    def _new_page(self):
        shape = (self.rows, self.page_chunks, self.chunk, self.dim)
        if self.bits in (2, 4):
            rows, p = shape[:2]
            page = [self._allocate(name, (rows, p, self.chunk * self.dim * bits // 8), torch.uint8)
                    for name, bits in (("key", self.bits), ("value", self.value_bits))]
            groups = {"key": self.dim, "value": self.chunk * self.dim // self.value_group}
            for part in ("scale", "min"):
                page.extend(self._allocate(f"{name}-{part}", (rows, p, groups[name]), torch.float16)
                            for name in ("key", "value"))
            self.pages.append(page)                                                   # [k, v, k_scale, v_scale, k_min, v_min]
            if self.mapped:
                from engram.mapped_decode import mapped_address
                self.addresses.append([mapped_address(tensor, self.device) for tensor in page])
                self.device_addresses = torch.tensor(self.addresses, dtype=torch.int64, device=self.device)
            return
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

    def truncate(self, length):
        """Drop chunks past `length` (for cache snapshots); later appends overwrite them."""
        if not 0 <= length <= self.length:
            raise ValueError("can only truncate to an earlier length")
        if self.mapped and self.pages:
            torch.cuda.synchronize(self.device)              # mapped reads of dropped pages may still be in flight
        keep = -(-length // self.page_chunks)
        self.pages = self.pages[:keep]
        if self.mapped:
            self.addresses = self.addresses[:keep]
            self.device_addresses = (torch.tensor(self.addresses, dtype=torch.int64, device=self.device)
                                     if self.addresses else None)
        self.length = length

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
                if self.bits in (2, 4):
                    codes, scale, lo = pack_chunks(data.reshape(-1, self.chunk, self.dim), self.bits_of(i), i == 0,
                                                    self.value_group)
                    page = self.pages[-1]
                    _copy_rows(page[i][:, target], codes.view(self.rows, count, -1))
                    _copy_rows(page[i + 2][:, target], scale.view(self.rows, count, -1))
                    _copy_rows(page[i + 4][:, target], lo.view(self.rows, count, -1))
                    continue
                if self.quantized:
                    data = data.float()
                    scale = data.abs().amax(-1, keepdim=True) / 127
                    codes = (data / scale.masked_fill(scale == 0, 1)).round().clamp(-127, 127).to(torch.int8)
                    _copy_rows(self.pages[-1][i][:, target], codes)
                    _copy_rows(self.pages[-1][i + 2][:, target], scale)
                else:
                    _copy_rows(self.pages[-1][i][:, target], data)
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
                if self.bits in (2, 4):
                    target[positions] = unpack_chunks(page[i][row, offset], page[i + 2][row, offset],
                                                      page[i + 4][row, offset], self.bits_of(i), i == 0,
                                                      self.chunk, self.dim, self.dtype, self.value_group)
                    continue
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
                if self.bits in (2, 4):
                    parts = [_to_device(page[j][:, start:stop], self.device) for j in (i, i + 2, i + 4)]
                    n = parts[0].shape[0] * parts[0].shape[1]
                    data = unpack_chunks(*(t.reshape(n, -1) for t in parts), self.bits_of(i), i == 0, self.chunk,
                                         self.dim, self.dtype, self.value_group).view(self.rows, -1, self.chunk, self.dim)
                    tensors.append(data.flatten(1, 2))
                    continue
                data = _to_device(page[i][:, start:stop], self.device)
                if self.quantized:
                    scale = _to_device(page[i + 2][:, start:stop], self.device)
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

    @property
    def capacity(self):
        return self._count
    @property
    def capacity(self):
        return self.keys.shape[1]

    def clear(self):
        """Forget every cached chunk (the slots' contents become unreachable)."""
        self.owner.fill_(-1)
        self.where.fill_(-1)
        self.age.zero_()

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


def page_bytes(store):
    """Bytes held by a store's pages (RAM or SSD), for bytes-per-token reports."""
    return sum(t.untyped_storage().nbytes() for page in store.pages for t in page)


class PackedSlotCache(SlotCache):
    """GPU slot cache that keeps chunks packed like the RAM pages (codes, scales, minima): ~3.4x smaller than bf16
    slots at 4 bits. Hits are unpacked from it on the GPU, misses from the mapped RAM pages; both then attend from
    a shared bf16 scratch. `table` holds the six tensor addresses as a one-page table for the unpacking kernel."""

    def __init__(self, store, count):
        if store.bits not in (2, 4) or not store.mapped:
            raise ValueError("packed slots need mapped 2- or 4-bit pages")
        rows, device = store.rows, store.device
        nk, nv = store.chunk * store.dim * store.bits // 8, store.chunk * store.dim * store.value_bits // 8
        groups = (store.dim, store.chunk * store.dim // store.value_group)
        self.parts = [torch.empty(rows, count, nk, dtype=torch.uint8, device=device),
                      torch.empty(rows, count, nv, dtype=torch.uint8, device=device)]
        for _ in ("scale", "min"):
            self.parts.extend(torch.empty(rows, count, n, dtype=torch.float16, device=device) for n in groups)
        self.table = torch.tensor([[t.data_ptr() for t in self.parts]], dtype=torch.int64, device=device)
        self.sizes = (nk, nv, *groups)
        self._count = count
        self.rows = torch.arange(rows, device=device)[:, None]
        self.owner = torch.full((rows, count), -1, dtype=torch.long, device=device)
        self.age = torch.zeros_like(self.owner)
        self.where = self.owner.new_full((rows, 1), -1)
        self.miss = self.owner.new_zeros(())
        self.total = 0
        self.step = 0

    @property
    def capacity(self):
        return self._count
