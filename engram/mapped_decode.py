"""Optional CUDA decode from mapped pinned RAM, with Triton slot fill and attention."""

import ctypes
from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _host_pointer_function():
    driver = ctypes.CDLL("libcuda.so.1")
    fn = driver.cuMemHostGetDevicePointer_v2
    fn.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)
    fn.restype = ctypes.c_int
    return fn


def mapped_address(tensor, device):
    ptr = ctypes.c_uint64()
    with torch.cuda.device(device):
        status = _host_pointer_function()(ctypes.byref(ptr), tensor.data_ptr(), 0)
    if status:
        raise RuntimeError(f"CUDA cannot map the pinned KV page (driver error {status})")
    return ptr.value


@triton.jit
def _fill_misses(
    PAGES, CHUNKS, SLOTS, MISSES, KEYS, VALUES,
    COUNT: tl.constexpr, CAP: tl.constexpr, PAGE: tl.constexpr,
    WIDTH: tl.constexpr, TILE: tl.constexpr, NT: tl.constexpr,
):
    request, row = tl.program_id(0), tl.program_id(1)
    offset = row * COUNT + request
    miss = tl.load(MISSES + offset)
    if miss:
        chunk = tl.load(CHUNKS + offset)
        slot = tl.load(SLOTS + offset)
        ptr = PAGES + (chunk // PAGE) * NT
        host_k = tl.load(ptr).to(tl.pointer_type(KEYS.dtype.element_ty))
        host_v = tl.load(ptr + 1).to(tl.pointer_type(VALUES.dtype.element_ty))
        cols = tl.arange(0, TILE)
        src = (row.to(tl.int64) * PAGE + chunk % PAGE) * WIDTH + cols
        dst = (row * CAP + slot) * WIDTH + cols
        tl.store(KEYS + dst, tl.load(host_k + src, cols < WIDTH, 0), cols < WIDTH)
        tl.store(VALUES + dst, tl.load(host_v + src, cols < WIDTH, 0), cols < WIDTH)


@triton.jit
def _fill_misses_q4(
    PAGES, CHUNKS, SLOTS, MISSES, KEYS, VALUES,
    COUNT: tl.constexpr, CAP: tl.constexpr, PAGE: tl.constexpr,
    C: tl.constexpr, D: tl.constexpr, G: tl.constexpr, TILE: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr,
):
    """Copy missed low-bit chunks (KB-bit keys, VB-bit values; 2 or 4) from mapped RAM into bf16 slots, unpacking
    on the GPU.

    Page tensors: key codes [rows, PAGE, C*D*KB/8], value codes [rows, PAGE, C*D*VB/8] uint8, then key/value scales and key/value minima
    (fp16): keys per channel [rows, PAGE, D], values per group of G channels [rows, PAGE, C*D/G]."""
    request, row = tl.program_id(0), tl.program_id(1)
    offset = row * COUNT + request
    miss = tl.load(MISSES + offset)
    if miss:
        chunk = tl.load(CHUNKS + offset)
        slot = tl.load(SLOTS + offset)
        ptr = PAGES + (chunk // PAGE) * 6
        local = row.to(tl.int64) * PAGE + chunk % PAGE
        e = tl.arange(0, TILE)
        ok = e < C * D
        c, d = e // D, e % D                                                   # output layout [C, D]
        dst = (row * CAP + slot) * (C * D) + e
        # keys were packed as [D, C] with one scale/minimum per channel
        codes = tl.load(ptr).to(tl.pointer_type(tl.uint8))
        scales = tl.load(ptr + 2).to(tl.pointer_type(tl.float16))
        minima = tl.load(ptr + 4).to(tl.pointer_type(tl.float16))
        logical = d * C + c
        byte = tl.load(codes + local * (C * D * KB // 8) + logical // (8 // KB), ok, 0).to(tl.int32)
        code = (byte >> ((logical % (8 // KB)) * KB)) & ((1 << KB) - 1)
        sc = tl.load(scales + local * D + d, ok, 0).to(tl.float32)
        mn = tl.load(minima + local * D + d, ok, 0).to(tl.float32)
        tl.store(KEYS + dst, (code.to(tl.float32) * sc + mn).to(KEYS.dtype.element_ty), ok)
        # values as [C, D] with one scale/minimum per group of G channels
        codes = tl.load(ptr + 1).to(tl.pointer_type(tl.uint8))
        scales = tl.load(ptr + 3).to(tl.pointer_type(tl.float16))
        minima = tl.load(ptr + 5).to(tl.pointer_type(tl.float16))
        byte = tl.load(codes + local * (C * D * VB // 8) + e // (8 // VB), ok, 0).to(tl.int32)
        code = (byte >> ((e % (8 // VB)) * VB)) & ((1 << VB) - 1)
        sc = tl.load(scales + local * (C * D // G) + e // G, ok, 0).to(tl.float32)
        mn = tl.load(minima + local * (C * D // G) + e // G, ok, 0).to(tl.float32)
        tl.store(VALUES + dst, (code.to(tl.float32) * sc + mn).to(VALUES.dtype.element_ty), ok)


@triton.jit
def _copy_part(SRC_TABLE, DST_TABLE, PART: tl.constexpr, src, dst, N: tl.constexpr, TILE: tl.constexpr,
               BYTES: tl.constexpr):
    if BYTES:
        a = tl.load(SRC_TABLE + PART).to(tl.pointer_type(tl.uint8))
        b = tl.load(DST_TABLE + PART).to(tl.pointer_type(tl.uint8))
    else:
        a = tl.load(SRC_TABLE + PART).to(tl.pointer_type(tl.float16))
        b = tl.load(DST_TABLE + PART).to(tl.pointer_type(tl.float16))
    e = tl.arange(0, TILE)
    for start in tl.static_range(0, N, TILE):
        idx = start + e
        ok = idx < N
        tl.store(b + dst * N + idx, tl.load(a + src * N + idx, ok, 0), ok)


@triton.jit
def _copy_packed(
    PAGES, CHUNKS, SLOTS, MISSES, CACHE,
    COUNT: tl.constexpr, CAP: tl.constexpr, PAGE: tl.constexpr,
    N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr, N3: tl.constexpr, TILE: tl.constexpr,
):
    """Copy the packed bytes of missed chunks from mapped RAM pages into a packed GPU slot cache. Both sides hold six
    tensors [rows, chunks, n]: key codes, value codes (uint8), key/value scales, key/value minima (fp16)."""
    request, row = tl.program_id(0), tl.program_id(1)
    offset = row * COUNT + request
    if tl.load(MISSES + offset):
        chunk = tl.load(CHUNKS + offset)
        slot = tl.load(SLOTS + offset)
        page = PAGES + (chunk // PAGE) * 6
        src = row.to(tl.int64) * PAGE + chunk % PAGE
        dst = row.to(tl.int64) * CAP + slot
        _copy_part(page, CACHE, 0, src, dst, N0, TILE, True)
        _copy_part(page, CACHE, 1, src, dst, N1, TILE, True)
        _copy_part(page, CACHE, 2, src, dst, N2, TILE, False)
        _copy_part(page, CACHE, 3, src, dst, N3, TILE, False)
        _copy_part(page, CACHE, 4, src, dst, N2, TILE, False)
        _copy_part(page, CACHE, 5, src, dst, N3, TILE, False)


# Tail length, tile count and the tail buffer strides change from token to token. As constexpr they made Triton
# compile a new kernel for every decode step (300 ms/token at 1M), so they are plain runtime arguments.
_RUNTIME = ["Q_B", "Q_H", "K_B", "K_G", "K_T", "V_B", "V_G", "V_T", "TAIL", "NP", "MN", "VALID"]


@triton.jit(do_not_specialize=_RUNTIME)
def _decode_tiles(
    Q, K, V, SINK_K, SINK_V, SLOT_K, SLOT_V, SLOTS, PARTS, LSE,
    Q_B, Q_H, K_B, K_G, K_T, V_B, V_G, V_T,
    H: tl.constexpr, G: tl.constexpr, DIM: tl.constexpr, DD: tl.constexpr, BT: tl.constexpr,
    CHUNK: tl.constexpr, COUNT: tl.constexpr, CAP: tl.constexpr, SINK: tl.constexpr, TAIL,
    SN: tl.constexpr, MN, NP, SCALE: tl.constexpr, VALID,
):
    tile, query_row = tl.program_id(0), tl.program_id(1)
    batch, head = query_row // H, query_row % H
    group = head // (H // G)
    row = batch * G + group
    d = tl.arange(0, DD)
    t = tl.arange(0, BT)
    q = tl.load(Q + batch * Q_B + head * Q_H + d, d < DIM, 0).to(tl.float32)
    if tile < SN:
        pos = tile * BT + t
        good = pos < SINK
        offset = (row * SINK + pos[:, None]) * DIM + d[None, :]
        k = tl.load(SINK_K + offset, good[:, None] & (d[None, :] < DIM), 0)
        v = tl.load(SINK_V + offset, good[:, None] & (d[None, :] < DIM), 0)
    elif tile < SN + MN:
        pos = (tile - SN) * BT + t
        good = pos < VALID * CHUNK                                            # COUNT may be padded
        slot = tl.load(SLOTS + row * COUNT + pos // CHUNK, good, 0)
        offset = ((row * CAP + slot) * CHUNK + pos % CHUNK)[:, None] * DIM + d[None, :]
        k = tl.load(SLOT_K + offset, good[:, None] & (d[None, :] < DIM), 0)
        v = tl.load(SLOT_V + offset, good[:, None] & (d[None, :] < DIM), 0)
    else:
        pos = (tile - SN - MN) * BT + t
        good = pos < TAIL
        k = tl.load(K + batch * K_B + group * K_G + pos[:, None] * K_T + d[None, :],
                    good[:, None] & (d[None, :] < DIM), 0)
        v = tl.load(V + batch * V_B + group * V_G + pos[:, None] * V_T + d[None, :],
                    good[:, None] & (d[None, :] < DIM), 0)
    logit = tl.sum(k.to(tl.float32) * q[None, :], 1) * SCALE
    logit = tl.where(good, logit, -float("inf"))
    peak = tl.max(logit, 0)
    weights = tl.exp(logit - peak)
    normalizer = tl.sum(weights, 0)
    mean = tl.sum(weights[:, None] * v.to(tl.float32), 0) / normalizer
    part = query_row * NP + tile
    tl.store(PARTS + part * DIM + d, mean, d < DIM)
    tl.store(LSE + part, peak + tl.log(normalizer))


@triton.jit(do_not_specialize=["NP"])
def _decode_merge(PARTS, LSE, OUTPUT, NP, DIM: tl.constexpr, PN: tl.constexpr, DF: tl.constexpr):
    feature, row = tl.program_id(0), tl.program_id(1)
    tile = tl.arange(0, PN)
    d = feature * DF + tl.arange(0, DF)
    pos = row * NP + tile
    normalizer = tl.load(LSE + pos, tile < NP, -float("inf"))
    weights = tl.exp(normalizer - tl.max(normalizer, 0))
    mean = tl.load(PARTS + pos[:, None] * DIM + d[None, :], (tile[:, None] < NP) & (d[None, :] < DIM), 0)
    value = tl.sum(mean * weights[:, None], 0) / tl.sum(weights, 0)
    tl.store(OUTPUT + row * DIM + d, value, d < DIM)


def _slot_attention(q, key, value, sink_key, sink_value, slots, slot_keys, slot_values, scale, valid=None):
    b, h, _, d = q.shape
    g, tail = key.shape[1:3]
    cap, chunk = slot_keys.shape[1:3]
    count, sink = slots.shape[-1], sink_key.shape[-2]
    valid = count if valid is None else valid
    tile = 32
    sn, mn = triton.cdiv(sink, tile), triton.cdiv(valid * chunk, tile)
    np = sn + mn + triton.cdiv(tail, tile)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    parts = torch.empty((b * h, np, d), device=q.device, dtype=torch.float32)
    lse = torch.empty((b * h, np), device=q.device, dtype=torch.float32)
    _decode_tiles[(np, b * h)](
        q, key, value, sink_key, sink_value, slot_keys, slot_values, slots, parts, lse,
        q.stride(0), q.stride(1), *key.stride()[:3], *value.stride()[:3],
        h, g, d, triton.next_power_of_2(d), tile, chunk, count, cap, sink, tail, sn, mn, np, scale, valid,
    )
    _decode_merge[(triton.cdiv(d, 16), b * h)](parts, lse, out, np, d, triton.next_power_of_2(np), 16)
    return out


def attend(q, key, value, sink_key, sink_value, store, slots, selected, scale, valid=None):
    """Attention over the sink, the selected archived chunks and the resident tail. `valid` counts the real chunks
    when `selected` is padded to a fixed width (the padding is read but masked)."""
    rows = selected.shape[0] * selected.shape[1]
    chunks = selected.reshape(rows, -1).contiguous()
    from engram.kv_pages import PackedSlotCache
    if isinstance(slots, PackedSlotCache) and slots.capacity >= chunks.shape[-1]:
        return _attend_packed(q, key, value, sink_key, sink_value, store, slots, chunks, scale, valid)
    if slots is not None and not isinstance(slots, PackedSlotCache) and slots.keys.shape[1] >= chunks.shape[-1]:
        dst, miss = slots.plan(chunks, store.length)
        slot_keys, slot_values = slots.keys, slots.values
    else:
        # No slot cache: stream every selected chunk into a scratch buffer shared by all layers. Reads from mapped
        # RAM are cheap, so a large budget k then costs no per-layer GPU memory.
        count = chunks.shape[-1]
        dst = torch.arange(count, device=chunks.device).expand(rows, -1).contiguous()
        miss = torch.ones_like(dst, dtype=torch.bool)
        slot_keys = key.new_empty(rows, count, store.chunk, store.dim)
        slot_values = torch.empty_like(slot_keys)
    width = store.chunk * store.dim
    if store.bits in (2, 4):
        import math
        _fill_misses_q4[(chunks.shape[-1], rows)](
            store.device_addresses, chunks, dst, miss, slot_keys, slot_values,
            chunks.shape[-1], slot_keys.shape[1], store.page_chunks, store.chunk, store.dim,
            store.value_group, triton.next_power_of_2(width), store.bits, store.value_bits,
        )
    else:
        _fill_misses[(chunks.shape[-1], rows)](
            store.device_addresses, chunks, dst, miss, slot_keys, slot_values,
            chunks.shape[-1], slot_keys.shape[1], store.page_chunks, width, triton.next_power_of_2(width), 2,
        )
    store.record_mapped_read()
    return _slot_attention(q, key, value, sink_key, sink_value, dst, slot_keys, slot_values, scale, valid)


def _attend_packed(q, key, value, sink_key, sink_value, store, slots, chunks, scale, valid):
    """Packed GPU slot cache: unpack hits from the cache and misses from mapped RAM into one bf16 scratch, then copy
    the missed packed chunks into the cache for later steps."""
    rows, count = chunks.shape
    dst, miss = slots.plan(chunks, store.length)
    order = torch.arange(count, device=chunks.device).expand(rows, -1).contiguous()
    scratch_k = key.new_empty(rows, count, store.chunk, store.dim)
    scratch_v = torch.empty_like(scratch_k)
    tile = triton.next_power_of_2(store.chunk * store.dim)
    common = (count, count)
    _fill_misses_q4[(count, rows)](slots.table, dst, order, ~miss, scratch_k, scratch_v, *common, slots.capacity,
                                   store.chunk, store.dim, store.value_group, tile, store.bits, store.value_bits)
    _fill_misses_q4[(count, rows)](store.device_addresses, chunks, order, miss, scratch_k, scratch_v, *common,
                                   store.page_chunks, store.chunk, store.dim, store.value_group, tile, store.bits,
                                   store.value_bits)
    n0, n1, n2, n3 = slots.sizes
    _copy_packed[(count, rows)](store.device_addresses, chunks, dst, miss, slots.table, count, slots.capacity,
                                store.page_chunks, n0, n1, n2, n3, min(1024, triton.next_power_of_2(max(n0, n1))))
    store.record_mapped_read()
    return _slot_attention(q, key, value, sink_key, sink_value, order, scratch_k, scratch_v, scale, valid)

