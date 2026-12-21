import math

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from engram.hf_offload import OffloadCache, OffloadLayer, Options, cache_argument, compact, prefill
from engram.kv_pages import KVPages, SlotCache
from test_hf_offload import _model


def test_paged_cache_preserves_dense_logits_across_batches_and_sessions(tmp_path):
    model = _model()
    model.set_attn_implementation("sdpa")
    ids = torch.randint(0, 128, (2, 99))
    other = torch.randint(0, 128, (1, 72))
    cfg = dict(mode="full", chunk=4, window_chunks=2, capacity=8, page_chunks=3,
               spill_directory=str(tmp_path), ram_pages=1)

    with torch.inference_mode():
        reference = model(ids, use_cache=False).logits
        second = model(other, use_cache=False).logits
        cache = OffloadCache(model, **cfg)
        independent = OffloadCache(model, **cfg)
        last = prefill(model, ids[:, :88], cache, step=29)
        torch.testing.assert_close(last, reference[:, 87], atol=1e-6, rtol=1e-5)
        last = prefill(model, other[:, :-1], independent, step=17)
        torch.testing.assert_close(last, second[:, -2], atol=1e-6, rtol=1e-5)

        for i in range(88, ids.shape[1]):
            out = model(ids[:, i:i + 1], **cache_argument(model, cache)).logits
            torch.testing.assert_close(out[:, 0], reference[:, i], atol=1e-6, rtol=1e-5)
        out = model(other[:, -1:], **cache_argument(model, independent)).logits
        torch.testing.assert_close(out[:, 0], second[:, -1], atol=1e-6, rtol=1e-5)
        assert cache.get_seq_length() == 99 and independent.get_seq_length() == 72
        assert all(len(layer.store.pages) > 1 for layer in cache.layers)
        assert list(tmp_path.glob("*/*"))
        cache.reset()
        assert cache.get_seq_length() == 0
        assert independent.get_seq_length() == 72


def test_padding_mask_preserved_with_archived_tokens():
    model = _model()
    model.set_attn_implementation("sdpa")
    ids = torch.randint(0, 128, (2, 23))
    mask = torch.ones_like(ids)
    mask[0, :5] = 0
    with torch.inference_mode():
        ref = model(ids, attention_mask=mask).logits
        cache = OffloadCache(model, chunk=4, window_chunks=2, mode="full")
        model(ids[:, :16], attention_mask=mask[:, :16], **cache_argument(model, cache))
        compact(model, cache)
        got = model(ids[:, 16:], attention_mask=mask, **cache_argument(model, cache)).logits
    torch.testing.assert_close(got, ref[:, 16:], atol=1e-6, rtol=1e-5)


def _sparse_reference(q, key, value, first, cfg, scale):
    """Independent FP64 dense softmax on the explicit causal block mask."""
    b, h, t, d = q.shape
    g = key.shape[1]
    mask = torch.zeros(b, h, t, key.shape[2], dtype=torch.bool)
    chunk = cfg.chunk
    for start in range(0, t, cfg.prefill_block):
        end = min(start + cfg.prefill_block, t)
        pos = first + start
        cutoff = max(0, pos // chunk - cfg.window_chunks + 1)
        for batch in range(b):
            for group in range(g):
                heads = slice(group * (h // g), (group + 1) * (h // g))
                rep = q[batch, heads, start].clone()
                bounds = []
                for c in range(cfg.sink_chunks, cutoff):
                    keys = key[batch, group, c * chunk:(c + 1) * chunk]
                    upper = rep.clamp_min(0) * keys.amax(0) + rep.clamp_max(0) * keys.amin(0)
                    bounds.append((float(upper.sum()), c))
                accepted = [c for _, c in sorted(bounds, reverse=True)[:cfg.sel_k]]
                for c in accepted:
                    mask[batch, heads, start:end, c * chunk:(c + 1) * chunk] = True
                for i in range(start, end):
                    mask[batch, heads, i, :min(first + i + 1, cfg.sink_chunks * chunk)] = True
                    mask[batch, heads, i, cutoff * chunk:first + i + 1] = True
    return sdpa(q.double(), key.double(), value.double(), mask, scale=scale, enable_gqa=True)


@pytest.mark.parametrize("hierarchy", [0, 6])
@pytest.mark.parametrize("budget", [0, 3, 100])
def test_sparse_prefill_matches_masked_fp64_oracle(hierarchy, budget):
    torch.manual_seed(92)
    cfg = Options(chunk=4, window_chunks=2, sink_chunks=2, sel_k=budget, prefill_block=7, page_chunks=7,
                  summary_group=hierarchy, summary_top_groups=100)
    layer = OffloadLayer(cfg, 0)
    k, v = (torch.randn(2, 2, 117, 13, dtype=torch.float64) for _ in range(2))
    q = torch.randn(2, 6, 28, 13, dtype=torch.float64)
    first = k.shape[-2] - q.shape[-2]
    scale = 1 / math.sqrt(q.shape[-1])
    layer.update(k[..., :first, :], v[..., :first, :])
    layer.compact()
    tail_k, tail_v = layer.update(k[..., first:, :], v[..., first:, :])
    got = layer._sparse_prefill(q, tail_k, tail_v, scale)
    expected = _sparse_reference(q, k, v, first, cfg, scale)
    torch.testing.assert_close(got, expected, atol=1e-11, rtol=1e-10)
    if budget == 100:
        pos = torch.arange(k.shape[-2])
        ref = sdpa(q, k, v, pos <= pos[first:, None], scale=scale, enable_gqa=True)
        torch.testing.assert_close(got, ref, atol=1e-11, rtol=1e-10)

    changed = q.clone()
    changed[..., 1:cfg.prefill_block, :] *= -40
    out = layer._sparse_prefill(changed, tail_k, tail_v, scale)
    torch.testing.assert_close(out[..., 0, :], got[..., 0, :])


@pytest.mark.parametrize("quantized", [False, True])
def test_random_page_reads_and_quantization_bound(tmp_path, quantized):
    torch.manual_seed(112)
    b, g, n, c, d = 2, 2, 15, 5, 13
    k = torch.randn(b, g, n, c, d)
    v = torch.randn_like(k)
    k[:, :, 0] = 0
    store = KVPages(k.flatten(2, 3), 4, c, quantized, str(tmp_path), 1)
    for start, stop in [(0, 2), (2, 13), (13, n)]:
        store.append(k[:, :, start:stop], v[:, :, start:stop])
    rows, chunks = torch.tensor([0, 2, 1, 3, 1, 1]), torch.tensor([0, 9, 6, 14, 6, 2])
    actual = store.read(rows, chunks)
    for tensor, got in zip((k, v), actual):
        ref = tensor.flatten(0, 1)[rows, chunks]
        quantization_bound = ref.abs().amax(-1, keepdim=True) / 254
        if quantized:
            assert torch.all((got - ref).abs() <= quantization_bound + 2e-7)
        else:
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
    assert len(store.pages) == 4


def test_slot_lru_preserves_hits_and_gathers_misses_across_pages():
    torch.manual_seed(863)
    k = torch.randn(2, 2, 25, 3, 9)
    v = torch.randn_like(k)
    store = KVPages(k.flatten(2, 3), 5, 3)
    store.append(k, v)
    slots = SlotCache(k.flatten(2, 3), 5, 3, "cpu")
    for step in range(100):
        ids = torch.stack([torch.randperm(25)[:3] for _ in range(4)])
        age, owner = slots.age.clone(), slots.owner.clone()
        a, b = slots.read(store, ids)
        rows = torch.arange(4)[:, None]
        torch.testing.assert_close(a, k.flatten(0, 1)[rows, ids], atol=0, rtol=0)
        torch.testing.assert_close(b, v.flatten(0, 1)[rows, ids], atol=0, rtol=0)
        for row in range(4):
            matches = torch.isin(owner[row], ids[row])
            misses = int((~torch.isin(ids[row], owner[row])).sum())
            evicted = ~torch.isin(owner[row], slots.owner[row]) & (owner[row] >= 0)
            expected = torch.sort(age[row, ~matches]).values[:misses]
            observed = age[row, evicted].sort().values
            if step >= 4:
                assert torch.equal(observed, expected)
    assert 0 < int(slots.miss) < slots.total


def test_adaptive_hierarchy_matches_flat_with_exhaustive_coarse_search():
    torch.manual_seed(83)
    options = dict(chunk=4, window_chunks=3, sink_chunks=1, sel_k=5, capacity=4, page_chunks=4)
    flat = OffloadLayer(Options(**options), 0)
    tree = OffloadLayer(Options(**options, summary_group=-1, summary_top_groups=100), 0)
    for size in (20, 36, 64, 125):
        k, v = (torch.randn(2, 2, size, 11) for _ in range(2))
        for layer in (flat, tree):
            layer.update(k, v)
            layer.compact()
        q = torch.randn(2, 6, 1, 11)
        limit = torch.tensor([tree.store.length])
        ids, valid = tree.select(q, limit, 0.3)
        expected, exact_valid = flat.select(q, limit, 0.3)
        torch.testing.assert_close(valid, exact_valid)
        torch.testing.assert_close(ids[valid], expected[exact_valid])
    assert 1 < tree.summary_group < tree.store.length


@pytest.mark.parametrize("mode", [False, True, "head"])
def test_resident_flex_plan_covers_exact_causal_attention_at_full_budget(mode):
    from engram.block_prefill import block_plan

    torch.manual_seed(21)
    q, k = torch.randn(2, 6, 103, 12), torch.randn(2, 2, 103, 12)
    cfg = dict(chunk=16, prefill_block=32, sink_chunks=1, window_chunks=2, sel_k=100,
               score="quest", per_group=mode)
    counts, blocks = block_plan(q, k, cfg, 0, 0.3)
    for i in range(counts.shape[-1]):
        end = min(q.shape[-2], (i + 1) * cfg["prefill_block"])
        expected = torch.arange(math.ceil(end / cfg["chunk"]), dtype=torch.int32)
        for num, row in zip(counts[..., i].flatten(), blocks[..., i, :].flatten(0, 1)):
            torch.testing.assert_close(row[:num], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and mapped pinned memory")
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.bfloat16, 0.15)])
def test_mapped_cuda_matches_portable_decode(dtype, atol):
    """fp32 compares the kernels themselves. In bf16 each path is ~0.05 from the fp32 logits and rounding can also
    flip a near-tie in chunk selection, so there only gross errors are checked."""
    pytest.importorskip("triton")
    torch.manual_seed(45)
    model = _model().cuda().eval().to(dtype)
    ids = torch.randint(0, 128, (2, 320), device="cuda")
    options = dict(chunk=16, window_chunks=2, sel_k=4, gpu_slots=6, page_chunks=4)
    with torch.inference_mode():
        portable = OffloadCache(model, **options)
        mapped = OffloadCache(model, **options, mapped_decode=True)
        for cache in (portable, mapped):
            prefill(model, ids[:, :303], cache, step=101)
        for i in range(303, ids.shape[1]):
            out, ref = (model(ids[:, i:i + 1], **cache_argument(model, cache)).logits
                        for cache in (mapped, portable))
            torch.testing.assert_close(out, ref, atol=atol, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and mapped pinned memory")
@pytest.mark.parametrize("bits", [(4, 4), (4, 2), (2, 2), (4, 4, "stream"), (4, 4, "packed"), (4, 2, "packed")])
def test_mapped_low_bit_matches_portable_decode(bits):
    pytest.importorskip("triton")
    torch.manual_seed(46)
    model = _model().cuda().eval()                                       # fp32: both paths dequantize the same codes
    ids = torch.randint(0, 128, (2, 320), device="cuda")
    options = dict(chunk=16, window_chunks=2, sel_k=4, gpu_slots=6, page_chunks=4, kv_bits=bits[0],
                   value_bits=bits[1])
    with torch.inference_mode():
        portable = OffloadCache(model, **options)
        # "stream": fewer slots than sel_k, so mapped decode streams the selection with no slot cache
        extra = {"gpu_slots": 2} if bits[2:] == ("stream",) else {"packed_slots": True} if bits[2:] == ("packed",) else {}
        mapped = OffloadCache(model, **{**options, **extra}, mapped_decode=True)
        for cache in (portable, mapped):
            prefill(model, ids[:, :303], cache, step=101)
        for i in range(303, ids.shape[1]):
            out, ref = (model(ids[:, i:i + 1], **cache_argument(model, cache)).logits
                        for cache in (mapped, portable))
            torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and mapped pinned memory")
@pytest.mark.parametrize("bits", [0, 4, 2])
def test_mapped_full_decode_matches_portable(bits):
    pytest.importorskip("triton")
    torch.manual_seed(47)
    model = _model().cuda().eval()
    ids = torch.randint(0, 128, (2, 320), device="cuda")
    options = dict(mode="full", chunk=16, window_chunks=2, page_chunks=4, kv_bits=bits)
    with torch.inference_mode():
        portable = OffloadCache(model, **options)
        mapped = OffloadCache(model, **options, mapped_decode=True)
        for cache in (portable, mapped):
            prefill(model, ids[:, :303], cache, step=101)
        for i in range(303, ids.shape[1]):
            out, ref = (model(ids[:, i:i + 1], **cache_argument(model, cache)).logits
                        for cache in (mapped, portable))
            torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


def test_grouped_quest_decode_matches_resident_cache():
    from engram.hf_kvsel import enable
    from engram.hf_offload import offload
    from transformers import DynamicCache

    resident, paged = _model(), _model()
    ids = torch.randint(0, 128, (1, 195))
    common = dict(chunk=8, window_chunks=3, sel_k=3, sink_chunks=1, score="quest")
    with torch.inference_mode():
        a, b = DynamicCache(config=resident.config), DynamicCache(config=paged.config)
        for model, cache in ((resident, a), (paged, b)):
            model.set_attn_implementation("sdpa")
            model(ids[:, :176], **cache_argument(model, cache))
        enable(resident, per_group=True, **common)
        offload(paged, b, gpu_slots=5, **common)
        for pos in range(176, ids.shape[-1]):
            token = ids[:, pos:pos + 1]
            ref = resident(token, **cache_argument(resident, a)).logits
            got = paged(token, **cache_argument(paged, b)).logits
            torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("bits", [4, 2])
def test_low_bit_pages_respect_group_bounds(tmp_path, bits):
    torch.manual_seed(bits)
    b, g, n, c, d = 1, 2, 9, 32, 64
    k = torch.randn(b, g, n, c, d)
    k[..., 3] *= 20                                                             # outlier channel, as in real keys
    v = torch.randn_like(k)
    store = KVPages(k.flatten(2, 3), 4, c, bits, str(tmp_path), 1)
    store.append(k[:, :, :5], v[:, :, :5])
    store.append(k[:, :, 5:], v[:, :, 5:])
    rows, chunks = torch.tensor([0, 1, 1, 0]), torch.tensor([8, 0, 4, 4])
    got_k, got_v = store.read(rows, chunks)
    ref_k, ref_v = (t.flatten(0, 1)[rows, chunks] for t in (k, v))
    step = 2 ** bits - 1
    k_bound = (ref_k.amax(-2, keepdim=True) - ref_k.amin(-2, keepdim=True)) / step / 2      # per channel over tokens
    rv = ref_v.unflatten(-1, (-1, store.value_group if bits in (2, 4) else 32))
    v_bound = ((rv.amax(-1, keepdim=True) - rv.amin(-1, keepdim=True)) / step / 2).expand_as(rv).flatten(-2)
    assert torch.all((got_k - ref_k).abs() <= k_bound * 1.01 + 1e-2)        # fp16 scales add a little
    assert torch.all((got_v - ref_v).abs() <= v_bound * 1.01 + 1e-2)
    blocks = list(store.blocks())
    dense_k = torch.cat([kb for _, kb, _ in blocks], 1).view(g, n, c, d)
    assert torch.allclose(dense_k[rows, chunks], got_k)


@pytest.mark.parametrize("bits", [8, 4, 2, (4, 2), (4, 2, 64)])
def test_low_bit_full_attention_stays_close(bits):
    bits, value_bits, group = (*bits, 0)[:3] if isinstance(bits, tuple) else (bits, 0, 0)
    model = _model()
    model.set_attn_implementation("sdpa")
    ids = torch.randint(0, 128, (1, 300))
    with torch.inference_mode():
        reference = model(ids, use_cache=False).logits[0, -1].log_softmax(-1)
        cache = OffloadCache(model, mode="full", chunk=32, window_chunks=2, kv_bits=bits, value_bits=value_bits,
                             value_group=group)
        prefill(model, ids[:, :-1], cache, step=100)
        if value_bits:
            store = next(layer.store for layer in cache.layers if getattr(layer, "store", None) is not None)
            assert store.pages[0][1].shape[-1] * 2 == store.pages[0][0].shape[-1]      # values packed at half the bits
        out = model(ids[:, -1:], **cache_argument(model, cache)).logits[0, -1].log_softmax(-1)
    kl = float((reference.exp() * (reference - out)).sum())
    assert kl < {8: 1e-4, 4: 1e-2, 2: 5e-2}[value_bits or bits]


@pytest.mark.parametrize("bits", [8, 4])
def test_packed_quest_bounds_contain_keys(bits):
    from engram.kv_chunks import pack_bounds, unpack_bounds
    torch.manual_seed(bits)
    keys = torch.randn(1, 2, 7, 32, 64) * torch.linspace(0.1, 20, 64)
    lo, hi = keys.amin(3), keys.amax(3)
    plo, phi = unpack_bounds(*pack_bounds(lo, hi, bits), bits)
    assert torch.all(plo <= lo + 1e-5) and torch.all(phi >= hi - 1e-5)
    width = (hi - lo).mean()
    assert ((phi - plo).mean() - width) / width < {8: 0.05, 4: 1.0}[bits]


@pytest.mark.parametrize("bits", [8, 4])
def test_packed_summaries_select_like_full_precision(bits):
    model = _model()
    model.set_attn_implementation("sdpa")
    ids = torch.randint(0, 128, (1, 400))
    with torch.inference_mode():
        out = {}
        for sb in (0, bits):
            cache = OffloadCache(model, chunk=16, window_chunks=2, sel_k=1000, summary_bits=sb)
            prefill(model, ids[:, :-1], cache, step=200)
            out[sb] = model(ids[:, -1:], **cache_argument(model, cache)).logits[0, -1]
    torch.testing.assert_close(out[0], out[bits], atol=1e-4, rtol=1e-4)      # all chunks chosen either way


@pytest.mark.parametrize("bits", [8, 4])
def test_packed_scores_equal_unpacked(bits):
    from engram.kv_chunks import pack_bounds, quest_scores, quest_scores_packed, unpack_bounds
    torch.manual_seed(bits)
    keys = torch.randn(1, 2, 9, 32, 64)
    packed = pack_bounds(keys.amin(3), keys.amax(3), bits)
    q = torch.randn(1, 2, 3, 2, 64)
    torch.testing.assert_close(quest_scores_packed(q, *packed, bits),
                               quest_scores(q, *unpack_bounds(*packed, bits)), atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("bits", [8, 4])
def test_packed_pool_reps_dot_products(bits):
    from engram.kv_chunks import pack_reps, rep_dots_packed
    torch.manual_seed(bits)
    reps = torch.randn(1, 2, 5, 4, 64)
    q = torch.randn(1, 2, 3, 1, 64)
    exact = torch.einsum("bgrtd,bgnmd->bgrtnm", q, reps)
    approx = rep_dots_packed(q, *pack_reps(reps, bits), bits)
    rel = (approx - exact).norm() / exact.norm()
    assert rel < {8: 0.01, 4: 0.15}[bits]



@pytest.mark.skipif(not torch.cuda.is_available(), reason="batched prefill uses flash attention")
@pytest.mark.parametrize("pad", [0, 5])
def test_batched_sparse_prefill_matches_masked_oracle(pad):
    torch.manual_seed(93)
    cfg = Options(chunk=16, window_chunks=3, sink_chunks=1, sel_k=5, prefill_block=32, page_chunks=8, prefill_queries=1)
    layer = OffloadLayer(cfg, 0)
    t = 128 - pad
    k, v = (torch.randn(1, 2, 320 + t, 16, device="cuda") for _ in range(2))
    q = torch.randn(1, 4, t, 16, device="cuda")
    first, scale = 320, 0.25
    layer.update(*(x[..., :first, :].bfloat16() for x in (k, v)))
    layer.compact()
    tail_k, tail_v = layer.update(*(x[..., first:, :].bfloat16() for x in (k, v)))
    fast = layer._batched_prefill(q.bfloat16(), tail_k, tail_v, scale)
    assert fast is not None
    ref = _sparse_reference(*(x.bfloat16().double().cpu() for x in (q, k, v)), first, cfg, scale)
    torch.testing.assert_close(fast.double().cpu(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="batched prefill uses flash attention")
def test_batched_sparse_prefill_last_query_selects_for_its_block():
    """A key that only the last query of a block matches must be visible to that query."""
    torch.manual_seed(94)
    cfg = Options(chunk=16, window_chunks=2, sink_chunks=1, sel_k=2, prefill_block=32, page_chunks=8)
    layer = OffloadLayer(cfg, 0)
    k, v = torch.randn(1, 1, 320 + 32, 16, device="cuda") * 0.1, torch.randn(1, 1, 320 + 32, 16, device="cuda")
    k[..., 100, :] = 0
    k[..., 100, 0] = 50                                          # a needle chunk at token 100
    v[..., 100, :] = 7
    q = torch.randn(1, 1, 32, 16, device="cuda") * 0.1
    q[..., -1, :] = 0
    q[..., -1, 0] = 1                                            # only the last query asks for it
    layer.update(*(x[..., :320, :].bfloat16() for x in (k, v)))
    layer.compact()
    tail_k, tail_v = layer.update(*(x[..., 320:, :].bfloat16() for x in (k, v)))
    out = layer._batched_prefill(q.bfloat16(), tail_k, tail_v, 1.0)
    assert out is not None and float(out[0, 0, -1].float().mean()) > 6
