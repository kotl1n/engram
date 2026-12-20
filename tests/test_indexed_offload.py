import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.qwen4_moe")
from transformers import DynamicCache

from engram.hf_offload import IndexedOffloadLayer, OffloadCache, cache_argument, prefill


def _qwen4():
    from transformers import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    torch.manual_seed(0)
    c = Qwen4MoeTextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=64, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, num_experts=4, num_experts_per_tok=2, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16, full_attention_interval=2, indexer_n_heads=2,
        indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4, ple_layer_ids=[1],
        eos_token_id=1, ngram_vocab_size_base=1000, ple_embed_dim=32, hc_lowrank=8, num_mtp_layers=0,
        max_position_embeddings=4096)
    return Qwen4MoeForCausalLM(c).eval()


@pytest.mark.parametrize("slots", [0, 64])
@pytest.mark.parametrize("bits", [0, 4])
def test_indexed_offload_matches_dynamic_cache(slots, bits):
    model = _qwen4()
    ids = torch.randint(0, 128, (1, 330))
    with torch.no_grad():
        ref_cache = DynamicCache(config=model.config)
        ref = [model(ids[:, :300], past_key_values=ref_cache, use_cache=True).logits[:, -1]]
        for i in range(300, 330):
            ref.append(model(ids[:, i:i + 1], past_key_values=ref_cache, use_cache=True).logits[:, -1])
        cache = OffloadCache(model, chunk=8, window_chunks=2, gpu_slots=slots, kv_bits=bits, capacity=340)
        assert [type(x) is IndexedOffloadLayer for x in cache.layers] == [False, True, False, True]
        got = [prefill(model, ids[:, :300], cache, step=96)]
        for i in range(300, 330):
            got.append(model(ids[:, i:i + 1], **cache_argument(model, cache), use_cache=True).logits[:, -1])
        assert cache.layers[1].prefix_length > 200                # most of the context really sits in the archive
    tol = 2e-4 if not bits else 0.15
    torch.testing.assert_close(torch.cat(got), torch.cat(ref), atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mapped pages need CUDA")
@pytest.mark.parametrize("slots", [0, 64])
@pytest.mark.parametrize("bits", [0, 4])
def test_indexed_mapped_decode_matches_dynamic_cache(slots, bits):
    model = _qwen4().cuda()
    ids = torch.randint(0, 128, (1, 330), device="cuda")
    with torch.no_grad():
        ref_cache = DynamicCache(config=model.config)
        ref = [model(ids[:, :300], past_key_values=ref_cache, use_cache=True).logits[:, -1]]
        for i in range(300, 330):
            ref.append(model(ids[:, i:i + 1], past_key_values=ref_cache, use_cache=True).logits[:, -1])
        cache = OffloadCache(model, chunk=8, window_chunks=2, mode="sparse", sel_k=4, gpu_slots=slots or 4,                 # 4 slots < 64: chunks stream each step
                            
                             kv_bits=bits, mapped_decode=True, capacity=340)
        got = [prefill(model, ids[:, :300], cache, step=96)]
        for i in range(300, 330):
            got.append(model(ids[:, i:i + 1], **cache_argument(model, cache), use_cache=True).logits[:, -1])
        assert cache.layers[1].store.mapped
    tol = 2e-4 if not bits else 0.15
    torch.testing.assert_close(torch.cat(got), torch.cat(ref), atol=tol, rtol=tol)


def test_blocked_indexer_matches_native_selection():
    from engram.hf_offload import _block_indexers

    model = _qwen4()
    ids = torch.randint(0, 128, (1, 150))
    picks = {}

    def record(name):
        def hook(module, args, kwargs, out):
            picks.setdefault(name, []).append(out)
        return hook

    def run():
        picks.clear()
        hooks = [m.register_forward_hook(record(n), with_kwargs=True) for n, m in model.named_modules()
                 if type(m).__name__.endswith("QSAIndexer")]
        cache = DynamicCache(config=model.config)
        with torch.no_grad():
            logits = [model(ids[:, :70], past_key_values=cache, use_cache=True).logits,
                      model(ids[:, 70:], past_key_values=cache, use_cache=True).logits]
        for h in hooks:
            h.remove()
        return torch.cat(logits, 1), {k: [x.clone() for x in v] for k, v in picks.items()}

    ref, ref_picks = run()
    _block_indexers(model, score_bytes=1)                         # smallest blocks: one compression group each
    got, got_picks = run()
    # Blocks see the cache exactly as smaller prefill steps would. In this random tiny model a few queries have
    # near-tied group scores, which flip with the matmul shape (native stepwise prefill flips them too).
    same = total = 0
    for name in ref_picks:
        for a, b in zip(ref_picks[name], got_picks[name]):
            rows = (a.sort(-1).values == b.sort(-1).values).all(-1)
            same, total = same + int(rows.sum()), total + rows.numel()
    assert same >= 0.9 * total
    torch.testing.assert_close(got, ref, atol=0.05, rtol=0.05)


def test_indexed_snapshot_restore_answers_like_a_fresh_prefill():
    from engram.hf_offload import restore, snapshot

    model = _qwen4()
    doc, q = torch.randint(2, 128, (1, 300)), torch.randint(2, 128, (1, 9))

    def run(cache):
        with torch.no_grad():
            return model(q, **cache_argument(model, cache), use_cache=True).logits[:, -1]

    def fresh():
        cache = OffloadCache(model, chunk=8, window_chunks=2, kv_bits=4, capacity=340)
        prefill(model, doc, cache, step=96)
        return cache

    cache = fresh()
    state = snapshot(cache)
    first = run(cache)
    restore(cache, state)
    torch.testing.assert_close(run(cache), first)
    torch.testing.assert_close(first, run(fresh()))
