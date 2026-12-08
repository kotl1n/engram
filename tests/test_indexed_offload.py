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
