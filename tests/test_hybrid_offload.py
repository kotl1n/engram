import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import DynamicCache

from engram.hf_offload import OffloadCache, OffloadLayer, cache_argument, prefill


def _hybrid():
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    c = Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
                          linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                          layer_types=["linear_attention", "full_attention"] * 2, max_position_embeddings=4096)
    return Qwen3_5ForCausalLM(c).eval()


@pytest.mark.parametrize("mode", ["full", "sparse"])
def test_hybrid_offload_matches_dynamic_cache(mode):
    model = _hybrid()
    ids = torch.randint(0, 128, (1, 300))
    with torch.no_grad():
        ref_cache = DynamicCache(config=model.config)
        ref = [model(ids[:, :280], past_key_values=ref_cache, use_cache=True).logits[:, -1]]
        cache = OffloadCache(model, chunk=8, window_chunks=2, sel_k=1000, mode=mode, capacity=320)
        assert [type(x) is OffloadLayer for x in cache.layers] == [False, True, False, True]
        got = [prefill(model, ids[:, :280], cache, step=96)]
        for i in range(280, 300):
            ref.append(model(ids[:, i:i + 1], past_key_values=ref_cache, use_cache=True).logits[:, -1])
            got.append(model(ids[:, i:i + 1], **cache_argument(model, cache), use_cache=True).logits[:, -1])
    torch.testing.assert_close(torch.cat(got), torch.cat(ref), atol=2e-4, rtol=2e-4)


def test_dense_tail_layers_read_the_whole_archive():
    model = _hybrid()
    ids = torch.randint(0, 128, (1, 300))
    cache = OffloadCache(model, chunk=8, window_chunks=2, sel_k=2, gpu_slots=4, dense_tail_layers=1, capacity=320)
    assert [getattr(x, "cfg", None) and x.cfg.mode for x in cache.layers] == [None, "sparse", None, "full"]
    with torch.no_grad():
        ref_cache = DynamicCache(config=model.config)
        model(ids[:, :280], past_key_values=ref_cache, use_cache=True)
        prefill(model, ids[:, :280], cache, step=96)
        ref = model(ids[:, 280:281], past_key_values=ref_cache, use_cache=True).logits
        got = model(ids[:, 280:281], **cache_argument(model, cache), use_cache=True).logits
    assert torch.isfinite(got).all() and (got - ref).abs().max() < 1.0


def test_generate_continues_from_a_stepwise_prefill():
    from transformers import DynamicCache

    model = _hybrid()
    model.generation_config.pad_token_id = 0
    ids = torch.randint(2, 100, (1, 300))
    ref = model.generate(ids, max_new_tokens=8, do_sample=False, **cache_argument(model, DynamicCache(config=model.config)))
    cache = OffloadCache(model, mode="full", chunk=8, window_chunks=2, capacity=320)
    prefill(model, ids[:, :-1], cache, step=64)
    out = model.generate(ids, max_new_tokens=8, do_sample=False, **cache_argument(model, cache))
    assert out[0, 300:].tolist() == ref[0, 300:].tolist()


@pytest.mark.parametrize("kind", ["dynamic", "full", "sparse"])
def test_snapshot_restore_answers_like_a_fresh_prefill(kind):
    from engram.hf_offload import restore, snapshot

    model = _hybrid()
    doc = torch.randint(2, 100, (1, 300))
    questions = [torch.randint(2, 100, (1, 7)) for _ in range(2)]

    def make():
        if kind == "dynamic":
            return DynamicCache(config=model.config)
        return OffloadCache(model, mode=kind, sel_k=4, chunk=8, window_chunks=2, kv_bits=4, capacity=400)

    def ask(cache, q):
        with torch.no_grad():
            first = model(q, **cache_argument(model, cache), use_cache=True).logits[:, -1]
            nxt = first.argmax(-1, keepdim=True)
            out = [first]
            for _ in range(5):                                    # enough tokens to cross a chunk boundary
                out.append(model(nxt, **cache_argument(model, cache), use_cache=True).logits[:, -1])
                nxt = out[-1].argmax(-1, keepdim=True)
        return torch.cat(out)

    def fresh(q):
        cache = make()
        with torch.no_grad():
            if kind == "dynamic":
                model(doc, **cache_argument(model, cache), use_cache=True)
            else:
                prefill(model, doc, cache, step=64)
        return ask(cache, q)

    cache = make()
    with torch.no_grad():
        if kind == "dynamic":
            model(doc, **cache_argument(model, cache), use_cache=True)
        else:
            prefill(model, doc, cache, step=64)
    state = snapshot(cache)
    for q in questions:
        got = ask(cache, q)
        restore(cache, state)
        torch.testing.assert_close(got, fresh(q), atol=1e-4, rtol=1e-4)


def test_attention_votes_leave_the_cache_unchanged():
    from engram.hf_offload import attention_votes

    model = _hybrid()
    doc = torch.randint(2, 100, (1, 300))
    q = torch.randint(2, 100, (1, 7))
    cache = OffloadCache(model, mode="sparse", sel_k=4, chunk=8, window_chunks=2, kv_bits=4, capacity=400)
    with torch.no_grad():
        prefill(model, doc, cache, step=64)
    votes = attention_votes(model, cache, q[0].tolist())
    chunks = cache.layers[1].store.length
    assert votes.shape == (chunks,) and abs(votes.sum() - 2.0) < 1e-4   # two full-attention layers, one vote each
    with torch.no_grad():
        after = model(q, **cache_argument(model, cache), use_cache=True).logits
    fresh = OffloadCache(model, mode="sparse", sel_k=4, chunk=8, window_chunks=2, kv_bits=4, capacity=400)
    with torch.no_grad():
        prefill(model, doc, fresh, step=64)
        ref = model(q, **cache_argument(model, fresh), use_cache=True).logits
    torch.testing.assert_close(after, ref)


@pytest.mark.parametrize("mode", ["full", "sparse"])
def test_saved_cache_answers_like_a_fresh_prefill(mode, tmp_path):
    from engram.hf_offload import cache_state, load_cache

    model = _hybrid()
    doc = torch.randint(2, 100, (1, 300))
    q = torch.randint(2, 100, (1, 7))
    make = lambda: OffloadCache(model, mode=mode, sel_k=4, chunk=8, window_chunks=2, kv_bits=4, capacity=400)
    cache = make()
    with torch.no_grad():
        prefill(model, doc, cache, step=64)
    torch.save(cache_state(cache), tmp_path / "doc.pt")
    with torch.no_grad():
        ref = model(q, **cache_argument(model, cache), use_cache=True).logits
    loaded = load_cache(make(), torch.load(tmp_path / "doc.pt", weights_only=True, mmap=True), "cpu")
    with torch.no_grad():
        out = model(q, **cache_argument(model, loaded), use_cache=True).logits
        nxt = model(out[:, -1:].argmax(-1), **cache_argument(model, loaded), use_cache=True).logits
    torch.testing.assert_close(out, ref)
    assert nxt.isfinite().all()
