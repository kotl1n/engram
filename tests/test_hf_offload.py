import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, DynamicCache

from engram.hf_offload import offload


def _model():
    torch.manual_seed(0)
    c = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
    return Qwen3ForCausalLM(c).eval()


def _decode(m, ids, steps, **kw):
    with torch.no_grad():
        cache = DynamicCache(config=m.config)
        out = m(ids, past_key_values=cache, use_cache=True)
        if kw:
            offload(m, cache, **kw)
        nxt, lg = out.logits[:, -1:].argmax(-1), []
        for _ in range(steps):
            o = m(nxt, past_key_values=cache, use_cache=True)
            lg.append(o.logits[0, -1]); nxt = o.logits[:, -1:].argmax(-1)
    m.config._attn_implementation = "sdpa"
    for mod in m.modules():
        if hasattr(mod, "config"):
            mod.config._attn_implementation = "sdpa"
        mod.__dict__.pop("_off", None)
    return torch.stack(lg)


def test_offload_matches_full_attention():
    m = _model().float()
    m.config._attn_implementation = "sdpa"
    ids = torch.randint(0, 128, (1, 700))
    ref = _decode(m, ids, 6)
    full = _decode(m, ids, 6, chunk=16, window_chunks=4, sel_k=8, score="quest", mode="full")
    assert (full - ref).abs().max() < 1e-4
    allc = _decode(m, ids, 6, chunk=16, window_chunks=4, sel_k=1000, score="quest")   # все чанки = полное
    assert (allc - ref).abs().max() < 1e-4


def test_gpu_slot_cache_matches_plain_selection():
    m = _model().float()
    m.config._attn_implementation = "sdpa"
    ids = torch.randint(0, 128, (1, 900))
    a = _decode(m, ids, 12, chunk=16, window_chunks=4, sel_k=6, score="quest")
    b = _decode(m, ids, 12, chunk=16, window_chunks=4, sel_k=6, score="quest", gpu_slots=9)    # мало слотов: вытеснения
    assert (a - b).abs().max() < 1e-5
