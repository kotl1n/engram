import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, DynamicCache

from engram.hf_kvsel import enable, disable, grow_cache


def _run(m, ids, steps, graph):
    disable(m)
    with torch.no_grad():
        cache = DynamicCache(config=m.config)
        out = m(ids, past_key_values=cache, use_cache=True)
        grow_cache(cache, 64)
        enable(m, chunk=16, window_chunks=4, sel_k=6, sink_chunks=1, score="quest", per_group="head",
               compile_decode="graph" if graph else False)
        nxt, lg = out.logits[:, -1:].argmax(-1), []
        for _ in range(steps):
            o = m(nxt, past_key_values=cache, use_cache=True)
            lg.append(o.logits[0, -1]); nxt = o.logits[:, -1:].argmax(-1)
    for mod in m.modules():
        mod.__dict__.pop("_kvsel_g", None); mod.__dict__.pop("_kvsel_sum", None)
    disable(m)
    return torch.stack(lg)


def test_static_graph_decode_matches_dynamic():
    torch.manual_seed(0)
    c = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
    m = Qwen3ForCausalLM(c).eval()
    m.config._attn_implementation = "sdpa"
    ids = torch.randint(0, 128, (1, 600))
    a = _run(m, ids, 20, False)          # 20 шагов: проходит границу чанка (досчёт сводок)
    b = _run(m, ids, 20, True)
    assert (a - b).abs().max() < 1e-4
