"""kvsel parts: оценка чанка по лучшему из P кусков. Сверка всех трёх путей с перебором в лоб."""
import types

import pytest
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

from engram.hf_kvsel import disable, enable, grow_cache, kvsel_attention

C, W, S, K, H, KV, DH = 8, 2, 1, 2, 4, 2, 16


def _module(parts, grp, graph=False):
    cfg = dict(chunk=C, window_chunks=W, sel_k=K, sink_chunks=S, score="mean", per_group=grp,
               compile_decode="graph" if graph else False, parts=parts)
    return types.SimpleNamespace(config=types.SimpleNamespace(engram_kvsel=cfg, _attn_implementation="engram_kvsel"),
                                 layer_idx=0)


def _brute(q, k, v, t, parts, grp):
    """Внимание токена t: q [H,dh] — запрос этого токена, k/v [KV,T,dh]. -> (выход [H,dh], выбранные чанки по головам)."""
    rep, scale = H // KV, DH ** -0.5
    qc = t // C
    cand = list(range(S, qc - W + 1))
    piece = C // parts

    def dot(h, j, p):
        return q[h].double() @ k[h // rep, j * C + p * piece:j * C + (p + 1) * piece].double().mean(0)

    out, chosen = [], []
    for h in range(H):
        heads = [h] if grp == "head" else range(h // rep * rep, (h // rep + 1) * rep) if grp else range(H)
        score = torch.tensor([max(sum(dot(x, j, p) for x in heads) for p in range(parts)) for j in cand])
        sel = [cand[i] for i in score.topk(min(K, len(cand))).indices.tolist()] if cand else []
        pos = [i for i in range(t + 1) if i // C >= qc - (W - 1) or i // C < S or i // C in sel]
        prob = (k[h // rep, pos] @ q[h] * scale).softmax(0)
        out.append(prob @ v[h // rep, pos])
        chosen.append(sorted(sel))
    return torch.stack(out), chosen


def _data(T):
    g = torch.Generator().manual_seed(3)
    return (torch.randn(1, H, T, DH, generator=g) * 2, torch.randn(1, KV, T, DH, generator=g),
            torch.randn(1, KV, T, DH, generator=g))


@pytest.mark.parametrize("grp", [False, True, "head"])
@pytest.mark.parametrize("parts", [1, 2, 4, 8])
def test_parallel_matches_bruteforce(parts, grp):
    T = 83
    q, k, v = _data(T)
    y = kvsel_attention(_module(parts, grp), q, k, v, None)[0]                  # [1,T,H,dh]
    ref = torch.stack([_brute(q[0, :, t], k[0], v[0], t, parts, grp)[0] for t in range(T)])
    torch.testing.assert_close(y[0], ref, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("grp", [False, True, "head"])
@pytest.mark.parametrize("parts", [1, 4])
def test_step_decoding_matches_bruteforce(parts, grp, graph):
    T, start, cap = 83, 60, 128
    q, k, v = _data(T)
    bk, bv = (torch.zeros(1, KV, cap, DH) for _ in range(2))
    bk[:, :, :T], bv[:, :, :T] = k, v
    m = _module(parts, grp, graph)
    for t in range(start, T):                                                   # проходит границы чанков
        y = kvsel_attention(m, q[:, :, t:t + 1], bk[:, :, :t + 1], bv[:, :, :t + 1], None)[0]
        ref = _brute(q[0, :, t], k[0], v[0], t, parts, grp)[0]
        torch.testing.assert_close(y[0, 0], ref, atol=2e-5, rtol=2e-5)


def test_parts_find_a_short_fact():
    """Один ключ-«факт» тонет в среднем чанка с шумом против него, но виден в среднем своего куска."""
    T = 80
    k = torch.zeros(1, 1, T, DH)
    v = torch.zeros(1, 1, T, DH)
    k[0, 0, 2 * C + 1, 0] = 8.                                                   # чанк 2: факт и отрицательный остаток
    k[0, 0, 2 * C + 2:3 * C, 0] = -2.
    k[0, 0, 3 * C:5 * C, 0] = 0.1                                                # чанки 3, 4: слабый ровный фон
    v[0, 0, 2 * C + 1, 1] = 1.
    q = torch.zeros(1, 1, T, DH)
    q[..., 0] = 4.
    got = {}
    for parts in (1, 4):
        got[parts] = kvsel_attention(_module(parts, False), q, k, v, None)[0][0, -1, 0, 1].item()
    assert got[4] > 0.9 and got[1] < 0.01


@pytest.mark.parametrize("graph", [False, True])
def test_model_step_matches_parallel_with_parts(graph):
    torch.manual_seed(0)
    c = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
    m = Qwen3ForCausalLM(c).eval()
    m.config._attn_implementation = "sdpa"
    ids = torch.randint(0, 128, (1, 200))
    kw = dict(chunk=16, window_chunks=2, sel_k=2, per_group="head", parts=4)
    enable(m, compile_decode="graph" if graph else False, chunk=16, window_chunks=2, sel_k=2, per_group="head", parts=4)
    with torch.no_grad():
        par = m(ids).logits[0, 160:]
        cache = DynamicCache(config=m.config)
        m(ids[:, :160], past_key_values=cache, use_cache=True)
        grow_cache(cache, 64)
        step = torch.stack([m(ids[:, i:i + 1], past_key_values=cache, use_cache=True).logits[0, -1]
                            for i in range(160, 200)])
    disable(m)
    assert (step - par).abs().max() < 1e-4


@pytest.mark.parametrize("kw", [dict(parts=0), dict(parts=3), dict(parts=4, score="quest")])
def test_parts_validation(kw):
    with pytest.raises(ValueError):
        enable(None, chunk=16, **kw)


def test_cache_multi_token_step_and_crop():
    """Несколько токенов поверх кэша = полное внимание (окно покрывает всё); crop после grow_cache не отменяется."""
    torch.manual_seed(0)
    c = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
                    num_key_value_heads=1, head_dim=16)
    m = Qwen3ForCausalLM(c).eval()
    m.config._attn_implementation = "sdpa"
    ids = torch.randint(0, 64, (1, 60))
    with torch.no_grad():
        ref = m(ids).logits[0, 50:]
        enable(m, chunk=8, window_chunks=16, sel_k=2)
        cache = DynamicCache(config=m.config)
        m(ids[:, :50], past_key_values=cache, use_cache=True)
        y = m(ids[:, 50:], past_key_values=cache, use_cache=True).logits[0]
        torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
        grow_cache(cache, 64)
        cache.crop(-10)
        y = m(ids[:, 50:51], past_key_values=cache, use_cache=True).logits[0]
        assert cache.layers[0].keys.shape[-2] == 51
        torch.testing.assert_close(y, ref[:1], atol=1e-5, rtol=1e-5)
        disable(m)
