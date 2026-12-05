import math

import pytest
import torch
from engram.disk_decode import DiskPrefix, disk_decode


@pytest.mark.parametrize("epsilon", [0, .02, .5])
@pytest.mark.parametrize("disk_keys", [False, True])
def test_disk_prefix(tmp_path, epsilon, disk_keys):
    torch.manual_seed(19)
    k = torch.randn(1, 2, 73, 8)
    v = torch.randn_like(k)
    sk, sv = torch.randn_like(k[:, :, :3]), torch.randn_like(k[:, :, :3])
    q = 4 * torch.randn(1, 4, 1, 8)
    scale = 1 / math.sqrt(8)
    store = DiskPrefix(k, v, tmp_path / "v", 8, disk_keys=disk_keys)
    y = store.attend(q, sk, sv, scale, epsilon)
    keys, values = [torch.cat(pair, 2).repeat_interleave(2, 1) for pair in ((k, sk), (v, sv))]
    prob = (q @ keys.transpose(-1, -2) * scale).softmax(-1)
    full = (prob @ values).transpose(1, 2)
    diameter = (values.amax(2) - values.amin(2)).unsqueeze(1)
    assert ((y - full).abs() <= epsilon * diameter + 2e-6).all()
    assert store.key_bytes_read == (k.numel() * k.element_size() if disk_keys else 0)
    if not epsilon:
        assert store.bytes_read == v.numel() * v.element_size()
    else:
        assert store.bytes_read < v.numel() * v.element_size()


def test_qwen3_disk_logits(tmp_path):
    hf = pytest.importorskip("transformers")
    torch.manual_seed(7)
    model = hf.Qwen3ForCausalLM(hf.Qwen3Config(vocab_size=96, hidden_size=64, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        attn_implementation="sdpa")).eval()
    ids = torch.randint(96, (1, 49))
    with torch.inference_mode():
        ref = model(ids).logits
        with disk_decode(model, tmp_path, chunk=8, epsilon=0) as step:
            for i in range(37, ids.shape[1]):
                out = step(ids[:, :i+1] if i == 37 else ids[:, i:i+1])
                torch.testing.assert_close(out, ref[:, i], atol=1e-6, rtol=1e-5)
    assert model.config._attn_implementation == "sdpa"
    assert not list(tmp_path.iterdir())


def test_resident_hybrid_prefill_and_threshold():
    hf = pytest.importorskip("transformers")
    from engram.hf_kvsel import enable, disable
    model = hf.Qwen3ForCausalLM(hf.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        attn_implementation="sdpa")).eval()
    x = torch.arange(34)[None]
    def logits():
        pre = model(x[:, :-1], use_cache=True)
        dec = model(x[:, -1:], past_key_values=pre.past_key_values)
        return pre.logits, dec.logits
    with torch.inference_mode():
        expected = logits()
        enable(model, chunk=4, window_chunks=1, sel_k=1, dense_prefill=True, dense_decode_until=34)
        model.model.layers[0].self_attn._kvsel_sum = {"Tk": 33}
        for a, b in zip(expected, logits()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert not hasattr(model.model.layers[0].self_attn, "_kvsel_sum")
        disable(model)
    assert model.config._attn_implementation == "sdpa"


def test_certified_disk_screening(tmp_path):
    torch.manual_seed(5)
    length, dim = 4099, 8
    q = torch.eye(dim)[:4].view(1, 4, 1, dim)
    k = torch.randn(1, 2, length, dim) * .1
    v = torch.randn_like(k)
    for h, pos in enumerate((20, 130, 1900, 4098)):
        k[0, h // 2, pos, h] = 16
    sk = torch.zeros_like(k[:, :, :1])
    sv = torch.randn_like(sk)
    store = DiskPrefix(k, v, tmp_path / "v", 32, disk_keys=True, index=True)
    out = store.attend(q, sk, sv, 1., .01)
    keys, values = [torch.cat(pair, 2).repeat_interleave(2, 1) for pair in ((k, sk), (v, sv))]
    probability = (q @ keys.transpose(-1, -2)).softmax(-1)
    selected = store._screen(q.reshape(2, 2, dim), torch.zeros(2, 2, 1), 1., .01)
    kept = selected.repeat_interleave(32, -1)[:, :length]
    omitted = (probability[..., :length].reshape(2, 2, length) * ~kept[:, None]).sum(-1)
    assert (omitted <= .01).all()
    expected = (probability @ values).transpose(1, 2)
    assert (out - expected).abs().max() < .01 * (values.max() - values.min())
    assert 0 < store.key_bytes_read == store.bytes_read <= 4 * 32 * dim * 4


@pytest.mark.parametrize("disk_keys", [False, True])
def test_bfloat16_disk_roundtrip(tmp_path, disk_keys):
    torch.manual_seed(2)
    q = torch.randn(1, 4, 1, 16).bfloat16()
    k = torch.randn(1, 2, 67, 16).bfloat16()
    v = torch.randn_like(k)
    sk, sv = k[:, :, :2], v[:, :, :2]
    store = DiskPrefix(k, v, tmp_path / "v", 32, disk_keys=disk_keys)
    out = store.attend(q, sk, sv, .25, 0)
    keys, values = [torch.cat(pair, 2).repeat_interleave(2, 1).float() for pair in ((k, sk), (v, sv))]
    expected = (((q.float() @ keys.transpose(-1, -2)) * .25).softmax(-1) @ values).transpose(1, 2)
    torch.testing.assert_close(out.float(), expected, atol=.002, rtol=.004)
