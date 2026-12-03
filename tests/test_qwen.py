"""Сконвертированная Qwen-Engram: параллельный forward == пошаговый инференс и регрессионные тесты."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
import torch
from safetensors.torch import save_file
from engram.qwen import (
    KVChunkStore, QwenEngram, QwenEngramConfig, QwenEngramState, QwenEngramStore, qwen_generate, qwen_step
)


def check(backend="device", reread=2, split=(1, 7, 16, 3, 40), route_every=0, B=2,
          window_chunks=2, tie=True, joint=False, dtype=torch.float32):
    torch.manual_seed(0)
    c = QwenEngramConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, chunk=16, sinks=2, slots=2,
                         write_layer=2, top_k=3, reread_k=reread, d_sig=8, route_every=route_every,
                         window_chunks=window_chunks, tie_word_embeddings=tie)
    m = QwenEngram(c).to(dtype).eval()
    for p in m.parameters():  # оживить веса (иначе почти нули у адаптеров/запросов)
        if p.dim() > 1 and p.shape[0] != p.shape[1]:
            torch.nn.init.normal_(p, std=0.1)
    if dtype == torch.bfloat16:
        m.writer.float(); m.router.float(); m.adapters.float()
    T = 16 * 7
    x = torch.randint(0, 300, (B, T))
    m.joint_reread = joint
    with torch.no_grad():
        ref = m(x)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "mem") if backend == "disk" else None
        with QwenEngramState(m, B, "cpu", backend, path, capacity=64, rr_cache=2) as st:
            st.joint = joint
            outs, i, k = [], 0, 0
            while i < T:
                n = split[k % len(split)]; k += 1
                outs.append(qwen_step(st, x[:, i:i + n])); i += n
            err = (torch.cat(outs, 1) - ref).abs().max().item()
    # QwenEngramStore хранит z в bfloat16 (2 байта/эл.), поэтому на fp32-модели допуск включает квантизацию z
    tol = 5e-2 if dtype == torch.bfloat16 else 5e-3
    assert err < tol, (backend, reread, window_chunks, tie, joint, dtype, err)
    return err


def test_qwen_consistency():
    print("device reread2", check())
    print("device no-reread", check(reread=0))
    print("disk reread2", check("disk"))
    print("route_every=4", check(route_every=4))
    print("route_every=4, B=1 (LRU)", check(route_every=4, B=1))
    print("route_every=8, disk", check("disk", route_every=8))


def test_window_chunks_and_untied_lm_head():
    print("window_chunks=4", check(window_chunks=4))
    print("window_chunks=4, route_every=8", check(window_chunks=4, route_every=8))
    print("untied lm_head", check(tie=False, window_chunks=2))
    print("untied lm_head, window_chunks=4", check(tie=False, window_chunks=4))

    # project(return_hidden=True) == forward(return_hidden=False) без двойного RMSNorm
    torch.manual_seed(1)
    c = QwenEngramConfig(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, chunk=8, sinks=2, slots=2,
                         write_layer=1, top_k=2, reread_k=1, d_sig=8, tie_word_embeddings=False)
    m = QwenEngram(c).eval()
    torch.nn.init.normal_(m.lm_head.weight, std=0.1)
    x = torch.randint(0, 120, (1, 24))
    with torch.no_grad():
        logits_full = m(x)
        hid = m(x, return_hidden=True)
        logits_proj = m.project(hid)
        assert (logits_full - logits_proj).abs().max().item() < 1e-5
        assert (m.forward_plain(x)[0] - m.project(m.forward_plain(x, return_hidden=True)[0])).abs().max().item() < 1e-5


def test_bfloat16_store_preserves_large_values():
    c = QwenEngramConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                         num_attention_heads=2, num_key_value_heads=1, chunk=8, sinks=2, slots=2,
                         write_layer=1, top_k=2, reread_k=0, d_sig=4)
    val = torch.tensor([[[[100000.0] * 16, [-80000.0] * 16]]], dtype=torch.bfloat16)  # > float16 max 65504
    sig = torch.zeros(1, 4)
    ids = torch.zeros(1, 8, dtype=torch.int32)
    idx = torch.zeros(1, 1, dtype=torch.int64)
    with tempfile.TemporaryDirectory() as tmpdir:
        for backend in ("device", "disk"):
            path = os.path.join(tmpdir, "st") if backend == "disk" else None
            st = QwenEngramStore(1, c, "cpu", backend=backend, path=path, capacity=4)
            try:
                st.append(val.squeeze(1), sig, ids)
                got = st.get_z(idx)
                assert got.dtype == torch.bfloat16
                assert torch.isfinite(got).all()
                assert torch.equal(got, val)
            finally:
                st.close()


def test_save_and_load_engram_validation():
    c = QwenEngramConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, chunk=8, sinks=2, slots=2,
                         write_layer=2, top_k=2, reread_k=0, d_sig=8)
    m = QwenEngram(c)
    with tempfile.TemporaryDirectory() as tmpdir:
        m.save_engram(tmpdir)
        m2 = QwenEngram(c)
        m2.load_engram(tmpdir)

        # Проверка несовместимости конфигурации
        c_bad = QwenEngramConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                                 num_attention_heads=4, num_key_value_heads=2, chunk=16, sinks=2, slots=2,
                                 write_layer=2, top_k=2, reread_k=0, d_sig=8)
        m_bad = QwenEngram(c_bad)
        with pytest.raises(ValueError):
            m_bad.load_engram(tmpdir)

        # Проверка отсутствующего обучаемого ключа
        pt_path = os.path.join(tmpdir, "engram_adapter.pt")
        ck = torch.load(pt_path, map_location="cpu", weights_only=True)
        ck["state"].pop("adapters.2.weight")
        torch.save(ck, pt_path)
        with pytest.raises(AssertionError):
            m2.load_engram(tmpdir)


def test_kv_chunk_store_cross_platform():
    c = QwenEngramConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, chunk=8, sinks=2, slots=2,
                         write_layer=2, top_k=2, reread_k=1, d_sig=8)
    Lu = c.num_hidden_layers - c.write_layer
    kvs0 = [(torch.randn(1, c.num_key_value_heads, c.chunk, c.head_dim, dtype=torch.bfloat16),
             torch.randn(1, c.num_key_value_heads, c.chunk, c.head_dim, dtype=torch.bfloat16)) for _ in range(Lu)]
    kvs1 = [(torch.randn(1, c.num_key_value_heads, c.chunk, c.head_dim, dtype=torch.bfloat16),
             torch.randn(1, c.num_key_value_heads, c.chunk, c.head_dim, dtype=torch.bfloat16)) for _ in range(Lu)]
    with tempfile.TemporaryDirectory() as tmpdir:
        for where in ("ram", "disk"):
            p = os.path.join(tmpdir, "kv.bin") if where == "disk" else None
            with KVChunkStore(c, where=where, path=p, cold=(where == "disk")) as kv:
                kv.append(kvs0)
                kv.append(kvs1)
                got0 = kv.get(0, "cpu")
                got1 = kv.get(1, "cpu")
                for l in range(Lu):
                    assert torch.equal(got0[l, 0], kvs0[l][0][0])
                    assert torch.equal(got0[l, 1], kvs0[l][1][0])
                    assert torch.equal(got1[l, 0], kvs1[l][0][0])
                    assert torch.equal(got1[l, 1], kvs1[l][1][0])


def test_config_route_every_validation():
    with pytest.raises(AssertionError):
        QwenEngramConfig(chunk=16, route_every=6)
    with pytest.raises(AssertionError):
        QwenEngramConfig(window_chunks=1)


def test_reread_joint_and_qwen_generate_smoke():
    print("reread_joint", check(B=1, reread=2, joint=True, route_every=8))
    torch.manual_seed(0)
    c = QwenEngramConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, chunk=8, sinks=2, slots=2,
                         write_layer=1, top_k=2, reread_k=1, d_sig=8, window_chunks=2)
    m = QwenEngram(c).to(torch.bfloat16).eval()
    m.writer.float(); m.router.float(); m.adapters.float()
    prompt = torch.randint(0, 64, (1, 18))
    with QwenEngramState(m, 1, "cpu", capacity=16) as st:
        st.compact = True
        out = qwen_generate(m, st, prompt, max_new=6, temperature=0.0, eos=63)
        assert out.shape[0] == 1 and 1 <= out.shape[1] <= 6


def test_from_pretrained_sharded_and_qknorm():
    c = QwenEngramConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         attention_bias=False, qk_norm=True, tie_word_embeddings=True,
                         chunk=8, sinks=2, slots=2, write_layer=1, top_k=2, reread_k=0, d_sig=4)
    src = QwenEngram(c).to(torch.bfloat16)
    sd = {("model." + k if k in ("embed_tokens.weight", "norm.weight") or k.startswith("layers.") else k): v
          for k, v in src.state_dict().items() if not k.startswith(("writer.", "router.", "adapters."))}
    # Превращаем имена Layer обратно в HF формат + добавляем лишний lm_head.weight для tied-теста
    hf_sd = {}
    for k, v in sd.items():
        k2 = k
        for p in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            k2 = k2.replace(f".{p}.", f".self_attn.{p}.")
        for p in ("gate_proj", "up_proj", "down_proj"):
            k2 = k2.replace(f".{p}.", f".mlp.{p}.")
        hf_sd[k2] = v
    hf_sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone()
    keys = list(hf_sd.keys())
    mid = len(keys) // 2
    s1 = {k: hf_sd[k] for k in keys[:mid]}
    s2 = {k: hf_sd[k] for k in keys[mid:]}
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "config.json"), "w") as f:
            json.dump({
                "model_type": "qwen3",
                "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
                "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 8, "rms_norm_eps": 1e-6, "rope_theta": 1e6,
                "tie_word_embeddings": True, "attention_bias": False, "qk_norm": True,
            }, f)
        save_file(s1, os.path.join(tmpdir, "model-00001-of-00002.safetensors"))
        save_file(s2, os.path.join(tmpdir, "model-00002-of-00002.safetensors"))
        wmap = {k: ("model-00001-of-00002.safetensors" if k in s1 else "model-00002-of-00002.safetensors") for k in keys}
        with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": wmap}, f)
        loaded = QwenEngram.from_pretrained(tmpdir, dtype=torch.bfloat16, chunk=8, sinks=2, slots=2,
                                            write_layer=1, top_k=2, reread_k=0, d_sig=4)
        assert loaded.c.qk_norm and not loaded.c.attention_bias
        assert loaded.layers[0].q_norm is not None
        assert all(not p.requires_grad for p in loaded.base_parameters())
        assert all(p.requires_grad for p in loaded.new_parameters())


def test_mem_bias_renorm_backward_no_nan():
    torch.manual_seed(0)
    c = QwenEngramConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, chunk=8, sinks=2, slots=2,
                         write_layer=1, top_k=2, reread_k=0, d_sig=8, mem_bias="renorm")
    m = QwenEngram(c).train()
    for p in m.base_parameters():
        p.requires_grad_(False)
    x = torch.randint(0, 64, (1, 32))
    out = m(x)
    out.sum().backward()
    for p in m.new_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


if __name__ == "__main__":
    test_qwen_consistency(); test_window_chunks_and_untied_lm_head()
    test_bfloat16_store_preserves_large_values(); test_save_and_load_engram_validation()
    test_kv_chunk_store_cross_platform(); test_config_route_every_validation()
    test_reread_joint_and_qwen_generate_smoke(); test_from_pretrained_sharded_and_qknorm()
    test_mem_bias_renorm_backward_no_nan()
    print("OK")
