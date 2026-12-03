"""Параллельный (обучающий) forward и инкрементальный инференс должны давать одни и те же логиты."""
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engram import EngramConfig, EngramLM, EngramState, EngramStore, hf_ckpt, step, generate
from engram.data import TokenFile, recall_batch


def check(mode, lag=1, backend="device", n_tok=8 * 16 + 5, split=(1, 7, 16, 3), reread=0,
          attn_impl="sdpa", mem_mode="latent", B=2, window_chunks=2):
    torch.manual_seed(0)
    cfg = EngramConfig(
        vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
        d_latent=32, d_sig=16, write_layer=2, top_k=3, route_lag=lag, mode=mode,
        reread_k=reread, attn_impl=attn_impl, mem_mode=mem_mode, window_chunks=window_chunks,
    )
    m = EngramLM(cfg).eval()
    x = torch.randint(0, 50, (B, n_tok))
    with torch.no_grad():
        ref, _ = m(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mem.npy") if backend == "disk" else None
            with EngramState(m, B, "cpu", backend, path, capacity_chunks=64) as st:
                outs, i, k = [], 0, 0
                while i < n_tok:  # кусками разной длины: префилл + шаги по одному
                    n = split[k % len(split)]
                    k += 1
                    outs.append(step(st, x[:, i:i + n]))
                    i += n
                inc = torch.cat(outs, 1)
    err = (inc - ref).abs().max().item()
    tol = 2e-2 if backend == "disk" else 1e-4  # disk хранит fp16
    assert err < tol, (mode, lag, backend, mem_mode, err)
    return err


def test_all():
    for mode in ("full", "local", "engram"):
        check(mode)
    check("engram", lag=2)
    check("engram", backend="disk")
    check("engram", backend="cpu")
    check("engram", reread=2)
    check("engram", reread=2, lag=2)
    check("engram", reread=3, backend="disk")


def test_memory_is_used():
    """Ответ должен зависеть от далёкого прошлого только через энграммы."""
    for mode, expect_change in (("local", False), ("engram", True)):
        torch.manual_seed(0)
        cfg = EngramConfig(
            vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
            d_latent=32, d_sig=16, write_layer=2, top_k=3, mode=mode,
        )
        m = EngramLM(cfg).eval()
        x = torch.randint(0, 50, (1, 16 * 6))
        y = x.clone()
        y[:, :5] = (y[:, :5] + 1) % 50  # меняем первые токены
        with torch.no_grad():
            a, _ = m(x)
            b, _ = m(y)
        changed = (a[:, -16:] - b[:, -16:]).abs().max().item() > 1e-6
        assert changed == expect_change, mode


def test_causal_non_leakage():
    """Изменение будущих токенов [t:] не должно менять логиты на позициях [:t]."""
    configs = [
        dict(mode="full"),
        dict(mode="local"),
        dict(mode="engram", reread_k=0),
        dict(mode="engram", reread_k=2),
        dict(mode="engram", attn_impl="flex", mem_mode="latent"),
        dict(mode="engram", attn_impl="flex", mem_mode="kv"),
        dict(mode="engram", attn_impl="flex", mem_mode="sel"),
        dict(mode="engram", attn_impl="flex", mem_mode="kvsel"),
    ]
    cut = 37
    for kw in configs:
        torch.manual_seed(1)
        cfg = EngramConfig(
            vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
            d_latent=32, d_sig=16, write_layer=2, top_k=3, **kw,
        )
        m = EngramLM(cfg).eval()
        x = torch.randint(0, 50, (2, 80))
        y = x.clone()
        y[:, cut:] = (y[:, cut:] + 1) % 50
        with torch.no_grad():
            a, _ = m(x)
            b, _ = m(y)
        err = (a[:, :cut] - b[:, :cut]).abs().max().item()
        assert err < 1e-5, (kw, err)


def test_kv_mode_batched_and_vram_accounting():
    check("engram", attn_impl="flex", mem_mode="kv", B=2, n_tok=64 + 5)
    check("engram", attn_impl="flex", mem_mode="kv", B=2, lag=2, window_chunks=3, n_tok=80)
    torch.manual_seed(0)
    cfg_kv = EngramConfig(
        vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
        d_latent=32, d_sig=16, write_layer=2, top_k=2, mode="engram",
        attn_impl="flex", mem_mode="kv",
    )
    m_kv = EngramLM(cfg_kv).eval()
    with EngramState(m_kv, 2, "cpu") as st:
        step(st, torch.randint(0, 50, (2, 16)))
        b1 = st.vram_state_bytes()
        step(st, torch.randint(0, 50, (2, 16)))
        b2 = st.vram_state_bytes()
        assert len(st.kvmem[2]) == 2
        assert b2 > b1

    cfg_full = EngramConfig(vocab_size=50, d_model=64, n_layer=2, n_head=4, write_layer=1, mode="full")
    m_full = EngramLM(cfg_full).eval()
    with EngramState(m_full, 1, "cpu") as st:
        step(st, torch.randint(0, 50, (1, 4)))
        assert st.vram_state_bytes() >= 2 * 2 * 1024 * 64 * 4  # 2 layers * (k, v) * cap(1024) * D * fp32


def test_sel_kvsel_no_nan_and_state_rejected():
    for mem_mode, sel_gate in (("sel", False), ("sel", True), ("kvsel", False)):
        torch.manual_seed(0)
        cfg = EngramConfig(
            vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
            d_latent=32, d_sig=16, write_layer=2, top_k=2, mode="engram",
            attn_impl="flex", mem_mode=mem_mode, sel_gate=sel_gate,
        )
        m = EngramLM(cfg).eval()
        for T in (5, 32, 69):
            x = torch.randint(0, 50, (2, T))
            with torch.no_grad():
                y, _ = m(x)
            assert torch.isfinite(y).all(), (mem_mode, sel_gate, T)
        with pytest.raises(NotImplementedError):
            EngramState(m, 1, "cpu")


def test_oracle_pad_and_router_bias_and_distill():
    torch.manual_seed(0)
    cfg = EngramConfig(
        vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
        d_latent=32, d_sig=16, write_layer=2, top_k=2, mode="engram",
        attn_impl="flex", mem_mode="kv", router_distill=0.1,
    )
    m = EngramLM(cfg).eval()
    x = torch.randint(0, 50, (2, 69))  # 5 chunks padded, T//C == 4
    m.oracle_sel = torch.zeros(1, 4, 4, dtype=torch.bool)
    m.oracle_sel[0, 2, 0] = True
    m.oracle_use_router_bias = True
    with torch.no_grad():
        y, _ = m(x)
    assert y.shape == (2, 69, 50) and torch.isfinite(y).all()
    assert m._route_logp is None and m._route_valid is None

    # _teacher_chunks padding mask check
    m.train()
    h = torch.randn(2, 5 * 16, 64)
    A = m._teacher_chunks(m.blocks[2], h, 5, T=69)
    assert torch.isfinite(A).all()
    assert torch.allclose(A[:, 2:].sum(-1), torch.ones(2, 3), atol=1e-5)


def test_sequence_length_edge_cases_and_generate():
    torch.manual_seed(0)
    cfg = EngramConfig(
        vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
        d_latent=32, d_sig=16, write_layer=2, top_k=2, mode="engram",
    )
    m = EngramLM(cfg).eval()
    x0 = torch.empty((2, 0), dtype=torch.long)
    y0, l0 = m(x0, targets=x0)
    assert y0.shape == (2, 0, 50) and l0.item() == 0.0
    with EngramState(m, 2, "cpu") as st:
        assert step(st, x0).shape == (2, 0, 50)
    with pytest.raises(ValueError):
        generate(m, x0, 2)

    for T in (1, 5, 16, 32, 37):
        check("engram", n_tok=T, split=(1, 3, 16))

    prompt = torch.randint(0, 50, (2, 20))
    out, st = generate(m, prompt, max_new=4, temperature=0.0)
    assert out.shape == (2, 4)
    st.close()
    out0, st0 = generate(m, prompt, max_new=0)
    assert out0.shape == (2, 0)
    st0.close()


def test_large_vocab_reread_and_bfloat16_store():
    torch.manual_seed(0)
    cfg = EngramConfig(
        vocab_size=70000, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
        d_latent=32, d_sig=16, write_layer=2, top_k=2, reread_k=2, mode="engram",
    )
    m = EngramLM(cfg).eval()
    # Explicitly include token IDs > 65535
    x = torch.randint(65536, 70000, (1, 16 * 4 + 3))
    with torch.no_grad():
        ref, _ = m(x)
        for backend in ("device", "cpu", "disk"):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "mem.npy") if backend == "disk" else None
                with EngramState(m, 1, "cpu", backend, path, capacity_chunks=16) as st:
                    assert st.store.id_dtype == np.uint32
                    inc = step(st, x)
                    tol = 2e-2 if backend == "disk" else 1e-4
                    assert (inc - ref).abs().max().item() < tol
                    expected_bytes = 1 * 4 * (2 * 32 * 4 + 16 * 4)  # fp32 lat + uint32 ids
                    assert st.store.stored_bytes() == expected_bytes

    # bfloat16 model preservation in EngramStore (cpu & disk)
    m_bf = EngramLM(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():
        ref_bf, _ = m_bf(x)
        for backend in ("cpu", "disk"):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "bf.npy") if backend == "disk" else None
                with EngramState(m_bf, 1, "cpu", backend, path, capacity_chunks=16) as st:
                    assert st.store.dtype == torch.bfloat16
                    inc_bf = step(st, x)
                    assert torch.isfinite(inc_bf).all()
                    assert (inc_bf.float() - ref_bf.float()).abs().max().item() < 2e-2

            # Values > 65504 (fp16 max) must survive without inf overflow in bf16 store
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "bf_range.npy") if backend == "disk" else None
                with EngramStore(1, 2, 4, 2, "cpu", backend=backend, path=path, dtype=torch.bfloat16) as store:
                    big = torch.full((1, 2, 4), 100000.0, dtype=torch.bfloat16)
                    store.append(big, torch.ones(1, 2))
                    got_lat, _ = store.fetch_async(torch.zeros((1, 1), dtype=torch.long)).result()
                    assert got_lat.dtype == torch.bfloat16
                    assert torch.isfinite(got_lat).all() and (got_lat == big).all()

    # Out-of-range token ID validation in EngramStore
    with EngramStore(1, 2, 8, 4, "cpu", chunk=4, vocab_size=100) as store:
        with pytest.raises(ValueError):
            store.append(torch.zeros(1, 2, 8), torch.zeros(1, 4), torch.tensor([[0, 1, 2, 100]]))


def test_config_and_data_validation():
    with pytest.raises(AssertionError):
        EngramConfig(d_latent=200, reread_k=1)  # 200 % (200 // 64 = 3) != 0
    with pytest.raises(AssertionError):
        EngramConfig(chunk=0)
    with pytest.raises(ValueError):
        recall_batch(1, 20, n_needles=4, min_gap=16)

    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "tok.bin")
        arr = np.array([10, 70000, 70001, 70002, 70003], dtype=np.uint32)
        arr.tofile(p)
        with TokenFile(p, dtype=np.uint32) as tf:
            xb, yb = tf.batch(2, 4, "cpu", gen=np.random.default_rng(0))
            assert xb.tolist() == [[10, 70000, 70001, 70002], [10, 70000, 70001, 70002]]
            assert yb.tolist() == [[70000, 70001, 70002, 70003], [70000, 70001, 70002, 70003]]


def test_hf_ckpt_transient_error_safety():
    deleted = []

    class FakeApi:
        token = "tok"

        def repo_exists(self, r):
            return True

        def delete_repo(self, r):
            deleted.append(r)

        def create_repo(self, r, private=True, exist_ok=True):
            pass

        def upload_file(self, **kw):
            pass

    def fake_dl_transient(repo, filename, **kw):
        raise RuntimeError("429 Too Many Requests")

    with tempfile.TemporaryDirectory() as out_dir:
        with open(os.path.join(out_dir, "state.pt"), "wb") as f:
            f.write(b"ckpt")
        with patch.object(hf_ckpt, "HfApi", FakeApi), patch.object(hf_ckpt, "hf_hub_download", fake_dl_transient):
            with pytest.raises(RuntimeError):
                hf_ckpt.save("u/b", "run", out_dir, ("state.pt",), 10)
            assert deleted == []

        # Verify load propagates download failures
        def fake_dl_meta_ok(repo, filename, local_dir=None, token=None):
            if filename == "meta.json":
                mp = os.path.join(out_dir, "_tmp_meta.json")
                with open(mp, "w", encoding="utf-8") as mf:
                    mf.write('{"it": 7}')
                return mp
            raise RuntimeError("network drop")

        with patch.object(hf_ckpt, "HfApi", FakeApi), patch.object(hf_ckpt, "hf_hub_download", fake_dl_meta_ok):
            with pytest.raises(RuntimeError):
                hf_ckpt.load("u/b", "run", out_dir, ("state.pt",))

        # Verify save does not leave meta.json in out_dir
        from huggingface_hub.errors import EntryNotFoundError

        def fake_dl_missing(repo, filename, **kw):
            raise EntryNotFoundError("missing")

        with patch.object(hf_ckpt, "HfApi", FakeApi), patch.object(hf_ckpt, "hf_hub_download", fake_dl_missing):
            hf_ckpt.save("u/b", "run", out_dir, ("state.pt",), 10)
            assert not os.path.exists(os.path.join(out_dir, "meta.json"))


if __name__ == "__main__":
    test_all()
    test_memory_is_used()
    print("OK")
