"""Параллельный (обучающий) forward и инкрементальный инференс должны давать одни и те же логиты."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from engram import EngramConfig, EngramLM, EngramState, step


def check(mode, lag=1, backend="device", n_tok=8 * 16 + 5, split=(1, 7, 16, 3), reread=0):
    torch.manual_seed(0)
    cfg = EngramConfig(vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
                       d_latent=32, d_sig=16, write_layer=2, top_k=3, route_lag=lag, mode=mode,
                       reread_k=reread)
    m = EngramLM(cfg).eval()
    x = torch.randint(0, 50, (2, n_tok))
    ref, _ = m(x)
    path = os.path.join(tempfile.mkdtemp(), "mem.npy") if backend == "disk" else None
    st = EngramState(m, 2, "cpu", backend, path, capacity_chunks=64)
    outs, i, k = [], 0, 0
    while i < n_tok:  # кусками разной длины: префилл + шаги по одному
        n = split[k % len(split)]; k += 1
        outs.append(step(st, x[:, i:i + n])); i += n
    inc = torch.cat(outs, 1)
    err = (inc - ref).abs().max().item()
    tol = 2e-2 if backend == "disk" else 1e-4  # disk хранит fp16
    assert err < tol, (mode, lag, backend, err)
    return err


def test_all():
    for mode in ("full", "local", "engram"):
        print(mode, check(mode))
    print("engram lag2", check("engram", lag=2))
    print("engram disk", check("engram", backend="disk"))
    print("engram cpu", check("engram", backend="cpu"))
    print("reread", check("engram", reread=2))
    print("reread lag2", check("engram", reread=2, lag=2))
    print("reread disk", check("engram", reread=3, backend="disk"))


def test_memory_is_used():
    """Ответ должен зависеть от далёкого прошлого только через энграммы."""
    torch.manual_seed(0)
    cfg = EngramConfig(vocab_size=50, d_model=64, n_layer=4, n_head=4, chunk=16, slots=2,
                       d_latent=32, d_sig=16, write_layer=2, top_k=3)
    for mode, expect_change in (("local", False), ("engram", True)):
        cfg.mode = mode
        m = EngramLM(cfg).eval()
        x = torch.randint(0, 50, (1, 16 * 6))
        y = x.clone(); y[:, :5] = (y[:, :5] + 1) % 50  # меняем первые токены
        a, _ = m(x); b, _ = m(y)
        changed = (a[:, -16:] - b[:, -16:]).abs().max().item() > 1e-6
        assert changed == expect_change, mode


if __name__ == "__main__":
    test_all(); test_memory_is_used(); print("OK")
