"""Сконвертированная Qwen-Engram: параллельный forward == пошаговый инференс (случайные веса, fp32)."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from engram.qwen import QwenEngram, QwenEngramConfig, QwenEngramState, qwen_step


def check(backend="device", reread=2, split=(1, 7, 16, 3, 40), route_every=0, B=2):
    torch.manual_seed(0)
    c = QwenEngramConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, chunk=16, sinks=2, slots=2,
                         write_layer=2, top_k=3, reread_k=reread, d_sig=8, route_every=route_every)
    m = QwenEngram(c).eval()
    for p in m.parameters():  # оживить веса (иначе почти нули у адаптеров/запросов)
        if p.dim() > 1 and p.shape[0] != p.shape[1]:
            torch.nn.init.normal_(p, std=0.1)
    T = 16 * 7
    x = torch.randint(0, 300, (B, T))
    with torch.no_grad():
        ref = m(x)
    path = os.path.join(tempfile.mkdtemp(), "mem") if backend == "disk" else None
    st = QwenEngramState(m, B, "cpu", backend, path, capacity=64, rr_cache=2)
    outs, i, k = [], 0, 0
    while i < T:
        n = split[k % len(split)]; k += 1
        outs.append(qwen_step(st, x[:, i:i + n])); i += n
    err = (torch.cat(outs, 1) - ref).abs().max().item()
    tol = 2e-2 if backend == "disk" else 1e-4
    assert err < tol, (backend, reread, err)
    return err


def test_qwen_consistency():
    print("device reread2", check())
    print("device no-reread", check(reread=0))
    print("disk reread2", check("disk"))
    print("route_every=4", check(route_every=4))
    print("route_every=4, B=1 (LRU)", check(route_every=4, B=1))
    print("route_every=8, disk", check("disk", route_every=8))


if __name__ == "__main__":
    test_qwen_consistency(); print("OK")
