"""
Пошаговое декодирование с кэшем K/V в памяти CPU (pinned): сколько стоит чтение кэша на токен.
  full   — весь K/V слоя копируется на GPU (как OffloadedCache) и полное внимание;
  sparse — на GPU постоянно живут только сводки чанков (Quest max/min), sink и окно; выбранные чанки (per-head top-k)
           собираются на CPU (index_select по чанкам, раскладка [KV, nC, C, dh]) и копируются на GPU.
Форма слоя — как у Bonsai-4B / Qwen3-4B (8 KV-голов, 32 головы, dh 128), 36 слоёв. Время — на один токен по всем слоям.

  python kv_offload_bench.py --ctx 32768 131072 --sel_k 64 128
"""
import argparse, json, time
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[32768, 131072]); ap.add_argument("--sel_k", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--layers", type=int, default=36); ap.add_argument("--kv", type=int, default=8); ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--dh", type=int, default=128); ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--steps", type=int, default=5); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--share", choices=["head", "group"], default="head", help="group: один выбор на KV-группу (в rep раз меньше копий)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev, C, KV, H, dh = "cuda", a.chunk, a.kv, a.heads, a.dh
    rep = H // KV
    for T in a.ctx:
        nC = T // C
        # один слой на CPU, переиспользуется для всех слоёв (время не зависит от содержимого); раскладка по чанкам
        k = torch.randn(KV, nC, C, dh, dtype=torch.bfloat16).pin_memory()
        v = torch.randn(KV, nC, C, dh, dtype=torch.bfloat16).pin_memory()
        kmax = k.float().amax(2).to(dev); kmin = k.float().amin(2).to(dev)              # сводки — на GPU
        win = k[:, -a.window:].reshape(KV, -1, dh).to(dev), v[:, -a.window:].reshape(KV, -1, dh).to(dev)
        q = torch.randn(H, dh, device=dev)
        bufk = torch.empty(KV, T, dh, dtype=torch.bfloat16, device=dev); bufv = torch.empty_like(bufk)

        def full():
            for _ in range(a.layers):
                bufk.copy_(k.view(KV, T, dh), non_blocking=True); bufv.copy_(v.view(KV, T, dh), non_blocking=True)
                F.scaled_dot_product_attention(q.bfloat16().view(1, H, 1, dh), bufk.repeat_interleave(rep, 0)[None], bufv.repeat_interleave(rep, 0)[None])
            torch.cuda.synchronize()

        def sparse(K):
            hg = torch.arange(H, device=dev) // rep
            grp = a.share == "head"
            stk = torch.empty((H if grp else KV) * K, C, dh, dtype=torch.bfloat16).pin_memory(); stv = torch.empty_like(stk)
            def run():
                for _ in range(a.layers):
                    qq = q.view(KV, rep, dh)
                    g = torch.einsum("grd,gnd->grn", qq.clamp_min(0), kmax) + torch.einsum("grd,gnd->grn", qq.clamp_max(0), kmin)
                    g = g.reshape(H, nC) if grp else g.sum(1)                            # [H,nC] или [KV,nC]
                    g[:, -a.window:] = float("-inf")
                    idx = g.topk(K, -1).indices                                          # [H|KV, K]
                    flat = ((hg if grp else torch.arange(KV, device=dev))[:, None] * nC + idx).reshape(-1).cpu()
                    torch.index_select(k.view(KV * nC, C, dh), 0, flat, out=stk)          # сбор на CPU
                    torch.index_select(v.view(KV * nC, C, dh), 0, flat, out=stv)
                    ks = stk.to(dev, non_blocking=True); vs = stv.to(dev, non_blocking=True)
                    if not grp:
                        ks, vs = ks.view(KV, 1, K * C, dh).expand(KV, rep, K * C, dh), vs.view(KV, 1, K * C, dh).expand(KV, rep, K * C, dh)
                    ks, vs = ks.reshape(H, K * C, dh), vs.reshape(H, K * C, dh)
                    kw = torch.cat([win[0].repeat_interleave(rep, 0), ks], 1); vw = torch.cat([win[1].repeat_interleave(rep, 0), vs], 1)
                    F.scaled_dot_product_attention(q.bfloat16().view(1, H, 1, dh), kw[None], vw[None])
                torch.cuda.synchronize()
            return run

        runs = [("full", full)] + [(f"sparse_k{K}", sparse(K)) for K in a.sel_k]
        for name, fn in runs:
            fn()
            t = time.time()
            for _ in range(a.steps):
                fn()
            ms = (time.time() - t) / a.steps * 1000
            mb = (2 * T * KV * dh * 2 if name == "full" else 2 * (H if a.share == "head" else KV) * int(name[8:]) * C * dh * 2) * a.layers / 2**20
            print(json.dumps(dict(ctx=T, v=name, ms_per_token=round(ms, 1), mb_moved_per_token=round(mb))), flush=True)
        del k, v


if __name__ == "__main__":
    main()
