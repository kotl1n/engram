"""
Обучение выбора чанков kvsel для замороженной модели HF (веса модели не меняются).

У каждого слоя полного внимания и KV-головы — m обучаемых векторов P: представители чанка r_j = Σ softmax(k·P_j) k
(attention-pooling по ключам чанка), оценка чанка для головы — logsumexp_j(q·r_j)·scale·exp(t). Цель — настоящая
масса полного внимания головы на кандидатные чанки (вне окна и sink), loss — кросс-энтропия к этому распределению.
Диагностика — recall@K: какую долю массы кандидатов покрывают K выбранных чанков (pool / mean / quest / оракул).

  python hf_selector_train.py --model prism-ml/Ternary-Bonsai-4B-unpacked --ctx 16384 --steps 300 --out pool.pt
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F

from engram.hf_kvsel import pool_reps, pool_score

NAME = "engram_collect"
ST = {}


def collect_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    a = ST["args"]
    C, W, S, K, nq = a.chunk, a.window, 1, a.sel_k, a.nq
    B, H, T, dh = query.shape
    KV = key.shape[1]; rep = H // KV
    scale = scaling if scaling is not None else dh ** -0.5
    nC = T // C
    li = str(module.layer_idx)
    qi = ST["qi"]                                                                     # [nq] позиции запросов
    with torch.no_grad():
        q = query[:, :, qi].float()                                                   # [B,H,nq,dh]
        k = key.float()
        kr = k.repeat_interleave(rep, 1)
        lg = torch.einsum("bhqd,bhkd->bhqk", q, kr) * scale
        lg = lg.masked_fill(torch.arange(T, device=q.device)[None, :] > qi[:, None], float("-inf"))
        mass = lg.softmax(-1)[..., :nC * C].view(B, H, nq, nC, C).sum(-1)               # [B,H,nq,nC]
        n = torch.arange(nC, device=q.device)
        cand = (n[None, :] <= (qi // C)[:, None] - W) & (n[None, :] >= S)               # [nq,nC]
        tgt = mass * cand
        tot = tgt.sum(-1, keepdim=True)
        tgt = tgt / tot.clamp_min(1e-9)
        kch = k[:, :, :nC * C].view(B, KV, nC, C, dh)
        qq = q.view(B, KV, rep, nq, dh)

        def recall(g):                                                                 # g [B,H,nq,nC]
            idx = g.masked_fill(~cand, float("-inf")).topk(K, -1).indices
            return (tgt.gather(-1, idx).sum(-1)).mean().item()
        if ST["diag"]:
            d = ST["rec"].setdefault(li, {})
            kc, kmax, kmin = kch.mean(3), kch.amax(3), kch.amin(3)
            d.setdefault("mean", []).append(recall(torch.einsum("bgrtd,bgnd->bgrtn", qq, kc).reshape(B, H, nq, nC)))
            d.setdefault("quest", []).append(recall((torch.einsum("bgrtd,bgnd->bgrtn", qq.clamp_min(0), kmax)
                                                     + torch.einsum("bgrtd,bgnd->bgrtn", qq.clamp_max(0), kmin)).reshape(B, H, nq, nC)))
            d.setdefault("oracle", []).append(recall(tgt))
    P = ST["pool"][li]
    with torch.enable_grad():
        reps = pool_reps(kch, P["P"])
        g = (pool_score(qq, reps, scale) * P["t"].exp()).reshape(B, H, nq, nC)
        lp = g.masked_fill(~cand, float("-inf")).log_softmax(-1)
        loss = -(tgt * lp.masked_fill(~cand, 0)).sum(-1)
        w = (tot[..., 0] > 1e-3).float()                                              # только запросы с заметной массой вне окна
        ST["loss"].append((loss * w).sum() / w.sum().clamp_min(1))
    if ST["diag"]:
        ST["rec"][li].setdefault("pool", []).append(recall(g.detach()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--chunk", type=int, default=64); ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--sel_k", type=int, default=32); ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--nq", type=int, default=256); ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-2); ap.add_argument("--diag_every", type=int, default=50)
    ap.add_argument("--hay_dir", default="/root/w", help="кэш книг PG19 train (оценка — на validation)"); ap.add_argument("--out", default="pool.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ruler_frac", type=float, default=0.0, help="доля шагов на задачах поиска (запросы — позиции ответа)")
    ap.add_argument("--init", help="продолжить с файла pool")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AttentionInterface
    path = a.model if os.path.isdir(a.model) else snapshot_download(a.model)
    from bench_offload import load                                              # YaRN beyond the native length, no math SDPA
    m = load(path, a.ctx)
    for p_ in m.parameters():
        p_.requires_grad_(False)
    AttentionInterface.register(NAME, collect_attention)
    layers = [mod for mod in m.modules() if hasattr(mod, "layer_idx") and hasattr(mod, "k_proj")]
    cfg = m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config
    KV, H = cfg.num_key_value_heads, cfg.num_attention_heads
    dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    torch.manual_seed(a.seed)
    pool = {str(l.layer_idx): dict(P=torch.randn(KV, a.m, dh, device="cuda").requires_grad_(),
                                   t=torch.zeros(KV, H // KV, 1, 1, device="cuda").requires_grad_()) for l in layers}
    for mod in m.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = NAME
    m.config._attn_implementation = NAME
    if a.init:
        for k, d in torch.load(a.init).items():
            for kk, vv in d.items():
                pool[k][kk].data.copy_(vv)
    params = [v for d in pool.values() for v in d.values()]
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 20) * (0.1 + 0.9 * (1 - s / a.steps)))
    from tokenizers import Tokenizer
    from hf_kvsel_eval import haystack
    data = haystack(Tokenizer.from_file(os.path.join(path, "tokenizer.json")), 6_000_000, a.hay_dir, split="train")
    cut = int(len(data) * 0.9)          # обучение — [0, cut), диагностика — [cut, end); оценка — PG19 validation
    if a.ruler_frac:
        import ruler_eval
        tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        tasks = ["passkey", "niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt"]
        rb = ruler_eval.Builder(tok, data[:cut], g_r := np.random.default_rng(a.seed + 2))
    g = np.random.default_rng(a.seed + 1)
    ST.update(args=a, pool=pool)
    lo = a.window * a.chunk + a.chunk
    t0 = time.time()
    step, upd = 0, 0
    while upd < a.steps:          # ровно --steps обновлений; диагностика — сверх них
        diag = step % a.diag_every == 0
        step += 1
        ST.update(loss=[], rec={}, diag=diag)
        ST["qi"] = torch.from_numpy(np.sort(g.choice(np.arange(lo, a.ctx), a.nq, replace=False))).cuda()
        st = g.integers(0, cut - a.ctx)
        x = torch.tensor(data[st:st + a.ctx].astype(np.int64), device="cuda")[None]
        if not diag and a.ruler_frac and g.random() < a.ruler_frac:      # задача поиска: запросы — токены ответа и перед ним
            seq, a0, spans, _ = ruler_eval.task(tasks[g.integers(len(tasks))], rb, a.ctx, g_r)
            seq = seq[:a.ctx]
            n = len(seq)
            ans = np.arange(max(a0 - 1, lo), min(a0 + spans[-1][1], n) - 1)       # токены, предсказывающие ответ
            rest = np.setdiff1d(np.arange(lo, n), ans)
            qi = np.concatenate([ans[:a.nq], g.choice(rest, max(0, a.nq - len(ans)), replace=False)])
            ST["qi"] = torch.from_numpy(np.sort(qi)).cuda()
            x = torch.tensor(np.concatenate([seq, np.zeros(a.ctx - n, np.int64)]).astype(np.int64), device="cuda")[None]
        if diag:      # диагностика — на отложенной части (последние 10% корпуса), без шага оптимизатора
            st = cut + g.integers(0, len(data) - cut - a.ctx)
            x = torch.tensor(data[st:st + a.ctx].astype(np.int64), device="cuda")[None]
        with torch.no_grad():
            m.model(x)
        loss = torch.stack(ST["loss"]).mean()
        if diag:
            r = {k: round(float(np.mean([np.mean(d[k]) for d in ST["rec"].values()])), 4) for k in ("mean", "quest", "pool", "oracle")}
            print(json.dumps(dict(step=upd, loss=round(loss.item(), 4), recall=r, sec=round(time.time() - t0))), flush=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        upd += 1
        if upd % 10 == 1:
            print(json.dumps(dict(step=upd, loss=round(loss.item(), 4), sec=round(time.time() - t0))), flush=True)
    torch.save({k: {kk: vv.detach().cpu() for kk, vv in d.items()} for k, d in pool.items()}, a.out)
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
