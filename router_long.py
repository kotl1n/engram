"""
Обучение роутера на длинных текстах с прямой разметкой (supervised).

В книжный текст длиной L вставляются K иголок «магическое число для KEY» (похожие друг на друга —
каждая служит отвлекающей для остальных). Для каждой иголки берётся вопрос о ней; запрос роутера —
скрытое состояние слоя W на последних токенах вопроса (как при генерации в режиме token). Цель —
чанк с иголкой среди всех чанков вне окна (тысячи кандидатов на длинном тексте). Обучаются только
writer и роутер; база и адаптеры заморожены.

Скрытые состояния нижних W слоёв считаются блочно с тем же точным окном, что на инференсе
(window_chunks чанков + sinks), поэтому сигнатуры совпадают с теми, что строит qwen_step.

  python router_long.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_train.bin \
      --lengths 16384 32768 65536 --steps 1500 --out runs/lin_engram_rl
"""
import argparse, json, math, os, time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

from convert_hf import load, ENGRAM_KEYS
from engram.qwen import rope_cs, rot, gqa
from ruler_eval import WORDS


def lower_hidden(m, ids, w, R=0):
    """Скрытые состояния после нижних W слоёв, окно: w последних чанков + sinks. ids [1,T], T кратно C.
    Sinks вне окна стоят, как при уплотнении позиций в qwen_step: сразу перед R перечитанными чанками,
    которые стоят перед окном (R = число перечитываемых чанков)."""
    c = m.c
    C, S, Wl = c.chunk, c.sinks, c.write_layer
    T = ids.shape[1]
    nC = T // C
    H, KV, dh = c.num_attention_heads, c.num_key_value_heads, c.head_dim
    rep = H // KV
    pos = torch.arange(T, device=ids.device)
    cos, sin = rope_cs(pos, dh, c.rope_theta, m.embed_tokens.weight.dtype)
    x = m.embed_tokens(ids)
    j = torch.arange(nC, device=ids.device)
    # ключи для чанка j: чанки j-w+1..j (по C) + sinks; маска по абсолютным позициям
    win = (j[:, None] - (w - 1) + torch.arange(w, device=ids.device)[None])          # [nC, w]
    kpos = (win[..., None] * C + torch.arange(C, device=ids.device)).reshape(nC, w * C)  # [nC, wC]
    valid = (kpos >= 0)
    qpos = (j[:, None] * C + torch.arange(C, device=ids.device)[None])              # [nC, C]
    kp = kpos.clamp_min(0)
    sink_vis = (j >= w)[:, None].expand(nC, S)                                        # sinks вне окна
    mask = torch.cat([sink_vis[:, None, :].expand(nC, C, S),
                      valid[:, None, :] & (kpos[:, None, :] <= qpos[:, :, None])], -1)  # [nC, C, S+wC]
    bias = torch.zeros(mask.shape, device=ids.device, dtype=x.dtype).masked_fill(~mask, float("-inf"))
    for l in range(Wl):
        layer = m.layers[l]
        q, k, v = layer.qkv(layer.input_layernorm(x))                                 # [1,H|KV,T,dh]
        q, k = rot(q, cos, sin), rot(k, cos, sin)
        ks = k[0][:, :S][None].expand(nC, -1, -1, -1)                                 # [nC,KV,S,dh] (позиции 0..S-1)
        delta = ((j - w + 1) * C - R * C - S).clamp_min(0)                             # сдвиг sinks к окну
        dc, ds_ = rope_cs(delta[:, None].expand(nC, S), dh, c.rope_theta, k.dtype)
        ks = torch.where((j >= w)[:, None, None, None], rot(ks, dc[:, None], ds_[:, None]), ks)
        qq = q[0].view(H, nC, C, dh).transpose(0, 1)                                  # [nC,H,C,dh]
        ys = []
        for b0 in range(0, nC, 128):                                                   # частями: память на 128k+
            sl = slice(b0, b0 + 128)
            kk = torch.cat([ks[sl], k[0][:, kp[sl]].permute(1, 0, 2, 3)], 2)           # [n,KV,S+wC,dh]
            vv = torch.cat([v[0][:, :S][None].expand(kk.shape[0], -1, -1, -1), v[0][:, kp[sl]].permute(1, 0, 2, 3)], 2)
            ys.append(F.scaled_dot_product_attention(qq[sl], gqa(kk, rep), gqa(vv, rep), attn_mask=bias[sl, None]))
        y = torch.cat(ys).transpose(1, 2).reshape(1, T, H * dh)
        x = x + layer.o_proj(y)
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return x


def make_example(tok, data, L, K, g, C):
    """Текст L токенов с K иголками; возвращает ids (без вопросов), позиции иголок, вопросы."""
    enc = lambda s: tok.encode(s).ids
    keys = list(g.choice(WORDS, K, replace=False))
    vals = [str(int(g.integers(1_000_000, 9_999_999))) for _ in keys]
    nts = [enc(f" One of the special magic numbers for {k} is: {v}. ") for k, v in zip(keys, vals)]
    n_fill = L - sum(map(len, nts))
    s0 = int(g.integers(0, len(data) - n_fill - 1))
    fill = data[s0:s0 + n_fill].astype(np.int64)
    cuts = np.sort(g.uniform(0.02, 0.95, K)) * n_fill
    hay, npos, last = [], [], 0
    for t, cp in zip(nts, cuts.astype(int)):
        hay.append(fill[last:cp]); npos.append((sum(map(len, hay)), len(t))); hay.append(np.array(t)); last = cp
    hay.append(fill[last:])
    hay = np.concatenate(hay)
    qs = [enc(f" What is the special magic number for {k} mentioned in the provided text? "
              f"The special magic number for {k} mentioned in the provided text is") for k in keys]
    ans = [enc(f" {v}") for v in vals]
    return hay, npos, qs, ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--lengths", type=int, nargs="+", default=[16384, 32768, 65536])
    ap.add_argument("--needles", type=int, default=10); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--window_chunks", type=int, default=32); ap.add_argument("--q_tokens", type=int, default=8)
    ap.add_argument("--answer_queries", type=int, default=1, help="учить и запросы с токенов ответа (teacher forcing)")
    ap.add_argument("--train_writer", action="store_true", help="учить и writer (сигнатуры), а не только роутер")
    ap.add_argument("--log_every", type=int, default=25); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    torch.manual_seed(a.seed)
    m = load(SimpleNamespace(model=a.model, adapter=a.adapter, device=a.device))
    c = m.c
    C, W = c.chunk, a.window_chunks
    for p in m.parameters():
        p.requires_grad_(False)
    params = list(m.router.parameters()) + (list(m.writer.parameters()) if a.train_writer else [])
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    g = np.random.default_rng(a.seed + 7)
    os.makedirs(a.out, exist_ok=True)
    src_cfg = json.load(open(os.path.join(a.adapter, "engram_config.json")))
    json.dump(src_cfg | {"router_from": "router_long", "window_chunks": W}, open(os.path.join(a.out, "engram_config.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    print(json.dumps(dict(params=sum(p.numel() for p in params), lengths=a.lengths, window_chunks=W)), flush=True)
    t0 = time.time()
    acc = {}
    for it in range(1, a.steps + 1):
        for gp in opt.param_groups:
            gp["lr"] = a.lr * min(1, it / a.warmup) * 0.5 * (1 + math.cos(math.pi * it / a.steps))
        L = int(a.lengths[int(g.integers(0, len(a.lengths)))])
        hay, npos, qs, ans = make_example(tok, data, L, a.needles, g, C)
        # текст + один вопрос в конце (вопросы к разным иголкам — батчем: общий префикс, разные хвосты)
        T0 = (len(hay) // C) * C                   # префикс, кратный чанку; хвост текста идёт вместе с вопросом
        base = hay[:T0]
        qmax = max(len(q) + len(an) for q, an in zip(qs, ans))
        tail = hay[T0:]
        with torch.no_grad():
            ids = torch.from_numpy(base).to(a.device)[None]
            h = lower_hidden(m, ids, W, c.reread_k)                                      # [1,T0,D]
            hc = h.view(1, T0 // C, C, -1)
            # запросы: для каждого вопроса — текст + вопрос, скрытые состояния последних q_tokens токенов.
            # Считаем нижние слои на последних w чанках + хвост + вопрос (тот же контекст, что видит инференс).
            # начало документа (чанк 0 с sink-токенами) + последние W чанков + хвост + вопрос
            ctx = base[max(C, T0 - W * C):]
            qh = []
            # запросы: последние q_tokens токенов вопроса + токены ответа (кроме последнего): на инференсе
            # в режиме token роутер выбирает память заново на каждом токене ответа
            nq = a.q_tokens + (min(map(len, ans)) - 1 if a.answer_queries else 0)
            for q, an in zip(qs, ans):
                qa = list(q) + (list(an[:-1]) if a.answer_queries else [])
                seq = np.concatenate([base[:C], ctx, tail, np.array(qa)])
                pad = (-len(seq)) % C
                seqp = np.concatenate([seq, np.zeros(pad, np.int64)])
                hq = lower_hidden(m, torch.from_numpy(seqp).to(a.device)[None], W, c.reread_k)[0, len(seq) - nq:len(seq)]
                qh.append(hq)
            qh = torch.stack(qh)                                                         # [K, qt, D]
        z = m.writer(hc) if a.train_writer else m.writer(hc).detach()
        sig = m.router.sig(z)[0]                                                         # [nC, ds]
        n_cand = T0 // C - W + 1 + (len(tail) + qmax) // C                               # чанки вне окна на момент вопроса
        n_cand = max(1, min(n_cand, T0 // C))
        qv = m.router.query(qh)                                                          # [K, qt, ds]
        logit = torch.einsum("kqd,nd->kqn", qv, sig[:n_cand]) * m.router.log_tau.exp().float()
        lp = torch.log_softmax(logit, -1)
        losses, hit1, hit8, hit8a, rank = [], [], [], [], []
        for i, (p, n) in enumerate(npos):
            tgt = sorted({p // C, (p + n - 1) // C})
            tgt = [t for t in tgt if t < n_cand]
            if not tgt:
                continue
            lpi = torch.logsumexp(lp[i][:, tgt], -1)                                     # [qt]
            losses.append(-lpi.mean())
            with torch.no_grad():
                top = logit[i, a.q_tokens - 1].topk(min(8, n_cand)).indices.tolist()
                ta = logit[i, a.q_tokens - 1:].topk(min(8, n_cand), -1).indices
                hit8a.append(float(all(any(t in row for t in tgt) for row in ta.tolist())))
                hit1.append(float(top[0] in tgt)); hit8.append(float(any(t in top for t in tgt)))
                r = (logit[i, a.q_tokens - 1] > logit[i, a.q_tokens - 1, tgt].max()).sum().item()
                rank.append(r)
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        for k_, v in dict(loss=loss.item(), top1=np.mean(hit1), top8=np.mean(hit8), top8_all=np.mean(hit8a), rank=np.median(rank), L=L, cand=n_cand).items():
            acc.setdefault(k_, []).append(v)
        if it % a.log_every == 0:
            rec = dict(it=it, **{k_: round(float(np.mean(v)), 4) for k_, v in acc.items()}, s_per_it=round((time.time() - t0) / it, 2))
            acc = {}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if it % 250 == 0 or it == a.steps:
            m.save_engram(a.out)
    m.save_engram(a.out)
    print("RL_DONE", flush=True)


if __name__ == "__main__":
    main()
