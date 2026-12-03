"""
Инструмент: перевод предобученной Qwen2/Qwen2.5-модели в Engram без переобучения базовых весов.

Шаги:
  # 0) скачать модель (любая Qwen2-архитектура с HF)
  huggingface-cli download LindotAI/Lin-1.1-Epsilon --local-dir models/lin

  # 1) данные для дистилляции и оценки (токенизатор самой модели)
  python convert_hf.py prepare --model models/lin --dataset pg19 --max_tokens 30000000 --out data/lin

  # 2) дистилляция: учатся только writer/router/адаптеры (~3% параметров), учитель — исходная модель
  python convert_hf.py distill --model models/lin --data data/lin_train.bin --steps 600 --seq 4096 --out runs/lin_engram

  # 3) оценка: исходная модель vs engram (zero-shot и после дистилляции), разные длины, passkey
  python convert_hf.py eval --model models/lin --adapter runs/lin_engram --data data/lin_val.bin --ctx 4096 16384 32768

  # 4) генерация с постоянной памятью
  python convert_hf.py generate --model models/lin --adapter runs/lin_engram --prompt "Write a Rust function ..."
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from engram.qwen import NEG, QwenEngram, QwenEngramState, qwen_step, qwen_generate

ENGRAM_KEYS = ("chunk", "sinks", "slots", "write_layer", "top_k", "reread_k", "route_every", "mem_bias", "window_chunks")


def load(a, train=False):
    kw = {k: getattr(a, k) for k in ENGRAM_KEYS if getattr(a, k, None) is not None}
    if getattr(a, "adapter", None):
        with open(os.path.join(a.adapter, "engram_config.json")) as f:
            cfg = json.load(f)
        kw = {**{k: cfg[k] for k in ENGRAM_KEYS if k in cfg}, **kw}
    m = QwenEngram.from_pretrained(a.model, dtype=torch.bfloat16, **kw).to(a.device)
    if getattr(a, "adapter", None):
        m.load_engram(a.adapter)
    return m.train(train)


def add_engram_args(ap, with_window=True):
    ap.add_argument("--chunk", type=int); ap.add_argument("--sinks", type=int)
    ap.add_argument("--slots", type=int); ap.add_argument("--write_layer", type=int)
    ap.add_argument("--top_k", type=int); ap.add_argument("--reread_k", type=int)
    ap.add_argument("--mem_bias", choices=["logp", "renorm", "zero"], help="смещение внимания на выбранную память")
    ap.add_argument("--route_every", type=int, help="перевыбор памяти каждые N токенов (по умолчанию раз в чанк)")
    if with_window:
        ap.add_argument("--window_chunks", type=int, help="число чанков в точном локальном окне")


# --------------------------------------------------------------------------- prepare
def _resolve_eos_id(model_dir, tok):
    eos = tok.token_to_id("<|endoftext|>")
    if eos is not None:
        return eos
    tcfg_path = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.exists(tcfg_path):
        with open(tcfg_path) as f:
            tcfg = json.load(f)
        et = tcfg.get("eos_token")
        if isinstance(et, dict):
            et = et.get("content")
        if isinstance(et, str):
            eos = tok.token_to_id(et)
            if eos is not None:
                return eos
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        eid = cfg.get("eos_token_id")
        if isinstance(eid, list) and eid:
            eid = eid[0]
        if isinstance(eid, int):
            return eid
    raise ValueError(f"Could not determine EOS token ID for tokenizer in {model_dir}")


def cmd_prepare(a):
    from tokenizers import Tokenizer
    from datasets import load_dataset
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    src = {"pg19": ("emozilla/pg19", None, "text", "train", "validation")}[a.dataset]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    eos = _resolve_eos_id(a.model, tok)
    for split, lim, suf in ((src[3], a.max_tokens, "train"), (src[4], a.val_tokens, "val")):
        ds = load_dataset(src[0], src[1], split=split, streaming=True)
        n, buf = 0, []
        out_path = f"{a.out}_{suf}.bin"
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "wb") as f:
            if lim > 0:
                for ex in ds:
                    ids = tok.encode(ex[src[2]], add_special_tokens=False).ids + [eos]
                    buf.extend(ids); n += len(ids)
                    if len(buf) > 1 << 22:
                        np.asarray(buf, np.uint32).tofile(f); buf = []
                    if n >= lim:
                        break
            if buf:
                np.asarray(buf, np.uint32).tofile(f)
        os.replace(tmp_path, out_path)
        print(f"{out_path}: {n/1e6:.1f}M tokens", flush=True)


def batches(path, B, T, seed):
    data = np.memmap(path, dtype=np.uint32, mode="r")
    g = np.random.default_rng(seed)
    while True:
        ix = g.integers(0, len(data) - T - 1, size=B)
        yield torch.from_numpy(np.stack([data[i:i + T + 1].astype(np.int64) for i in ix]))


# --------------------------------------------------------------------------- distill
def kl_slice(hs, ht, proj):
    """KL(teacher || student) по куску позиций; логиты считаются тут, чтобы не держать [T, V]."""
    ls = proj(hs).float().log_softmax(-1)
    lt = proj(ht).float().log_softmax(-1)
    return (lt.exp() * (lt - ls)).sum(-1).sum()


def cmd_distill(a):
    torch.manual_seed(a.seed)
    m = load(a, train=True)
    c = m.c
    start = c.window_chunks * c.chunk  # раньше этих позиций engram == исходная модель
    assert a.seq > start, f"seq ({a.seq}) must exceed window_chunks*chunk ({start})"
    params = m.new_parameters()
    print(f"base params {sum(p.numel() for p in m.base_parameters())/1e6:.1f}M (заморожены), "
          f"trainable {sum(p.numel() for p in params)/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW([
        {"params": list(m.writer.parameters()) + list(m.router.parameters()), "lr": a.lr},
        {"params": list(m.adapters.parameters()), "lr": a.lr * a.adapter_lr_mult, "weight_decay": 0.0},
    ], betas=(0.9, 0.95), weight_decay=0.0)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "engram_config.json"), "w") as f:
        json.dump({k: getattr(c, k) for k in ENGRAM_KEYS} | {"base_model": a.model}, f, indent=1)
    it_data = batches(a.data, a.bs, a.seq, a.seed)
    t0 = time.time()
    warmup = max(1, a.warmup)
    with open(os.path.join(a.out, "log.jsonl"), "a") as log:
        for it in range(1, a.steps + 1):
            lr_scale = min(1.0, it / warmup) * 0.5 * (1 + math.cos(math.pi * it / a.steps))
            for gp, base in zip(opt.param_groups, (a.lr, a.lr * a.adapter_lr_mult)):
                gp["lr"] = base * lr_scale
            x = next(it_data)[:, :-1].to(a.device)
            with torch.no_grad():
                ht, _ = m.forward_plain(x, return_hidden=True)
            hs = m(x, return_hidden=True, checkpoint=True)
            n = (a.seq - start) * a.bs
            loss_tot = 0.0
            for s0 in range(start, a.seq, a.kl_slice):
                sl = slice(s0, min(a.seq, s0 + a.kl_slice))
                l = checkpoint(kl_slice, hs[:, sl], ht[:, sl], m.project, use_reentrant=False) / n
                loss_tot += l
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            if it % 10 == 0:
                rec = dict(it=it, kl=loss_tot.item(), s_per_it=round((time.time() - t0) / it, 2))
                print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if it % a.save_every == 0 or it == a.steps:
                m.save_engram(a.out)
    m.save_engram(a.out)


# --------------------------------------------------------------------------- distill-router
def cmd_distill_router(a):
    """Роутер учится предсказывать, на какие старые чанки смотрит исходная модель (её внимание)."""
    torch.manual_seed(a.seed)
    m = load(a)
    c = m.c
    assert a.seq > c.window_chunks * c.chunk, f"seq ({a.seq}) must exceed window_chunks*chunk ({c.window_chunks * c.chunk})"
    for p in m.parameters():
        p.requires_grad_(False)
    params = list(m.router.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    layers = list(range(c.write_layer, c.num_hidden_layers, a.layer_stride))
    print(f"router params {sum(p.numel() for p in params)/1e6:.2f}M; teacher layers {layers}; route_every {c.route_every or c.chunk}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    if a.adapter:
        with open(os.path.join(a.adapter, "engram_config.json")) as f:
            src_cfg = json.load(f)
    else:
        src_cfg = {}
    with open(os.path.join(a.out, "engram_config.json"), "w") as f:
        json.dump(src_cfg | {k: getattr(c, k) for k in ENGRAM_KEYS} | {"base_model": a.model, "router_from": "teacher-attention"}, f, indent=1)
    it_data = batches(a.data, a.bs, a.seq, a.seed + 1)
    t0 = time.time()
    warmup = max(1, a.warmup)
    with open(os.path.join(a.out, "log.jsonl"), "a") as log:
        for it in range(1, a.steps + 1):
            for gp in opt.param_groups:
                gp["lr"] = a.lr * min(1.0, it / warmup) * 0.5 * (1 + math.cos(math.pi * it / a.steps))
            x = next(it_data)[:, :-1].to(a.device)
            mass = m.teacher_chunk_attention(x, layers)          # [B,G,nC]
            logp, valid = m.router_blocks(x)
            tgt = mass * valid
            tot = tgt.sum(-1, keepdim=True)
            rows = (tot[..., 0] > 1e-6) & valid.any(-1)[None]
            if not bool(rows.any()):
                continue
            p = tgt / tot.clamp_min(1e-12)
            kl = (p * (torch.log(p.clamp_min(1e-12)) - logp.masked_fill(~valid, 0))).masked_fill(~valid, 0).sum(-1)
            loss = kl[rows].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            if it % 10 == 0:
                with torch.no_grad():
                    k = c.top_k
                    got = torch.gather(p, -1, logp.topk(k, -1).indices).sum(-1)
                    best = p.topk(k, -1).values.sum(-1)
                    cap = (got[rows] / best[rows].clamp_min(1e-12)).mean().item()
                    top1 = (logp.argmax(-1) == p.argmax(-1))[rows].float().mean().item()
                rec = dict(it=it, kl=round(loss.item(), 4), captured_vs_oracle_topk=round(cap, 4), top1_agree=round(top1, 4),
                           s_per_it=round((time.time() - t0) / it, 2))
                print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if a.save_every and it % a.save_every == 0:
                m.save_engram(a.out)
    m.save_engram(a.out)


# --------------------------------------------------------------------------- grpo (роутер)
def grpo_sampler(m, G, temp, store):
    """route_override для GRPO (B=1): копии [greedy, без памяти, G семплов]. Семплы — top-k без
    возвращения из softmax(logit/temp) (Gumbel top-k); log p набора — Plackett-Luce с градиентом."""
    c = m.c

    def fn(qr, sig, n_valid):
        assert qr.shape[0] == 1
        logit = torch.einsum("bgd,bid->bgi", qr, sig)[0] * m.router.log_tau.exp().float()  # [Gb,I]
        Gb, I = logit.shape
        k = min(c.top_k, I)
        valid = torch.arange(I, device=logit.device)[None, :] < n_valid[:, None]
        lq = torch.log_softmax(logit.masked_fill(~valid, -1e9) / temp, -1)
        la = torch.log_softmax(logit.detach().masked_fill(~valid, -1e9), -1).masked_fill(~valid, NEG)  # смещение внимания
        gi = la.topk(k, -1).indices[None]                                                  # [1,Gb,k]
        u = torch.rand(G, Gb, I, device=logit.device).clamp(1e-10, 1 - 1e-7)
        sc = (lq.detach()[None] - torch.log(-torch.log(u))).masked_fill(~valid[None], -1e30)
        si = sc.topk(k, -1).indices                                                        # [G,Gb,k] в порядке семплирования
        lsel = torch.gather(lq[None].expand(G, -1, -1), -1, si)
        psel = lsel.exp()
        rest = (1 - (torch.cumsum(psel, -1) - psel)).clamp_min(1e-6)
        vsel = torch.gather(valid[None].expand(G, -1, -1), -1, si)
        store["lp_set"] = ((lsel - torch.log(rest)) * vsel).sum(-1)                        # [G,Gb]
        store["rows"] = n_valid > k                                                        # выбор что-то решает
        idx = torch.cat([gi, gi, si], 0)                                                   # [G+2,Gb,k]
        lp = torch.gather(la[None].expand(G + 2, -1, -1), -1, idx)
        lp[1] = NEG                                                                        # копия без памяти
        # greedy уже упорядочен по log p; семплы — в порядке семплирования: первые R перечитываются,
        # иначе удачный, но маловероятный чанк уходил бы в конец и оставался только энграммой
        pv = lq.detach().exp().masked_fill(~valid, 0)
        store["ent"] = -(pv * lq.detach().masked_fill(~valid, 0)).sum(-1)[store["rows"]].mean().item()
        return idx, lp
    return fn


def passkey_seq(tok, data, T, g):
    """Последовательность T+1 токенов: пароль на случайной глубине, вопрос+ответ в последней четверти."""
    key = str(g.integers(10000, 99999))
    needle = tok.encode(f" The secret pass key is {key}. Remember it: {key}. ").ids
    q = tok.encode(" What is the secret pass key? The secret pass key is").ids
    ans = tok.encode(f" {key}").ids
    n_fill = T + 1 - len(needle) - len(q) - len(ans)
    s0 = int(g.integers(0, len(data) - n_fill - 1))
    fill = data[s0:s0 + n_fill].astype(np.int64).tolist()
    qa = int(g.integers(int(0.75 * n_fill), n_fill))
    p = int(g.integers(int(0.05 * n_fill), int(0.6 * n_fill)))
    seq = fill[:p] + needle + fill[p:qa] + q + ans + fill[qa:]
    a0 = qa + len(needle) + len(q)
    return torch.tensor(seq), list(range(a0 - 1, a0 - 1 + len(ans)))  # позиции, предсказывающие ответ


def cmd_grpo(a):
    """GRPO для роутера: награда блока route_every токенов = -NLL замороженной модели с выбранной памятью."""
    from tokenizers import Tokenizer
    torch.manual_seed(a.seed)
    m = load(a)
    c = m.c
    assert a.seq > c.window_chunks * c.chunk, f"seq ({a.seq}) must exceed window_chunks*chunk ({c.window_chunks * c.chunk})"
    for p in m.parameters():
        p.requires_grad_(False)
    params = list(m.router.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    Rb = c.route_every or c.chunk
    print(f"router params {sum(p.numel() for p in params)/1e6:.2f}M; group {a.group}; route_every {Rb}; "
          f"retrieval frac {a.pk_frac} {a.pk_tasks}; reread_k {c.reread_k}; no_slots {a.no_slots}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    if a.adapter:
        with open(os.path.join(a.adapter, "engram_config.json")) as f:
            src_cfg = json.load(f)
    else:
        src_cfg = {}
    with open(os.path.join(a.out, "engram_config.json"), "w") as f:
        json.dump(src_cfg | {k: getattr(c, k) for k in ENGRAM_KEYS} | {"base_model": a.model, "router_from": "grpo"}, f, indent=1)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    gen = np.random.default_rng(a.seed + 2)
    it_data = batches(a.data, 1, a.seq, a.seed + 3)
    m.no_slots = a.no_slots
    from ruler_eval import Builder, task as ruler_task
    ruler_builder = Builder(tok, data, gen)
    t0 = time.time()
    acc = {}
    warmup = max(1, a.warmup)
    with open(os.path.join(a.out, "log.jsonl"), "a") as log:
        for it in range(1, a.steps + 1):
            for gp in opt.param_groups:
                gp["lr"] = a.lr * min(1.0, it / warmup) * 0.5 * (1 + math.cos(math.pi * it / a.steps))
            w = torch.ones(a.seq, device=a.device)
            is_pk = gen.random() < a.pk_frac
            if is_pk:
                tname = a.pk_tasks[int(gen.integers(0, len(a.pk_tasks)))]
                if tname == "passkey":
                    seq, apos = passkey_seq(tok, data, a.seq, gen)
                else:   # задачи из ruler_eval на обучающих книгах (другой набор имен/слов, чем в оценке)
                    sq, a0, spans, _ = ruler_task(tname, ruler_builder, a.seq + 1, gen, split="train")
                    seq, apos = torch.tensor(sq), list(range(a0 - 1, a0 - 1 + spans[-1][1]))
                seq = seq[None]
                w[apos] += a.pk_weight
            else:
                seq = next(it_data)
            x, y = seq[:, :-1].to(a.device), seq[0, 1:].to(a.device)
            store = {}
            hid = m(x, return_hidden=True, route_override=grpo_sampler(m, a.group, a.temp, store))  # [G+2,T,D]
            with torch.no_grad():
                nll = torch.empty(hid.shape[0], a.seq, device=a.device)
                for s0 in range(0, a.seq, a.nll_slice):
                    lg = m.project(hid[:, s0:s0 + a.nll_slice]).float()
                    nll[:, s0:s0 + a.nll_slice] = F.cross_entropy(lg.transpose(1, 2), y[None, s0:s0 + a.nll_slice].expand(hid.shape[0], -1), reduction="none")
                r = -(nll * w).view(hid.shape[0], -1, Rb).sum(-1) / Rb                         # [G+2,Gb]
                rows = store["rows"]
                rs = r[2:]
                if not bool(rows.any()):      # нет блоков, где выбор памяти что-то решает
                    opt.zero_grad(set_to_none=True)
                    continue
                adv = rs - rs.mean(0, keepdim=True)
                adv = adv / adv[:, rows].std().clamp_min(1e-6)
            loss = -(adv * store["lp_set"])[:, rows].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                st = dict(ent=store["ent"], gain_greedy=(r[0] - r[1])[rows].mean().item(), gain_sample=(rs.mean(0) - r[1])[rows].mean().item(),
                          gain_best=(rs.max(0).values - r[1])[rows].mean().item())
                if is_pk:
                    st |= dict(pk_ans_nll_greedy=nll[0, apos].mean().item(), pk_ans_nll_nomem=nll[1, apos].mean().item(),
                               pk_ans_nll_best=nll[2:, apos].mean(1).min().item())
            for k_, v in st.items():
                acc.setdefault(k_, []).append(v)
            if it % a.log_every == 0:
                rec = dict(it=it, **{k_: round(sum(v) / len(v), 4) for k_, v in acc.items()}, s_per_it=round((time.time() - t0) / it, 2))
                acc = {}
                print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if it % a.save_every == 0:
                m.save_engram(a.out)
    m.save_engram(a.out)


# --------------------------------------------------------------------------- eval
@torch.no_grad()
def nll_by_pos(logits_fn, x, edges):
    """x [1,T+1] -> per-token NLL, суммы по корзинам."""
    hid = logits_fn(x[:, :-1])
    proj = logits_fn.proj
    nll = []
    for s0 in range(0, hid.shape[1], 1024):
        lg = proj(hid[:, s0:s0 + 1024]).float()
        nll.append(F.cross_entropy(lg[0], x[0, 1 + s0:1 + s0 + lg.shape[1]], reduction="none"))
    return torch.cat(nll).cpu().numpy()


@torch.no_grad()
def cmd_eval(a):
    m = load(a)
    c = m.c
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    res = []
    for ctx in a.ctx:
        ctx = ctx - ctx % c.chunk
        g = np.random.default_rng(0)
        starts = g.integers(0, len(data) - ctx - 1, size=a.n)
        edges = [0, 2 * c.chunk, 2048, 4096, 8192, 16384, 32768, 1 << 30]
        for name in (["full"] if not a.skip_full else []) + ["engram"]:
            bs, bc = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
            torch.cuda.reset_peak_memory_stats() if a.device == "cuda" else None
            t0 = time.time()
            for s0 in starts:
                x = torch.from_numpy(data[s0:s0 + ctx + 1].astype(np.int64))[None].to(a.device)
                fn = (lambda t: m.forward_plain(t, return_hidden=True)[0]) if name == "full" else (lambda t: m(t, return_hidden=True))
                fn.proj = m.project
                nl = nll_by_pos(fn, x, edges)
                for i in range(len(edges) - 1):
                    seg = nl[edges[i]:edges[i + 1]]
                    bs[i] += seg.sum(); bc[i] += len(seg)
            r = dict(ctx=ctx, model=name, adapter=a.adapter or "zero-shot",
                     nll=round(float(bs.sum() / bc.sum()), 4),
                     nll_by_pos={f"{edges[i]}-{min(edges[i+1], ctx)}": round(float(bs[i] / bc[i]), 4)
                                 for i in range(len(edges) - 1) if bc[i] > 0},
                     sec=round(time.time() - t0, 1))
            print(json.dumps(r, ensure_ascii=False), flush=True)
            res.append(r)
    if a.passkey:
        res += passkey(m, a)
    if a.out:
        with open(a.out, "a") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


@torch.no_grad()
def oracle_router(m, forced):
    """Оракул: чанки с паролем ставятся первыми (перечитываются), со смещением = лучший log p строки."""
    def fn(qr, sig, n_valid):
        idx, lp = m.route(qr, sig, n_valid)
        k = idx.shape[-1]
        I, L = idx[0].tolist(), lp[0].tolist()
        for r_, nv in enumerate(n_valid.tolist()):
            f = [ci for ci in forced if ci < nv]
            if not f:
                continue
            best = L[r_][0]
            rest = [(i, l) for i, l in zip(I[r_], L[r_]) if i not in f]
            new = ([(ci, best) for ci in f] + rest)[:k]
            I[r_], L[r_] = [i for i, _ in new], [l for _, l in new]
        return torch.tensor([I], device=idx.device), torch.tensor([L], device=lp.device, dtype=lp.dtype)
    return fn


def passkey(m, a):
    """Пароль на разной глубине в тексте книги; в конце — вопрос. Точность: все цифры = argmax."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    C = m.c.chunk
    g = np.random.default_rng(1)
    out = []
    for ctx in a.passkey_ctx:
        for depth in (0.1, 0.5, 0.9):
            hits = {"full": 0, "engram": 0, "oracle": 0}
            for trial in range(a.passkey_n):
                key = str(g.integers(10000, 99999))
                needle = tok.encode(f" The secret pass key is {key}. Remember it: {key}. ").ids
                q = tok.encode(" What is the secret pass key? The secret pass key is").ids
                ans = tok.encode(f" {key}").ids
                n_fill = ctx - len(needle) - len(q) - len(ans)
                s0 = int(g.integers(0, len(data) - n_fill - 1))
                fill = data[s0:s0 + n_fill].astype(np.int64).tolist()
                p = int(depth * n_fill)
                seq = fill[:p] + needle + fill[p:] + q + ans
                pad = (-len(seq)) % C
                seq = seq + [0] * pad
                x = torch.tensor(seq, device=a.device)[None]
                a0 = len(seq) - pad - len(ans)  # позиция первого токена ответа
                nchunks = sorted({p // C, (p + len(needle) - 1) // C})
                for name in ("full", "engram", "oracle"):
                    if (name == "full" and a.skip_full) or (name == "oracle" and not a.passkey_oracle):
                        continue
                    if name == "full":
                        hid = m.forward_plain(x, return_hidden=True)[0]
                    else:
                        hid = m(x, return_hidden=True, route_override=oracle_router(m, nchunks) if name == "oracle" else None)
                    pred = m.project(hid[0, a0 - 1:a0 - 1 + len(ans)]).argmax(-1).tolist()
                    hits[name] += int(pred == ans)
            r = dict(passkey_ctx=ctx, depth=depth, n=a.passkey_n, adapter=a.adapter or "zero-shot",
                     full=None if a.skip_full else hits["full"] / a.passkey_n, engram=hits["engram"] / a.passkey_n,
                     oracle=hits["oracle"] / a.passkey_n if a.passkey_oracle else None)
            print(json.dumps(r), flush=True)
            out.append(r)
    return out


# --------------------------------------------------------------------------- generate
@torch.no_grad()
def cmd_generate(a):
    from tokenizers import Tokenizer
    m = load(a)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    if a.prompt_file:
        with open(a.prompt_file) as f:
            text = f.read()
    else:
        text = a.prompt
    if not a.raw:
        text = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    ids = torch.tensor(tok.encode(text).ids, device=a.device)[None]
    m.c.window_chunks = a.window_chunks
    cap = ids.shape[1] // m.c.chunk + a.max_new // m.c.chunk + 8
    with QwenEngramState(m, 1, a.device, a.backend, a.disk_path, capacity=cap) as st:
        st.compact = True                         # позиции sinks и перечитанных чанков — в пределах обучения модели
        t0 = time.time()
        out = qwen_generate(m, st, ids, a.max_new, a.temperature, eos=tok.token_to_id("<|im_end|>"))
        dt = time.time() - t0
        print(tok.decode(out[0].tolist()))
        print(f"\n[prompt {ids.shape[1]} tok, generated {out.shape[1]} tok in {dt:.1f}s; "
              f"VRAM state {st.vram_state_bytes()/2**20:.2f} MB, engram store {st.store.stored_bytes()/2**20:.2f} MB "
              f"(обычный KV был бы {(ids.shape[1]+out.shape[1]) * m.c.num_hidden_layers * 2 * m.c.num_key_value_heads * m.c.head_dim * 2 / 2**20:.1f} MB)]")


def main():
    import tempfile
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--model", required=True); p.add_argument("--dataset", default="pg19")
    p.add_argument("--max_tokens", type=int, default=30_000_000); p.add_argument("--val_tokens", type=int, default=3_000_000)
    p.add_argument("--out", required=True)
    p = sp.add_parser("distill"); p.add_argument("--model", required=True); p.add_argument("--data", required=True)
    p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=600); p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--bs", type=int, default=1); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--adapter_lr_mult", type=float, default=0.1); p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--kl_slice", type=int, default=512); p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--adapter"); add_engram_args(p)
    p = sp.add_parser("distill-router"); p.add_argument("--model", required=True); p.add_argument("--data", required=True)
    p.add_argument("--adapter"); p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seq", type=int, default=4096); p.add_argument("--bs", type=int, default=1); p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--warmup", type=int, default=20); p.add_argument("--layer_stride", type=int, default=3)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0); add_engram_args(p)
    p = sp.add_parser("grpo"); p.add_argument("--model", required=True); p.add_argument("--data", required=True)
    p.add_argument("--adapter"); p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seq", type=int, default=4096); p.add_argument("--group", type=int, default=8)
    p.add_argument("--temp", type=float, default=1.0); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=10); p.add_argument("--pk_frac", type=float, default=0.5)
    p.add_argument("--pk_weight", type=float, default=16.0); p.add_argument("--nll_slice", type=int, default=256)
    p.add_argument("--log_every", type=int, default=10); p.add_argument("--save_every", type=int, default=50)
    p.add_argument("--pk_tasks", nargs="+", default=["passkey"],
                   help="задачи поиска: passkey и/или niah_single niah_multikey niah_multivalue niah_multiquery vt")
    p.add_argument("--no_slots", action="store_true", help="слоты энграмм не подаются во внимание (только перечитывание)")
    p.add_argument("--seed", type=int, default=0); add_engram_args(p)
    p = sp.add_parser("eval"); p.add_argument("--model", required=True); p.add_argument("--data", required=True)
    p.add_argument("--adapter"); p.add_argument("--ctx", type=int, nargs="+", default=[4096]); p.add_argument("--n", type=int, default=2)
    p.add_argument("--passkey", action="store_true"); p.add_argument("--passkey_ctx", type=int, nargs="+", default=[4096, 16384])
    p.add_argument("--passkey_n", type=int, default=5); p.add_argument("--skip_full", action="store_true")
    p.add_argument("--passkey_oracle", action="store_true", help="ещё и с принудительным выбором чанка с паролем")
    p.add_argument("--out"); add_engram_args(p)
    p = sp.add_parser("generate"); p.add_argument("--model", required=True); p.add_argument("--adapter")
    p.add_argument("--prompt", default="Write a Rust function that checks whether a string is a palindrome.")
    p.add_argument("--prompt_file"); p.add_argument("--raw", action="store_true"); p.add_argument("--max_new", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0); p.add_argument("--backend", default="device")
    p.add_argument("--disk_path", default=os.path.join(tempfile.gettempdir(), "engram_gen"))
    p.add_argument("--window_chunks", type=int, default=32, help="точное окно: столько последних чанков (32 = ~4k токенов)")
    add_engram_args(p, with_window=False)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "distill": cmd_distill, "distill-router": cmd_distill_router, "grpo": cmd_grpo,
     "eval": cmd_eval, "generate": cmd_generate}[a.cmd](a)


if __name__ == "__main__":
    main()
