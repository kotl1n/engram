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

from engram.qwen import QwenEngram, QwenEngramState, qwen_step, qwen_generate

ENGRAM_KEYS = ("chunk", "sinks", "slots", "write_layer", "top_k", "reread_k", "route_every")


def load(a, train=False):
    kw = {k: getattr(a, k) for k in ENGRAM_KEYS if getattr(a, k, None) is not None}
    if getattr(a, "adapter", None):
        cfg = json.load(open(os.path.join(a.adapter, "engram_config.json")))
        kw = {**{k: cfg[k] for k in ENGRAM_KEYS if k in cfg}, **kw}
    m = QwenEngram.from_pretrained(a.model, dtype=torch.bfloat16, **kw).to(a.device)
    if getattr(a, "adapter", None):
        m.load_engram(a.adapter)
    return m.train(train)


def add_engram_args(ap):
    ap.add_argument("--chunk", type=int); ap.add_argument("--sinks", type=int)
    ap.add_argument("--slots", type=int); ap.add_argument("--write_layer", type=int)
    ap.add_argument("--top_k", type=int); ap.add_argument("--reread_k", type=int)
    ap.add_argument("--route_every", type=int, help="перевыбор памяти каждые N токенов (по умолчанию раз в чанк)")


# --------------------------------------------------------------------------- prepare
def cmd_prepare(a):
    from tokenizers import Tokenizer
    from datasets import load_dataset
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    src = {"pg19": ("emozilla/pg19", None, "text", "train", "validation")}[a.dataset]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    eos = tok.token_to_id("<|endoftext|>")
    for split, lim, suf in ((src[3], a.max_tokens, "train"), (src[4], a.val_tokens, "val")):
        ds = load_dataset(src[0], src[1], split=split, streaming=True)
        n, buf = 0, []
        with open(f"{a.out}_{suf}.bin", "wb") as f:
            for ex in ds:
                ids = tok.encode(ex[src[2]]).ids + [eos]
                buf.extend(ids); n += len(ids)
                if len(buf) > 1 << 22:
                    np.asarray(buf, np.uint32).tofile(f); buf = []
                if n >= lim:
                    break
            np.asarray(buf, np.uint32).tofile(f)
        print(f"{a.out}_{suf}.bin: {n/1e6:.1f}M tokens", flush=True)


def batches(path, B, T, seed):
    data = np.memmap(path, dtype=np.uint32, mode="r")
    g = np.random.default_rng(seed)
    while True:
        ix = g.integers(0, len(data) - T - 1, size=B)
        yield torch.from_numpy(np.stack([data[i:i + T + 1].astype(np.int64) for i in ix]))


# --------------------------------------------------------------------------- distill
def kl_slice(hs, ht, W):
    """KL(teacher || student) по куску позиций; логиты считаются тут, чтобы не держать [T, V]."""
    ls = (hs @ W.T).float().log_softmax(-1)
    lt = (ht @ W.T).float().log_softmax(-1)
    return (lt.exp() * (lt - ls)).sum(-1).sum()


def cmd_distill(a):
    torch.manual_seed(a.seed)
    m = load(a, train=True)
    c = m.c
    params = m.new_parameters()
    print(f"base params {sum(p.numel() for p in m.base_parameters())/1e6:.1f}M (заморожены), "
          f"trainable {sum(p.numel() for p in params)/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW([
        {"params": list(m.writer.parameters()) + list(m.router.parameters()), "lr": a.lr},
        {"params": list(m.adapters.parameters()), "lr": a.lr * a.adapter_lr_mult, "weight_decay": 0.0},
    ], betas=(0.9, 0.95), weight_decay=0.0)
    os.makedirs(a.out, exist_ok=True)
    json.dump({k: getattr(c, k) for k in ENGRAM_KEYS} | {"base_model": a.model}, open(os.path.join(a.out, "engram_config.json"), "w"), indent=1)
    W = m.embed_tokens.weight
    start = 2 * c.chunk  # раньше этих позиций engram == исходная модель
    it_data = batches(a.data, a.bs, a.seq, a.seed)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.time()
    for it in range(1, a.steps + 1):
        lr_scale = min(1, it / a.warmup) * 0.5 * (1 + math.cos(math.pi * it / a.steps))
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
            l = checkpoint(kl_slice, hs[:, sl], ht[:, sl], W, use_reentrant=False) / n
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
    for p in m.parameters():
        p.requires_grad_(False)
    params = list(m.router.parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    layers = list(range(c.write_layer, c.num_hidden_layers, a.layer_stride))
    print(f"router params {sum(p.numel() for p in params)/1e6:.2f}M; teacher layers {layers}; route_every {c.route_every or c.chunk}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    src_cfg = json.load(open(os.path.join(a.adapter, "engram_config.json"))) if a.adapter else {}
    json.dump(src_cfg | {k: getattr(c, k) for k in ENGRAM_KEYS} | {"base_model": a.model, "router_from": "teacher-attention"},
              open(os.path.join(a.out, "engram_config.json"), "w"), indent=1)
    it_data = batches(a.data, a.bs, a.seq, a.seed + 1)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.time()
    for it in range(1, a.steps + 1):
        for gp in opt.param_groups:
            gp["lr"] = a.lr * min(1, it / a.warmup) * 0.5 * (1 + math.cos(math.pi * it / a.steps))
        x = next(it_data)[:, :-1].to(a.device)
        mass = m.teacher_chunk_attention(x, layers)          # [B,G,nC]
        logp, valid = m.router_blocks(x)
        tgt = mass * valid
        tot = tgt.sum(-1, keepdim=True)
        rows = (tot[..., 0] > 1e-6) & valid.any(-1)[None]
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
    m.save_engram(a.out)


# --------------------------------------------------------------------------- eval
@torch.no_grad()
def nll_by_pos(logits_fn, x, edges):
    """x [1,T+1] -> per-token NLL, суммы по корзинам."""
    hid = logits_fn(x[:, :-1])
    W_ = logits_fn.W
    nll = []
    for s0 in range(0, hid.shape[1], 1024):
        lg = (hid[:, s0:s0 + 1024] @ W_.T).float()
        nll.append(F.cross_entropy(lg[0], x[0, 1 + s0:1 + s0 + lg.shape[1]], reduction="none"))
    return torch.cat(nll).cpu().numpy()


@torch.no_grad()
def cmd_eval(a):
    m = load(a)
    c = m.c
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    W = m.embed_tokens.weight
    res = []
    for ctx in a.ctx:
        ctx = ctx - ctx % c.chunk
        g = np.random.default_rng(0)
        starts = g.integers(0, len(data) - ctx - 1, size=a.n)
        edges = [0, 2 * c.chunk, 2048, 4096, 8192, 16384, 32768, 1 << 30]
        acc = {}
        for name in (["full"] if not a.skip_full else []) + ["engram"]:
            bs, bc = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
            torch.cuda.reset_peak_memory_stats() if a.device == "cuda" else None
            t0 = time.time()
            for s0 in starts:
                x = torch.from_numpy(data[s0:s0 + ctx + 1].astype(np.int64))[None].to(a.device)
                fn = (lambda t: m.forward_plain(t, return_hidden=True)[0]) if name == "full" else (lambda t: m(t, return_hidden=True))
                fn.W = W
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
def passkey(m, a):
    """Пароль на разной глубине в тексте книги; в конце — вопрос. Точность: все цифры = argmax."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    W = m.embed_tokens.weight
    C = m.c.chunk
    g = np.random.default_rng(1)
    out = []
    for ctx in a.passkey_ctx:
        for depth in (0.1, 0.5, 0.9):
            hits = {"full": 0, "engram": 0}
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
                for name in ("full", "engram"):
                    if name == "full" and a.skip_full:
                        continue
                    hid = m.forward_plain(x, return_hidden=True)[0] if name == "full" else m(x, return_hidden=True)
                    pred = (hid[0, a0 - 1:a0 - 1 + len(ans)] @ W.T).argmax(-1).tolist()
                    hits[name] += int(pred == ans)
            r = dict(passkey_ctx=ctx, depth=depth, n=a.passkey_n, adapter=a.adapter or "zero-shot",
                     full=None if a.skip_full else hits["full"] / a.passkey_n, engram=hits["engram"] / a.passkey_n)
            print(json.dumps(r), flush=True)
            out.append(r)
    return out


# --------------------------------------------------------------------------- generate
@torch.no_grad()
def cmd_generate(a):
    from tokenizers import Tokenizer
    m = load(a)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    text = open(a.prompt_file).read() if a.prompt_file else a.prompt
    if not a.raw:
        text = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    ids = torch.tensor(tok.encode(text).ids, device=a.device)[None]
    st = QwenEngramState(m, 1, a.device, a.backend, a.disk_path, capacity=ids.shape[1] // m.c.chunk + a.max_new // m.c.chunk + 8)
    t0 = time.time()
    out = qwen_generate(m, st, ids, a.max_new, a.temperature, eos=tok.token_to_id("<|im_end|>"))
    dt = time.time() - t0
    print(tok.decode(out[0].tolist()))
    print(f"\n[prompt {ids.shape[1]} tok, generated {out.shape[1]} tok in {dt:.1f}s; "
          f"VRAM state {st.vram_state_bytes()/2**20:.2f} MB, engram store {st.store.stored_bytes()/2**20:.2f} MB "
          f"(обычный KV был бы {(ids.shape[1]+out.shape[1]) * m.c.num_hidden_layers * 2 * m.c.num_key_value_heads * m.c.head_dim * 2 / 2**20:.1f} MB)]")


def main():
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
    p.add_argument("--seed", type=int, default=0); add_engram_args(p)
    p = sp.add_parser("eval"); p.add_argument("--model", required=True); p.add_argument("--data", required=True)
    p.add_argument("--adapter"); p.add_argument("--ctx", type=int, nargs="+", default=[4096]); p.add_argument("--n", type=int, default=2)
    p.add_argument("--passkey", action="store_true"); p.add_argument("--passkey_ctx", type=int, nargs="+", default=[4096, 16384])
    p.add_argument("--passkey_n", type=int, default=5); p.add_argument("--skip_full", action="store_true")
    p.add_argument("--out"); add_engram_args(p)
    p = sp.add_parser("generate"); p.add_argument("--model", required=True); p.add_argument("--adapter")
    p.add_argument("--prompt", default="Write a Rust function that checks whether a string is a palindrome.")
    p.add_argument("--prompt_file"); p.add_argument("--raw", action="store_true"); p.add_argument("--max_new", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0); p.add_argument("--backend", default="device")
    p.add_argument("--disk_path", default="/tmp/engram_gen"); add_engram_args(p)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "distill": cmd_distill, "distill-router": cmd_distill_router,
     "eval": cmd_eval, "generate": cmd_generate}[a.cmd](a)


if __name__ == "__main__":
    main()
