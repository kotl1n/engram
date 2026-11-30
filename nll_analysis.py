"""
Откуда скачки NLL по позициям на длинном тексте.

Длинный «текст» из отложенных данных PG19 — это много книг подряд (разделитель <|endoftext|>).
Считаем NLL каждого токена одного и того же куска L токенов четырьмя способами:
  engram   — Engram (как в long_ctx.py: перечитывание, бюджет 8, уплотнение позиций)
  local    — тот же Engram без памяти (только sinks + окно 2 чанка): базовая трудность текста
  full4k   — полная модель, скользящее окно 4k (каждый токен видит до 4k предыдущих)
  full32k  — полная модель, скользящее окно 32k (длина обучения базовой модели)
и сравниваем:
  - NLL по участкам (бины по позиции) у всех способов: синхронны ли скачки;
  - разность engram − full32k / engram − local по бинам;
  - NLL по позиции внутри книги (от начала книги), усреднённо по книгам;
  - средний NLL по книгам.

  python nll_analysis.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --length 1048576
"""
import argparse, json, os, time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

from convert_hf import load
from engram.qwen import QwenEngramState, qwen_step


@torch.no_grad()
def nll_engram(m, x, block, memory=True, route_every=128):
    c = m.c
    rk0, re0 = c.reread_k, c.route_every
    if not memory:
        c.reread_k = 0
    c.route_every = route_every
    L = x.shape[1] - 1
    st = QwenEngramState(m, 1, x.device, capacity=L // c.chunk + 16, rr_cache=16)
    st.compact = True
    out = np.zeros(L, np.float32)
    for i in range(0, L - L % c.chunk, block):
        j = min(i + block, L - L % c.chunk)
        lo = qwen_step(st, x[:, i:j])
        out[i:j] = F.cross_entropy(lo[0].float(), x[0, i + 1:j + 1], reduction="none").cpu().numpy()
    c.reread_k, c.route_every = rk0, re0
    n = L - L % c.chunk
    return out[:n]


@torch.no_grad()
def nll_full_sliding(m, x, ctx, n):
    """Каждый токен видит до ctx предыдущих: окна длины ctx с шагом ctx/2, считаем вторую половину."""
    W = m.embed_tokens.weight
    stride = ctx // 2
    out = np.zeros(n, np.float32)
    for s in range(0, n, stride):
        a = max(0, s + stride - ctx)
        e = min(s + stride, n)
        h = m.forward_plain(x[:, a:e], return_hidden=True)[0][0]
        k0 = s - a                                   # с какой позиции окна считаем
        for i in range(k0, e - a, 4096):
            i2 = min(i + 4096, e - a)
            lg = (h[i:i2] @ W.T).float()
            out[a + i:a + i2] = F.cross_entropy(lg, x[0, a + i + 1:a + i2 + 1], reduction="none").cpu().numpy()
        del h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter"); ap.add_argument("--data", required=True)
    ap.add_argument("--length", type=int, default=1048576); ap.add_argument("--start", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=3); ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--bin", type=int, default=32768); ap.add_argument("--reread_k", type=int, default=8)
    ap.add_argument("--mem_bias", default="zero"); ap.add_argument("--methods", nargs="+", default=["engram", "local", "full4k", "full32k"])
    ap.add_argument("--window_chunks", type=int, default=32, help="точное окно: столько последних чанков (32 = ~4k токенов)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    m = load(SimpleNamespace(model=a.model, adapter=a.adapter, device=a.device, mem_bias=a.mem_bias, reread_k=a.reread_k))
    m.no_slots = True
    m.c.window_chunks = a.window_chunks
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    eos = tok.token_to_id("<|endoftext|>")
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    s0 = a.start if a.start >= 0 else int(np.random.default_rng(a.seed).integers(0, len(data) - a.length - 2))
    seg = data[s0:s0 + a.length + 1].astype(np.int64)
    x = torch.from_numpy(seg).to(a.device)[None]
    n = a.length - a.length % m.c.chunk
    res = {}
    for meth in a.methods:
        t0 = time.time()
        if meth == "engram":
            res[meth] = nll_engram(m, x, a.block, True)
        elif meth == "local":
            res[meth] = nll_engram(m, x, a.block, False)
        elif meth.startswith("full"):
            res[meth] = nll_full_sliding(m, x, int(meth[4:-1]) * 1024, n)
        res[meth] = res[meth][:n]
        print(json.dumps(dict(method=meth, nll=round(float(res[meth].mean()), 4), sec=round(time.time() - t0, 1))), flush=True)

    # границы книг (позиция токена eos внутри куска); предсказание eos и токена после него исключаем
    eos_pos = np.where(seg[:n + 1] == eos)[0]
    mask = np.ones(n, bool)
    for p in eos_pos:
        for q in (p - 1, p):
            if 0 <= q < n:
                mask[q] = False
    book_id = np.searchsorted(eos_pos, np.arange(n), side="right")        # номер книги для цели t+1
    starts = np.concatenate([[0], eos_pos + 1])
    pos_in_book = np.arange(n) + 1 - starts[book_id]

    out = dict(start=int(s0), n=int(n), n_books=int(len(eos_pos) + 1), book_bounds=[int(p) for p in eos_pos])
    # 1) по бинам позиции
    nb = n // a.bin
    bins = {k: [float(v[i * a.bin:(i + 1) * a.bin][mask[i * a.bin:(i + 1) * a.bin]].mean()) for i in range(nb)] for k, v in res.items()}
    out["bin"] = a.bin
    out["bins"] = {k: [round(b, 4) for b in v] for k, v in bins.items()}
    ks = list(res)
    out["bin_std"] = {k: round(float(np.std(bins[k])), 4) for k in ks}
    if "engram" in bins:
        for ref in ks:
            if ref != "engram":
                d = np.array(bins["engram"]) - np.array(bins[ref])
                out[f"engram_minus_{ref}"] = dict(mean=round(float(d.mean()), 4), std=round(float(d.std()), 4),
                                                  corr=round(float(np.corrcoef(bins["engram"], bins[ref])[0, 1]), 4))
    # 2) по позиции внутри книги
    edges = [0, 512, 2048, 8192, 32768, 131072, 1 << 30]
    out["in_book_edges"] = edges
    out["in_book"] = {}
    for k, v in res.items():
        row = []
        for e0, e1 in zip(edges[:-1], edges[1:]):
            sel = mask & (pos_in_book >= e0) & (pos_in_book < e1)
            row.append(round(float(v[sel].mean()), 4) if sel.any() else None)
        out["in_book"][k] = row
    # 3) по книгам (только книги длиннее 8k токенов внутри куска)
    books = []
    for b in range(len(eos_pos) + 1):
        sel = mask & (book_id == b)
        if sel.sum() >= 8192:
            books.append(dict(book=b, tokens=int(sel.sum()), **{k: round(float(v[sel].mean()), 4) for k, v in res.items()}))
    out["books"] = books
    if books and "engram" in res:
        for ref in ks:
            if ref != "engram":
                e = np.array([bk["engram"] for bk in books]); r = np.array([bk[ref] for bk in books])
                out[f"books_corr_engram_{ref}"] = round(float(np.corrcoef(e, r)[0, 1]), 4)
    out["book_nll_spread"] = {k: [round(float(min(bk[k] for bk in books)), 3), round(float(max(bk[k] for bk in books)), 3)] for k in ks} if books else {}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.splitext(a.out)[0] + ".npz", **res, mask=mask, pos_in_book=pos_in_book, book_id=book_id)
    print(json.dumps({k: out[k] for k in out if k not in ("bins", "books", "book_bounds")}, ensure_ascii=False), flush=True)
    print("NLLA_DONE", flush=True)


if __name__ == "__main__":
    main()
