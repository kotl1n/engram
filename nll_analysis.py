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
from ruler_eval import _head_logits


def _sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def _resolve_eos_id(model_dir, tok):
    for tok_str in ("<|endoftext|>", "<|im_end|>", "</s>", "<eos>"):
        tid = tok.token_to_id(tok_str)
        if tid is not None:
            return tid
    cfg_path = os.path.join(model_dir, "tokenizer_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            tcfg = json.load(f)
        eos_tok = tcfg.get("eos_token")
        if isinstance(eos_tok, dict):
            eos_tok = eos_tok.get("content")
        if isinstance(eos_tok, str):
            return tok.token_to_id(eos_tok)
    return None


def _safe_corr(a, b):
    a_arr, b_arr = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    fin = np.isfinite(a_arr) & np.isfinite(b_arr)
    if fin.sum() < 2:
        return None
    aa, bb = a_arr[fin], b_arr[fin]
    if np.std(aa) == 0 or np.std(bb) == 0:
        return None
    return round(float(np.corrcoef(aa, bb)[0, 1]), 4)


@torch.no_grad()
def nll_engram(m, x, block, memory=True, route_every=None):
    c = m.c
    rk0, re0 = c.reread_k, c.route_every
    try:
        if not memory:
            c.reread_k = 0
        if route_every is not None:
            c.route_every = route_every
        L = x.shape[1] - 1
        st = QwenEngramState(m, 1, x.device, capacity=L // c.chunk + 16, rr_cache=16)
        st.compact = True
        out = np.zeros(L, np.float32)
        try:
            for i in range(0, L - L % c.chunk, block):
                j = min(i + block, L - L % c.chunk)
                lo = qwen_step(st, x[:, i:j])
                out[i:j] = F.cross_entropy(lo[0].float(), x[0, i + 1:j + 1], reduction="none").cpu().numpy()
        finally:
            if hasattr(st.store, "close"):
                st.store.close()
        n = L - L % c.chunk
        return out[:n]
    finally:
        c.reread_k, c.route_every = rk0, re0


@torch.no_grad()
def nll_full_sliding(m, x, ctx, n):
    """Каждый токен видит до ctx предыдущих: окна длины ctx с шагом ctx/2, считаем вторую половину."""
    stride = ctx // 2
    out = np.zeros(n, np.float32)
    for s in range(0, n, stride):
        a = max(0, s + stride - ctx)
        e = min(s + stride, n)
        h = m.forward_plain(x[:, a:e], return_hidden=True)[0][0]
        k0 = s - a                                   # с какой позиции окна считаем
        for i in range(k0, e - a, 4096):
            i2 = min(i + 4096, e - a)
            lg = _head_logits(m, h[i:i2]).float()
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
    eos = _resolve_eos_id(a.model, tok)
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    if len(data) <= a.length + 2:
        raise ValueError(f"data length {len(data)} too small for length={a.length}")
    s0 = a.start if a.start >= 0 else int(np.random.default_rng(a.seed).integers(0, len(data) - a.length - 2))
    seg = data[s0:s0 + a.length + 1].astype(np.int64)
    x = torch.from_numpy(seg).to(a.device)[None]
    n = a.length - a.length % m.c.chunk
    res = {}
    for meth in a.methods:
        _sync(a.device); t0 = time.perf_counter()
        if meth == "engram":
            res[meth] = nll_engram(m, x, a.block, True)
        elif meth == "local":
            res[meth] = nll_engram(m, x, a.block, False)
        elif meth.startswith("full"):
            res[meth] = nll_full_sliding(m, x, int(meth[4:-1]) * 1024, n)
        else:
            raise ValueError(f"Unknown method: {meth}")
        _sync(a.device)
        res[meth] = res[meth][:n]
        print(json.dumps(dict(method=meth, nll=round(float(res[meth].mean()), 4), sec=round(time.perf_counter() - t0, 1))), flush=True)

    # границы книг (позиция токена eos внутри куска); предсказание eos и токена после него исключаем
    eos_pos = np.where(seg[:n + 1] == eos)[0] if eos is not None else np.array([], dtype=np.int64)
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
    bins = {}
    for k, v in res.items():
        row = []
        for i in range(nb):
            ms = mask[i * a.bin:(i + 1) * a.bin]
            row.append(float(v[i * a.bin:(i + 1) * a.bin][ms].mean()) if ms.any() else float("nan"))
        bins[k] = row
    out["bin"] = a.bin
    out["bins"] = {k: [None if not np.isfinite(b) else round(b, 4) for b in v] for k, v in bins.items()}
    ks = list(res)
    out["bin_std"] = {k: (round(float(np.nanstd(bins[k])), 4) if np.isfinite(bins[k]).any() else None) for k in ks}
    if "engram" in bins:
        for ref in ks:
            if ref != "engram":
                eb, rb = np.array(bins["engram"]), np.array(bins[ref])
                fin = np.isfinite(eb) & np.isfinite(rb)
                d = eb[fin] - rb[fin]
                out[f"engram_minus_{ref}"] = dict(
                    mean=round(float(d.mean()), 4) if d.size else None,
                    std=round(float(d.std()), 4) if d.size else None,
                    corr=_safe_corr(eb, rb),
                )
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
                e = [bk["engram"] for bk in books]; r = [bk[ref] for bk in books]
                out[f"books_corr_engram_{ref}"] = _safe_corr(e, r)
    out["book_nll_spread"] = {k: [round(float(min(bk[k] for bk in books)), 3), round(float(max(bk[k] for bk in books)), 3)] for k in ks} if books else {}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.splitext(a.out)[0] + ".npz", **res, mask=mask, pos_in_book=pos_in_book, book_id=book_id)
    print(json.dumps({k: out[k] for k in out if k not in ("bins", "books", "book_bounds")}, ensure_ascii=False), flush=True)
    print("NLLA_DONE", flush=True)


if __name__ == "__main__":
    main()
