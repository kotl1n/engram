"""
Длинный контекст (до 1M+ токенов): поиск иголок и NLL по позициям, Engram против полной модели.

Для каждой длины L — один текст из отложенных книг с K иголками «магическое число для KEY» на
глубинах 5..90%. Текст проходит префилл один раз (NLL по позициям — устойчивость за пределами 32k,
на которых обучалась модель), затем для каждой иголки из копии состояния задаётся вопрос в режиме
генерации (вопрос и ответ — по одному токену, память выбирается по текущему токену).

Варианты Engram: token (раздельное перечитывание), token_joint (совместное), oracle_joint (нужный
чанк подставлен), token_nocompact (без уплотнения позиций: sinks и перечитанные чанки на настоящих
позициях — расстояния до 1M, вне обучения модели). Полная модель — до --full_max.

  python long_ctx.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin \
      --lengths 32768 131072 524288 1048576
"""
import argparse, json, os, time
from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

from convert_hf import load
from ruler_eval import WORDS, _head_logits
from engram.qwen import QwenEngramState, qwen_step


def clone(st):
    import copy
    s2 = copy.copy(st)
    s2.cache = [dict(cc) for cc in st.cache]
    s2.wbuf, s2.tbuf = list(st.wbuf), list(st.tbuf)
    s2.rr = OrderedDict(st.rr)
    s2.jcache = OrderedDict()
    s2._shift_cache = {}
    return s2


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter"); ap.add_argument("--data", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=[32768, 131072, 524288, 1048576])
    ap.add_argument("--needles", type=int, default=10)
    ap.add_argument("--variants", nargs="+", default=["token", "token_joint", "oracle_joint", "token_nocompact"])
    ap.add_argument("--full_max", type=int, default=131072)
    ap.add_argument("--prefill_route_every", type=int, default=128); ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--reread_k", type=int, default=8); ap.add_argument("--mem_bias", default="zero")
    ap.add_argument("--no_slots", action="store_true", help="отключить слоты энграмм (только перечитывание)")
    ap.add_argument("--seed", type=int, default=3); ap.add_argument("--out")
    ap.add_argument("--window_chunks", type=int, default=32, help="точное окно: столько последних чанков (32 = ~4k токенов)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    m = load(SimpleNamespace(model=a.model, adapter=a.adapter, device=a.device, mem_bias=a.mem_bias, reread_k=a.reread_k))
    m.no_slots = a.no_slots
    m.c.window_chunks = a.window_chunks
    c = m.c
    C = c.chunk
    re_dec = c.route_every
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    enc = lambda s: tok.encode(s).ids
    data = np.memmap(a.data, dtype=np.uint32, mode="r")

    with (open(a.out, "a", encoding="utf-8") if a.out else nullcontext()) as out:
        def emit(rec):
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            if out:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()

        for L in a.lengths:
            g = np.random.default_rng([a.seed, L])
            keys = list(g.choice(WORDS, a.needles, replace=False))
            vals = [str(int(g.integers(1_000_000, 9_999_999))) for _ in keys]
            nts = [enc(f" One of the special magic numbers for {k} is: {v}. ") for k, v in zip(keys, vals)]
            n_fill = L - sum(map(len, nts))
            if n_fill <= 0:
                raise ValueError(f"L={L} too small for {a.needles} needles ({L - n_fill} tokens)")
            if len(data) <= n_fill + 1:
                raise ValueError(f"data length {len(data)} too small for n_fill={n_fill}")
            s0 = int(g.integers(0, len(data) - n_fill - 1))
            fill = data[s0:s0 + n_fill].astype(np.int64)
            depths = np.linspace(0.05, 0.9, a.needles)
            cuts = (depths * n_fill).astype(int)
            hay, npos, last = [], [], 0
            for t, cpos in zip(nts, cuts):
                hay.append(fill[last:cpos]); npos.append((sum(map(len, hay)), len(t))); hay.append(np.array(t)); last = cpos
            hay.append(fill[last:])
            hay = np.concatenate(hay)
            hay = hay[: len(hay) // C * C]                                   # префилл кратен чанку
            x = torch.from_numpy(hay).to(a.device)[None]
            Lh = x.shape[1]
            is_needle = np.zeros(Lh, bool)
            for p, n in npos:
                is_needle[p:p + n] = True
            qs = [(enc(f" What is the special magic number for {k} mentioned in the provided text? "
                       f"The special magic number for {k} mentioned in the provided text is"), enc(f" {v}")) for k, v in zip(keys, vals)]

            # ---------------- Engram: префилл
            if a.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            c.route_every = a.prefill_route_every
            st = QwenEngramState(m, 1, a.device, capacity=Lh // C + 16, rr_cache=16)
            st.compact = True
            try:
                nll = np.zeros(Lh - 1, np.float32)
                sync(a.device); t0 = time.perf_counter()
                for i in range(0, Lh, a.block):
                    lo = qwen_step(st, x[:, i:i + a.block])
                    tgt = x[0, i + 1:i + 1 + lo.shape[1]]
                    nll[i:i + len(tgt)] = F.cross_entropy(lo[0, :len(tgt)].float(), tgt, reduction="none").cpu().numpy()
                sync(a.device); t_pre = time.perf_counter() - t0
                c.route_every = re_dec
                edges = [0, 4096, 32768, 131072, 524288, 1 << 20, 1 << 21, 1 << 30]
                mask = ~is_needle[1:]
                buckets = {f"{edges[b]//1024}k-{min(edges[b+1], Lh)//1024}k": round(float(nll[edges[b]:edges[b + 1]][mask[edges[b]:edges[b + 1]]].mean()), 4)
                           for b in range(len(edges) - 1) if edges[b] < Lh - 1 and mask[edges[b]:edges[b + 1]].any()}
                emit(dict(L=Lh, model="engram", no_slots=a.no_slots, nll=round(float(nll[mask].mean()), 4), nll_by_pos=buckets,
                          prefill_s=round(t_pre, 1), prefill_tok_s=round(Lh / t_pre, 1),
                          vram_state_MB=round(st.vram_state_bytes() / 2**20, 1), store_MB=round(st.store.stored_bytes() / 2**20, 1),
                          peak_alloc_MB=round(torch.cuda.max_memory_allocated() / 2**20, 1) if a.device == "cuda" else None,
                          full_kv_would_be_MB=round(Lh * c.num_hidden_layers * 2 * c.num_key_value_heads * c.head_dim * 2 / 2**20, 1)))

                # ---------------- Engram: вопросы
                acc = {v: [] for v in a.variants}
                t_dec = {v: 0.0 for v in a.variants}
                n_dec = {v: 0 for v in a.variants}
                n_store = st.store.n
                for v in a.variants:
                    for (p, n), (q, ans) in zip(npos, qs):
                        forced = sorted({p // C, (p + n - 1) // C})
                        seq = q + ans
                        s2 = clone(st)
                        s2.route_mode = "oracle" if v.startswith("oracle") else "token"
                        s2.joint = "joint" in v
                        s2.compact = "nocompact" not in v
                        s2.rr = OrderedDict()   # изолированный кэш для честного сравнения вариантов
                        s2.forced = forced
                        pred = []
                        try:
                            sync(a.device); t1 = time.perf_counter()
                            for t in range(len(seq) - 1):          # выход после токена t предсказывает токен t+1
                                o = qwen_step(s2, torch.tensor([[seq[t]]], device=a.device))
                                if t >= len(q) - 1:
                                    pred.append(o[0, -1].argmax().item())
                            sync(a.device); t_dec[v] += time.perf_counter() - t1; n_dec[v] += len(seq) - 1
                        finally:
                            st.store.n = n_store
                            del s2
                        acc[v].append(int(pred[:len(ans)] == ans))
                emit(dict(L=Lh, model="engram", depths=[round(float(d), 2) for d in depths],
                          **{v: round(sum(r) / len(r), 3) for v, r in acc.items()},
                          by_depth={v: r for v, r in acc.items()},
                          decode_ms_tok={v: round(1000 * t_dec[v] / max(n_dec[v], 1), 2) for v in a.variants}))
            finally:
                c.route_every = re_dec
                if hasattr(st.store, "close"):
                    st.store.close()
                del st
                if a.device == "cuda":
                    torch.cuda.empty_cache()

            # ---------------- полная модель
            if Lh <= a.full_max:
                if a.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                hid = m.forward_plain(x, return_hidden=True)[0][0]
                nl = np.zeros(Lh - 1, np.float32)
                for i in range(0, Lh - 1, 4096):
                    lg = _head_logits(m, hid[i:i + 4096]).float()
                    tgt = x[0, i + 1:i + 1 + lg.shape[0]]
                    nl[i:i + len(tgt)] = F.cross_entropy(lg[:len(tgt)], tgt, reduction="none").cpu().numpy()
                del hid
                fb = {f"{edges[b]//1024}k-{min(edges[b+1], Lh)//1024}k": round(float(nl[edges[b]:edges[b + 1]][mask[edges[b]:edges[b + 1]]].mean()), 4)
                      for b in range(len(edges) - 1) if edges[b] < Lh - 1 and mask[edges[b]:edges[b + 1]].any()}
                hits = []
                for (q, ans) in qs:
                    xx = torch.cat([x, torch.tensor([q + ans], device=a.device)], 1)
                    h = m.forward_plain(xx[:, :-1], return_hidden=True)[0][0, -len(ans):]
                    hits.append(int(_head_logits(m, h).argmax(-1).tolist() == ans))
                    del h
                emit(dict(L=Lh, model="full", nll=round(float(nl[mask].mean()), 4), nll_by_pos=fb,
                          acc=round(sum(hits) / len(hits), 3), by_depth=hits,
                          peak_alloc_MB=round(torch.cuda.max_memory_allocated() / 2**20, 1) if a.device == "cuda" else None))
                if a.device == "cuda":
                    torch.cuda.empty_cache()
    print("LONG_DONE", flush=True)


if __name__ == "__main__":
    main()
