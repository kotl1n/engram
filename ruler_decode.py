"""
RULER-подобные задачи в режиме генерации: текст до вопроса — префилл (обычный выбор памяти), затем
последние --tail токенов промпта (вопрос) и токены ответа идут по одному с выбором памяти:
  lag    — роутер по последнему токену предыдущего блока (как раньше)
  token  — роутер по текущему токену
  quest  — без роутера: каждый слой >= W выбирает reread_k чанков своими запросами внимания по
           сводкам ключей чанков (min/max), K/V чанков — из хранилища префилла (kv_store)
  oracle — чанки с нужными иголками ставятся первыми
Слоты энграмм при выборе по токену отключены (суффикс _slots включает). Суффикс _joint — совместное
перечитывание выбранных чанков (пересчёт по id токенов при смене набора). Полная модель — эталон.

  python ruler_decode.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 20
"""
import argparse, copy, json, os, time
from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
import torch

from convert_hf import load
from ruler_eval import Builder, task, _head_logits
from engram.qwen import QwenEngramState, qwen_step


def clone(st):
    """Копия состояния после префилла (хранилища общие: на время ответа новые чанки не нужны)."""
    s2 = copy.copy(st)
    s2.cache = [dict(cc) for cc in st.cache]
    s2.wbuf, s2.tbuf = list(st.wbuf), list(st.tbuf)
    s2.rr = OrderedDict(st.rr)
    s2.ksum = list(st.ksum)
    return s2


def _sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter"); ap.add_argument("--data", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096]); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tasks", nargs="+", default=["niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt"])
    ap.add_argument("--variants", nargs="+", default=["full", "lag", "lag_slots", "token", "token_slots", "quest", "oracle"])
    ap.add_argument("--mem_bias"); ap.add_argument("--reread_k", type=int); ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--window_chunks", type=int, default=32, help="точное окно: столько последних чанков (32 = ~4k токенов)")
    ap.add_argument("--kv_store", default="auto", choices=["auto", "none", "ram"],
                    help="хранилище K/V для quest/reread (auto: ram только если в --variants есть quest)")
    ap.add_argument("--tail", type=int, default=48,
                    help="сколько токенов перед ответом (вопрос) тоже идут по одному с выбором памяти по токену")
    ap.add_argument("--seed", type=int, default=11); ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    for v in a.variants:
        if v == "full":
            continue
        rm = v.replace("_slots", "").replace("_joint", "")
        if rm not in ("lag", "token", "oracle", "quest"):
            raise ValueError(f"Unknown variant: {v}")
    from tokenizers import Tokenizer
    m = load(SimpleNamespace(model=a.model, adapter=a.adapter, device=a.device, mem_bias=a.mem_bias, reread_k=a.reread_k))
    has_quest = any(v.replace("_slots", "").replace("_joint", "") == "quest" for v in a.variants)
    if has_quest and m.c.reread_k <= 0:
        raise ValueError("quest variant requires reread_k > 0")
    use_kv = "ram" if (a.kv_store == "ram" or (a.kv_store == "auto" and has_quest)) else None
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    data = np.memmap(a.data, dtype=np.uint32, mode="r")
    m.c.window_chunks = a.window_chunks
    C = m.c.chunk
    rows = []
    with (open(a.out, "a", encoding="utf-8") if a.out else nullcontext()) as out:
        for ctx in a.ctx:
            for tname in a.tasks:
                g = np.random.default_rng([a.seed, ctx, a.tasks.index(tname)])
                b = Builder(tok, data, g)
                acc = {v: 0.0 for v in a.variants}
                _sync(a.device); t0 = time.perf_counter()
                for _ in range(a.n):
                    seq, a0, spans, pos = task(tname, b, ctx, g, split="eval")
                    end = a0 + spans[-1][1]
                    gold = seq[a0:end]
                    forced = sorted({p // C for s, e, need in pos if need for p in (s, e - 1)})
                    x = torch.tensor(seq, device=a.device)[None]
                    if "full" in acc:
                        hid = m.forward_plain(x[:, :end], return_hidden=True)[0]
                        pred = _head_logits(m, hid[0, a0 - 1:end - 1]).argmax(-1).tolist()
                        acc["full"] += sum(pred[s:e] == gold[s:e] for s, e in spans) / len(spans)
                        del hid
                    m.no_slots = False
                    st = QwenEngramState(m, 1, a.device, capacity=ctx // C + 8, rr_cache=64, kv_store=use_kv)
                    try:
                        p0 = max(0, a0 - 1 - a.tail)      # дальше — по одному токену с выбором памяти по варианту
                        for i in range(0, p0, a.block):
                            qwen_step(st, x[:, i:min(i + a.block, p0)])
                        for v in a.variants:
                            if v == "full":
                                continue
                            s2 = clone(st)
                            s2.route_mode = v.replace("_slots", "").replace("_joint", "")
                            s2.joint = "_joint" in v
                            s2.jcache = OrderedDict()
                            s2.forced = forced
                            m.no_slots = "_slots" not in v
                            n_store = st.store.n
                            n_kv = st.kv.n if st.kv is not None else 0
                            pred = []
                            try:
                                for t in range(p0, end - 1):
                                    o = qwen_step(s2, x[:, t:t + 1])[0, -1].argmax().item()
                                    if t >= a0 - 1:
                                        pred.append(o)
                            finally:
                                st.store.n = n_store
                                if st.kv is not None:
                                    st.kv.n = n_kv
                                    del st.kv.mem[n_kv:]
                                del s2
                            acc[v] += sum(pred[s:e] == gold[s:e] for s, e in spans) / len(spans)
                    finally:
                        m.no_slots = False
                        if st.kv is not None and hasattr(st.kv, "close"):
                            st.kv.close()
                        del st
                        if a.device == "cuda":
                            torch.cuda.empty_cache()
                _sync(a.device)
                rec = dict(task=tname, ctx=ctx, n=a.n, reread_k=m.c.reread_k, mem_bias=m.c.mem_bias,
                           **{k: round(v / a.n, 3) for k, v in acc.items()}, sec=round(time.perf_counter() - t0, 1))
                print(json.dumps(rec), flush=True)
                if out:
                    out.write(json.dumps(rec) + "\n"); out.flush()
                rows.append(rec)
    print("\n| задача | ctx | " + " | ".join(a.variants) + " |")
    print("|---|---|" + "---|" * len(a.variants))
    for r in rows:
        print(f"| {r['task']} | {r['ctx']} | " + " | ".join(f"{r[v]:.2f}" for v in a.variants) + " |")
    print("DECODE_DONE", flush=True)


if __name__ == "__main__":
    main()
