"""
Пилот kvsel на готовой модели HF (без обучения): полное внимание против kvsel на одинаковых задачах.

  - NLL по позициям на длинных книгах PG19 (токенизатор модели);
  - RULER-подобные задачи (ruler_eval.task): passkey, ключи/значения, цепочка переменных; жадная точность ответа.

  python hf_kvsel_eval.py --model prism-ml/Ternary-Bonsai-4B-unpacked --ctx 4096 16384 32768 \\
      --variants full w16k8 w16k16 --n 20 --out pilot.jsonl
Вариант wXkY[q|p][g|h][cN][mP]: окно X чанков по N (64), добор Y чанков на токен (sink — 1 чанк); q — выбор по Quest (min/max K), p — обученный (--pool); g — свой выбор у каждой KV-группы, h — у каждой головы; mP — оценка чанка по лучшему из P кусков (только без q/p; например w16k8hm4).
"""
import argparse, json, os, re, time
import numpy as np
import torch

from engram.hf_kvsel import enable, disable
import ruler_eval
from ruler_eval import Builder, task


TASKS = ["passkey", "niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt"]   # seed задачи — индекс здесь


def haystack(tok, n_tokens, cache_dir, split="validation"):
    """Токены книг PG19 подряд. Кэш различает сплит и токенизатор (хеш словаря)."""
    import hashlib
    h = hashlib.sha1(tok.to_str().encode()).hexdigest()[:10]
    cache = os.path.join(cache_dir, f"pg19_{split}_{h}_{n_tokens}.u32")
    if os.path.exists(cache):
        return np.fromfile(cache, dtype=np.uint32)
    from datasets import load_dataset
    ids = []
    for ex in load_dataset("emozilla/pg19", split=split, streaming=True):
        ids.extend(tok.encode(ex["text"]).ids)
        if len(ids) >= n_tokens:
            break
    a = np.array(ids[:n_tokens], dtype=np.uint32)
    a.tofile(cache)
    return a


def set_variant(m, v):
    if v == "full":
        disable(m)
        return
    w, k, qs, gs, c, parts = re.match(r"w(\d+)k(\d+)([qp]?)([gh]?)(?:c(\d+))?(?:m(\d+))?$", v).groups()
    enable(m, chunk=int(c or 64), window_chunks=int(w), sel_k=int(k), sink_chunks=1,
           score={"q": "quest", "p": "pool", "": "mean"}[qs], per_group="head" if gs == "h" else gs == "g", pool=POOL[0],
           parts=int(parts or 1))


POOL = [None]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ctx", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--variants", nargs="+", default=["full", "w16k8"]); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tasks", nargs="+", default=["passkey", "niah_single", "niah_multikey", "niah_multivalue",
                                                   "niah_multiquery", "vt"])
    ap.add_argument("--nll_docs", type=int, default=4); ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out"); ap.add_argument("--simple", action="store_true")
    ap.add_argument("--pool", help="файл обученного выбора (hf_selector_train.py) для вариантов с p")
    a = ap.parse_args()
    if a.pool:
        POOL[0] = torch.load(a.pool, map_location="cpu")
    from transformers import AutoModelForCausalLM
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    path = a.model if os.path.isdir(a.model) else snapshot_download(a.model)
    tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    data = haystack(tok, 3_000_000, os.path.dirname(os.path.abspath(a.out or ".")))
    if a.simple:
        ruler_eval.set_simple(lambda s: tok.encode(s).ids)
    out = open(a.out, "a") if a.out else None

    def emit(rec):
        print(json.dumps(rec), flush=True)
        if out:
            out.write(json.dumps(rec) + "\n"); out.flush()

    edges = [0, 1024, 4096, 16384, 65536, 1 << 30]
    for ctx in a.ctx:
        # NLL по позициям
        g = np.random.default_rng([a.seed, ctx])
        starts = g.integers(0, len(data) - ctx - 1, a.nll_docs)
        for v in a.variants:
            set_variant(m, v)
            s = np.zeros(len(edges) - 1); c = np.zeros(len(edges) - 1)
            t0 = time.time()
            for st in starts:
                x = torch.tensor(data[st:st + ctx + 1].astype(np.int64), device="cuda")[None]
                h = m.model(x[:, :-1]).last_hidden_state[0]           # логиты по кускам: 32k × словарь не влезают
                nll = torch.cat([torch.nn.functional.cross_entropy(m.lm_head(h[i:i + 2048]).float(), x[0, 1 + i:1 + i + 2048],
                                                                   reduction="none") for i in range(0, ctx, 2048)]).cpu().numpy()
                for i in range(len(edges) - 1):
                    seg = nll[edges[i]:edges[i + 1]]
                    s[i] += seg.sum(); c[i] += len(seg)
            emit(dict(kind="nll", ctx=ctx, variant=v, sec=round(time.time() - t0, 1),
                      **{f"{edges[i]}-{edges[i+1]}": round(s[i] / c[i], 4) for i in range(len(edges) - 1) if c[i]}))
        # поиск
        for tname in a.tasks:
            accs, per = {}, {}
            for v in a.variants:
                set_variant(m, v)
                g = np.random.default_rng([a.seed, ctx, TASKS.index(tname)])   # не зависит от порядка --tasks
                b = Builder(tok, data, g)
                acc, per[v] = 0.0, []
                for _ in range(a.n):
                    seq, a0, spans, _ = task(tname, b, ctx, g)
                    x = torch.tensor(seq, device="cuda")[None]
                    end = a0 + spans[-1][1]
                    gold = seq[a0:end]
                    pred = m(x[:, :end], logits_to_keep=end - a0 + 1).logits[0, :-1].argmax(-1).tolist()
                    sc = sum(pred[s_:e_] == gold[s_:e_] for s_, e_ in spans) / len(spans)
                    acc += sc; per[v].append(round(sc, 3))
                accs[v] = round(acc / a.n, 3)
            emit(dict(kind="ruler", task=tname, ctx=ctx, n=a.n, **accs, per=per))     # per — по вопросам, для парных сравнений
    print("PILOT_DONE", flush=True)


if __name__ == "__main__":
    main()
