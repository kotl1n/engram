"""
Лёгкий zero-shot бенчмарк для моделей с нуля (train.py, GPT-2 BPE): выбор варианта по правдоподобию,
как в lm-evaluation-harness. HellaSwag, PIQA, ARC-Easy, Winogrande (acc / acc_norm), LAMBADA (точность
последнего слова, жадно). Последовательности дополняются справа до одной длины (causal-модель: на
предсказания паддинг не влияет), чтобы скомпилированная модель не перекомпилировалась.

  python bench_tasks.py --ckpt runs/a/state.pt runs/b/state.pt --n 500 --out bench.json
"""
import argparse, json
import numpy as np
import torch
import torch.nn.functional as F

from engram import EngramConfig, EngramLM

L = 256  # длина, до которой дополняются все примеры


def load(path, dev):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    m = EngramLM(EngramConfig(**sd["cfg"]))
    m.load_state_dict({k: v.float() for k, v in sd["model"].items()})
    m = m.to(dev).eval()
    return m, m      # последовательности короткие (256): без компиляции (у flex на коротких T падал автотюнинг)


def tasks(n, seed):
    from datasets import load_dataset
    g = np.random.default_rng(seed)
    pick = lambda ds: [ds[int(i)] for i in g.choice(len(ds), min(n, len(ds)), replace=False)]
    out = {}
    hs = pick(load_dataset("Rowan/hellaswag", split="validation"))
    out["hellaswag"] = [(e["activity_label"] + ": " + e["ctx"], [" " + c for c in e["endings"]], int(e["label"])) for e in hs]
    pq = pick(load_dataset("baber/piqa", split="validation"))
    out["piqa"] = [("Question: " + e["goal"] + "\nAnswer:", [" " + e["sol1"], " " + e["sol2"]], int(e["label"])) for e in pq]
    arc = pick(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"))
    out["arc_easy"] = [("Question: " + e["question"] + "\nAnswer:", [" " + t for t in e["choices"]["text"]],
                        e["choices"]["label"].index(e["answerKey"])) for e in arc]
    wg = pick(load_dataset("allenai/winogrande", "winogrande_xl", split="validation"))
    wgi = []
    for e in wg:   # частичная оценка: контекст с подставленным вариантом, считаем правдоподобие продолжения
        i = e["sentence"].index("_")
        pre = e["sentence"][:i]
        rest = e["sentence"][i + 1:].strip()
        if rest:
            post = rest if rest[0] in ".,!?;:'\")" else " " + rest
            wgi.append(([(pre + e["option1"], post), (pre + e["option2"], post)], int(e["answer"]) - 1))
        else:
            ctx_pre = pre.rstrip()
            wgi.append(([(ctx_pre, " " + e["option1"]), (ctx_pre, " " + e["option2"])], int(e["answer"]) - 1))
    out["winogrande"] = wgi
    lb = pick(load_dataset("EleutherAI/lambada_openai", "default", split="test"))
    out["lambada"] = [(e["text"].rsplit(" ", 1)[0], " " + e["text"].rsplit(" ", 1)[1]) for e in lb]
    return out


@torch.no_grad()
def score(f, enc, pairs, dev):
    """pairs: [(context, continuation)] -> [(сумма logp продолжения, число токенов, жадно ли угадано)]"""
    res = []
    for b in range(0, len(pairs), 32):
        rows, spans = [], []
        for ctx, cont in pairs[b:b + 32]:
            c, x = enc.encode_ordinary(ctx), enc.encode_ordinary(cont)
            if len(x) > L:
                raise ValueError(f"Continuation length {len(x)} exceeds max L={L}")
            if not c:
                c = [enc.eot_token]
            c = c[-(L + 1 - len(x)):]
            ids = c + x
            s = len(c)
            rows.append(ids + [0] * (L + 1 - len(ids))); spans.append((s, len(ids)))
        t = torch.tensor(rows, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lo, _ = f(t[:, :-1])
        lp = F.log_softmax(lo.float(), -1)
        for r, (s, e) in enumerate(spans):
            tgt = t[r, s:e]
            pr = lp[r, s - 1:e - 1]
            res.append((pr.gather(-1, tgt[:, None]).sum().item(), e - s, bool((pr.argmax(-1) == tgt).all())))
    return res


def run(f, enc, T, dev):
    out = {}
    for name in ("hellaswag", "piqa", "arc_easy"):
        ex = T[name]
        flat = [(c, o) for c, opts, _ in ex for o in opts]
        sc = score(f, enc, flat, dev)
        acc = accn = k = 0
        for c, opts, y in ex:
            s = sc[k:k + len(opts)]; k += len(opts)
            acc += int(np.argmax([v[0] for v in s]) == y)
            accn += int(np.argmax([v[0] / max(1, len((o[1:] if o.startswith(" ") else o).encode()))
                                   for v, o in zip(s, opts)]) == y)
        out[name] = dict(acc=round(acc / len(ex), 3), acc_norm=round(accn / len(ex), 3))
    ex = T["winogrande"]
    sc = score(f, enc, [pair for pairs, _ in ex for pair in pairs], dev)
    out["winogrande"] = dict(acc=round(np.mean([int(np.argmax([sc[2 * i][0], sc[2 * i + 1][0]]) == y)
                                                for i, (_, y) in enumerate(ex)]), 3))
    sc = score(f, enc, T["lambada"], dev)
    out["lambada"] = dict(acc=round(np.mean([v[2] for v in sc]), 3), ppl=round(float(np.exp(-np.sum([v[0] for v in sc]) / np.sum([v[1] for v in sc]))), 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True); ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    T = tasks(a.n, a.seed)
    res = {}
    for ck in a.ckpt:
        m, f = load(ck, a.device)
        r = run(f, enc, T, a.device)
        r["params_M"] = round(m.num_params() / 1e6, 1); r["mode"] = m.cfg.mode
        res[ck] = r
        print(json.dumps({ck: r}), flush=True)
        del m, f
        if a.device == "cuda":
            torch.cuda.empty_cache()
        torch._dynamo.reset()
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
