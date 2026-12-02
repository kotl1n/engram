"""
RULER-подобные задачи (ruler_eval.py) на моделях, обученных с нуля на PG19 (train.py, GPT-2 BPE):
full / local / engram / engram + перечитывание. Тест архитектуры без эффектов преобразования.

  python ruler_scratch.py --ckpt runs/pg19_full/ckpt.pt runs/pg19_engram/ckpt.pt --data data/pg19_val.bin --ctx 2048 4096
"""
import argparse, json, time
import numpy as np
import torch

from engram import EngramConfig, EngramLM
import ruler_eval
from ruler_eval import Builder, task


class Tok:
    def __init__(self):
        import tiktoken
        self.e = tiktoken.get_encoding("gpt2")

    def encode(self, s):
        class R: pass
        r = R(); r.ids = self.e.encode_ordinary(s)
        return r


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[2048, 4096]); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tasks", nargs="+", default=["passkey", "niah_single", "niah_multikey", "niah_multivalue", "niah_multiquery", "vt"])
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--out")
    ap.add_argument("--simple", action="store_true", help="значения и имена из одного токена")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    tok = Tok()
    if a.simple:
        import ruler_eval
        ruler_eval.set_simple(tok.e.encode_ordinary)
    data = np.memmap(a.data, dtype=np.uint16, mode="r")
    models = {}
    for p in a.ckpt:
        ck = torch.load(p, map_location=a.device)
        m = EngramLM(EngramConfig(**ck["cfg"])).to(a.device)
        m.load_state_dict(ck["model"])
        m = m.to(torch.bfloat16 if a.device == "cuda" else torch.float32).eval()
        if m.cfg.attn_impl == "flex" and a.device == "cuda":   # flex без компиляции материализует T×T (OOM на 32k)
            m.forward = torch.compile(m.forward, dynamic=False)
        name = ck["cfg"]["mode"] + ("+reread" if ck["cfg"].get("reread_k", 0) and ck["cfg"]["mode"] == "engram" else "")
        models[name] = m
    out = open(a.out, "a") if a.out else None
    rows = []
    for ctx in a.ctx:
        for tname in a.tasks:
            g = np.random.default_rng([a.seed, ctx, a.tasks.index(tname)])
            b = Builder(tok, data, g)
            acc = {k: 0.0 for k in models}
            t0 = time.time()
            for _ in range(a.n):
                seq, a0, spans, _ = task(tname, b, ctx, g)
                x = torch.tensor(seq, device=a.device)[None]
                end = a0 + spans[-1][1]
                gold = seq[a0:end]
                for k, m in models.items():
                    pred = m(x)[0][0, a0 - 1:end - 1].argmax(-1).tolist()
                    acc[k] += sum(pred[s:e] == gold[s:e] for s, e in spans) / len(spans)
            rec = dict(task=tname, ctx=ctx, n=a.n, **{k: round(v / a.n, 3) for k, v in acc.items()}, sec=round(time.time() - t0, 1))
            print(json.dumps(rec), flush=True)
            if out:
                out.write(json.dumps(rec) + "\n"); out.flush()
            rows.append(rec)
    print("\n| задача | ctx | " + " | ".join(models) + " |")
    print("|---|---|" + "---|" * len(models))
    for r in rows:
        print(f"| {r['task']} | {r['ctx']} | " + " | ".join(f"{r[k]:.2f}" for k in models) + " |")
    print("RULER_DONE", flush=True)


if __name__ == "__main__":
    main()
