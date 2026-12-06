"""
Контекст до 1M на одной GPU: префилл кусками с кэшем на CPU (engram.hf_offload.prefill), затем генерация с выбором
чанков (кэш слотов на GPU). Печатает время префилла, пик памяти GPU, RSS процесса, мс/токен и passkey.

    python bench_1m.py --ctx 262144 1048576 --n 3 --sum_bf16
"""
import argparse, json, os, time
import numpy as np
import torch
from transformers import DynamicCache

from bench_offload import load, reset
from engram.hf_offload import prefill


def rss_gb():
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS"):
                return int(ln.split()[1]) / 2**20
    return 0.0


@torch.no_grad()
def run(m, ids, steps, a):
    reset(m)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    cache = DynamicCache(config=m.config)
    t0 = time.time()
    last = prefill(m, ids, cache, step=a.step, chunk=a.chunk, window_chunks=a.window, sel_k=a.sel_k,
                   score="pool" if a.pool else "quest", pool=a.pool, gpu_slots=a.slots_mult * a.sel_k,
                   sum_dtype=torch.bfloat16 if a.sum_bf16 else torch.float32, capacity=ids.shape[1] + steps + 64)
    torch.cuda.synchronize()
    pre_s, pre_peak = time.time() - t0, torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.reset_peak_memory_stats()
    nxt, toks, t1 = last[:, None].argmax(-1), [], None
    for i in range(steps):
        if i == a.warm:
            torch.cuda.synchronize(); t1 = time.time()
        toks.append(nxt.item())
        nxt = m(nxt, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    ms = (time.time() - t1) / (steps - a.warm) * 1000 if steps > a.warm else 0.0
    res = dict(prefill_s=round(pre_s, 1), prefill_peak_gb=round(pre_peak, 1),
               decode_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1),
               cache_gpu_gb=round(torch.cuda.memory_allocated() / 2**30 - a.weights_gb, 1), rss_gb=round(rss_gb(), 1),
               ms_per_token=round(ms, 1))
    sts = [mod._off for mod in m.modules() if "tot" in getattr(mod, "_off", {})]
    if sts and sum(x["tot"] for x in sts):
        res["miss_rate"] = round(sum(x["miss"] for x in sts) / sum(x["tot"] for x in sts), 3)
    del cache, last
    reset(m); torch.cuda.empty_cache()
    return toks, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--pool")
    ap.add_argument("--ctx", type=int, nargs="+", default=[262144, 1048576])
    ap.add_argument("--n", type=int, default=3, help="passkey на последнем ctx")
    ap.add_argument("--steps", type=int, default=40); ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--step", type=int, default=32768, help="длина куска префилла")
    ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--sel_k", type=int, default=256); ap.add_argument("--slots_mult", type=int, default=2)
    ap.add_argument("--sum_bf16", action="store_true")
    ap.add_argument("--hay_dir", default="/root/w"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = load(a.model, max(a.ctx))
    a.weights_gb = torch.cuda.memory_allocated() / 2**30
    print(json.dumps(dict(kind="weights", gb=round(a.weights_gb, 1))), flush=True)
    for ctx in a.ctx:
        ids = torch.randint(100, 50000, (1, ctx), device="cuda")
        _, res = run(m, ids, a.steps, a)
        print(json.dumps(dict(kind="speed", ctx=ctx, **res)), flush=True)
    if a.n:
        from tokenizers import Tokenizer
        from huggingface_hub import snapshot_download
        import ruler_eval
        from hf_kvsel_eval import haystack
        tok = Tokenizer.from_file(os.path.join(snapshot_download(a.model), "tokenizer.json"))
        ctx = max(a.ctx)
        data = haystack(tok, max(6_000_000, 2 * ctx), a.hay_dir, split="validation")
        g = np.random.default_rng([a.seed, ctx])
        b = ruler_eval.Builder(tok, data, g)
        ok = 0
        for i in range(a.n):
            seq, a0, spans, _ = ruler_eval.task("passkey", b, ctx, g)
            gold = seq[a0:a0 + spans[-1][1]]
            toks, res = run(m, torch.tensor(seq[:a0], device="cuda")[None], len(gold) + 1, argparse.Namespace(**{**vars(a), "warm": 0}))
            ok += int(list(toks[:len(gold)]) == list(gold))
            print(json.dumps(dict(kind="passkey", ctx=ctx, i=i, ok=ok, **res)), flush=True)
        print(json.dumps(dict(kind="passkey_total", ctx=ctx, n=a.n, acc=ok / a.n)), flush=True)


if __name__ == "__main__":
    main()
