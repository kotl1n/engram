"""
Контекст до 1M на одной GPU: префилл кусками с кэшем на CPU (engram.hf_offload.prefill), затем генерация с выбором
чанков (кэш слотов на GPU). Печатает время префилла, пик памяти GPU, RSS процесса, мс/токен и passkey.

    python bench_1m.py --ctx 262144 1048576 --n 3 --sum_bf16
"""
import argparse, json, os, time
import numpy as np
import torch

from bench_offload import load, reset
from engram.hf_offload import OffloadCache, cache_argument, prefill, slot_miss_rate


def rss_gb():
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS"):
                return int(ln.split()[1]) / 2**20
    return 0.0


@torch.inference_mode()
def run(m, ids, steps, a, *, reference=False, forced=None):
    reset(m)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    starting_bytes = torch.cuda.memory_allocated()
    cache = OffloadCache(
        m, chunk=a.chunk, window_chunks=a.window, sel_k=a.sel_k, capacity=ids.shape[1] + steps,
        mode="full" if reference else "sparse",
        score="pool" if a.pool and not reference else "quest", pool=None if reference else a.pool,
        gpu_slots=0 if reference else a.slots_mult * a.sel_k,
        sum_dtype=torch.bfloat16 if a.sum_bf16 else torch.float32,
        prefill_block=0 if reference else a.prefill_block,
        kv_int8=a.kv_int8 and not reference, kv_bits=0 if reference else a.kv_bits,
        summary_bits=0 if reference else a.summary_bits, mapped_decode=a.mapped_decode and not reference,
        summary_group=0 if reference else a.summary_group, summary_top_groups=a.summary_top_groups,
        spill_directory=None if reference else a.spill_directory, ram_pages=a.ram_pages,
    )
    cache_kw = cache_argument(m, cache)
    t0 = time.perf_counter()
    last = prefill(m, ids, cache, step=a.step)
    torch.cuda.synchronize()
    pre_s, pre_peak = time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**30
    pre_reserved = torch.cuda.max_memory_reserved() / 2**30
    torch.cuda.reset_peak_memory_stats()
    nxt, toks, t1 = last.argmax(-1, keepdim=True), [], None
    track = a.compare_full and (reference or forced is not None)
    logits = [last] if track else []
    for i in range(steps):
        if i == a.warm:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        if forced is not None:
            nxt = forced[:, i:i + 1]
        toks.append(nxt)
        out = m(nxt, **cache_kw, use_cache=True, logits_to_keep=1).logits[:, -1]
        if track:
            logits.append(out)
        nxt = out.argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t1) / (steps - a.warm) * 1000 if t1 is not None else None
    trace_bytes = sum(x.untyped_storage().nbytes() for x in logits) if track else (
        last.untyped_storage().nbytes() + (out.untyped_storage().nbytes() if steps else 0)
    )
    res = dict(prefill_s=round(pre_s, 2), prefill_peak_gib=round(pre_peak, 2),
               prefill_reserved_gib=round(pre_reserved, 2),
               decode_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
               cache_gpu_gib=round((torch.cuda.memory_allocated() - starting_bytes - trace_bytes) / 2**30, 2),
               rss_gib=round(rss_gb(), 2), ms_per_token=None if ms is None else round(ms, 2))
    rate = slot_miss_rate(cache)
    if rate is not None:
        res["miss_rate"] = round(rate, 3)
    tokens = torch.cat(toks, dim=-1) if toks else ids[:, :0]
    del cache, cache_kw
    reset(m)
    return tokens, res, torch.stack(logits) if track else None


def compare_logits(exact, sparse, tokens):
    reference, approx = exact.float().log_softmax(-1), sparse.float().log_softmax(-1)
    stats = dict(max_abs_logit_error=float((exact.float() - sparse.float()).abs().max()),
                 mean_kl=float((reference.exp() * (reference - approx)).sum(-1).mean()),
                 top1_agreement=float((reference.argmax(-1) == approx.argmax(-1)).float().mean()))
    if tokens.numel():
        index = tokens.T.unsqueeze(-1)
        stats["delta_nll"] = float((reference[:-1].gather(-1, index) - approx[:-1].gather(-1, index)).mean())
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--pool")
    ap.add_argument("--ctx", type=int, nargs="+", default=[262144, 1048576])
    ap.add_argument("--n", type=int, default=3, help="passkey на последнем ctx")
    ap.add_argument("--steps", type=int, default=40); ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--step", type=int, default=32768, help="длина куска префилла")
    ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--sel_k", type=int, default=256); ap.add_argument("--slots_mult", type=int, default=2)
    ap.add_argument("--prefill_block", type=int, default=0, help="query block size, 0 uses exact prefill")
    ap.add_argument("--kv_int8", action="store_true")
    ap.add_argument("--kv_bits", type=int, default=0, help="0 native, 8, 4, 2")
    ap.add_argument("--summary_bits", type=int, default=0, help="Quest bounds in 8 or 4 bits")
    ap.add_argument("--mapped_decode", action="store_true")
    ap.add_argument("--summary_group", type=int, default=0, help="-1 adaptive, 0 flat, or fixed coarse size")
    ap.add_argument("--summary_top_groups", type=int, default=8)
    ap.add_argument("--spill_directory")
    ap.add_argument("--ram_pages", type=int, default=0)
    ap.add_argument("--compare_full", action="store_true", help="force the same decode tokens as streamed full attention")
    ap.add_argument("--sum_bf16", action="store_true")
    ap.add_argument("--hay_dir", default="/root/w"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = load(a.model, max(a.ctx))
    a.weights_gb = torch.cuda.memory_allocated() / 2**30
    print(json.dumps(dict(kind="weights", gb=round(a.weights_gb, 1))), flush=True)
    for ctx in a.ctx:
        ids = torch.randint(100, 50000, (1, ctx), device="cuda")
        forced = exact = None
        if a.compare_full:
            forced, baseline, exact = run(m, ids, a.steps, a, reference=True)
            print(json.dumps(dict(kind="full", ctx=ctx, **baseline)), flush=True)
        _, res, sparse = run(m, ids, a.steps, a, forced=forced)
        print(json.dumps(dict(kind="speed", ctx=ctx, **res)), flush=True)
        if a.compare_full:
            print(json.dumps(dict(kind="comparison", ctx=ctx, **compare_logits(exact, sparse, forced))), flush=True)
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
            toks, res, _ = run(m, torch.tensor(seq[:a0], device="cuda")[None], len(gold) + 1, argparse.Namespace(**{**vars(a), "warm": 0}))
            ok += int(toks[0, :len(gold)].tolist() == list(gold))
            print(json.dumps(dict(kind="passkey", ctx=ctx, i=i, ok=ok, **res)), flush=True)
        print(json.dumps(dict(kind="passkey_total", ctx=ctx, n=a.n, acc=ok / a.n)), flush=True)


if __name__ == "__main__":
    main()
