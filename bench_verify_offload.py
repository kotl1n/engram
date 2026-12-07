"""Exact FP64 attention and pretrained logit checks, runnable on CPU without training."""

import argparse
import json
import time
from pathlib import Path

import torch

from bench_1m import compare_logits
from engram.hf_offload import OffloadCache, OffloadLayer, Options, cache_argument, prefill

@torch.inference_mode()
def check_attention(n):
    torch.manual_seed(987)
    c, w, s, k, d = 32, 32, 1, 256, 128
    query = torch.randn(1, 2, 1, d)
    query[:, 1] = query[:, 0] + 0.3 * query[:, 1]
    keys = torch.randn(1, 1, n, d)
    values = torch.randn_like(keys)
    needle = n // 3
    keys[0, 0, needle] += query[0, 0, 0] * 1.65
    values[0, 0, needle] += 2
    weights = (query[0, :, 0].double() @ keys[0, 0].double().T * d**-0.5).softmax(-1)
    exact = weights @ values[0, 0].double()
    n_archive = n // c - w
    result = {}

    def measure(choice):
        keep = torch.zeros(n // c, dtype=torch.bool)
        keep[:s], keep[n_archive:] = True, True
        keep[choice] = True
        tokens = keep.repeat_interleave(c)
        weights_kept = weights[:, tokens]
        mass = weights_kept.sum(-1)
        out = (weights_kept @ values[0, 0, tokens].double()) / mass[:, None]
        return dict(mass=float(mass.mean()), rel_l2=float((out-exact).norm()/exact.norm()),
                    needle=bool(tokens[needle]))
    chunk_weights = weights.unflatten(1, (-1, c)).sum(-1).sum(0)
    best = chunk_weights[s:n_archive].topk(k).indices + s
    result["mass_oracle"] = measure(best)
    flat = None
    for hierarchy in (0, -1):
        layer = OffloadLayer(Options(chunk=c, window_chunks=w, sel_k=k, sink_chunks=s,
                                    summary_group=hierarchy, summary_top_groups=8, capacity=n), 0)
        layer.update(keys, values)
        layer.compact(shrink=True)
        chosen, valid = layer.select(query, torch.tensor([n_archive]), d**-0.5)
        assert valid.all()
        chosen = chosen.flatten()
        stats = measure(chosen)
        if flat is None:
            flat = chosen
        else:
            stats["flat_overlap"] = float(torch.isin(chosen, flat).float().mean())
            stats["coarse_chunks"] = layer.coarse.length
        result["quest" if not hierarchy else "hierarchy"] = stats
    print(json.dumps(dict(ctx=n, **result)), flush=True)

@torch.inference_mode()
def check_model(name, context, cases):
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="sdpa").eval()
    tokenizer = AutoTokenizer.from_pretrained(name)
    steps = 12
    repo = Path(__file__).resolve().parent
    # Use repository prose as the fixed input for this revision.
    text = (repo.joinpath("README.md").read_text() + "\n" + repo.joinpath("RESULTS.md").read_text()) * 2
    ids = torch.tensor(tokenizer(text, add_special_tokens=False).input_ids[:context + steps])[None]
    prompt, answer = ids.split((context, steps), dim=1)

    def run(case, **options):
        start = time.perf_counter()
        model.set_attn_implementation("sdpa")
        if options:
            cache = OffloadCache(model, chunk=32, window_chunks=8, capacity=context, page_chunks=32, **options)
            last = prefill(model, prompt, cache, step=512)
        else:
            cache = DynamicCache(config=model.config)
            last = model(prompt, **cache_argument(model, cache), use_cache=True, logits_to_keep=1).logits[:, -1]
        logits = [last]
        print(json.dumps(dict(case=case, prefill_s=round(time.perf_counter() - start, 2))), flush=True)
        cache_kw = cache_argument(model, cache)
        for step in range(steps):
            token = answer[:, step:step + 1]
            logits.append(model(token, **cache_kw, use_cache=True, logits_to_keep=1).logits[:, -1])
        return torch.stack(logits)

    reference = run("sdpa")
    choices = [
        ("exact_paged", dict(mode="full")),
        ("full_int8", dict(mode="full", kv_int8=True)),
        ("sparse_k16", dict(sel_k=16, prefill_block=128)),
        ("sparse_k64", dict(sel_k=64, prefill_block=128)),
    ]
    for case, options in choices:
        if cases and case not in cases:
            continue
        logits = run(case, **options)
        print(json.dumps(dict(case=case, ctx=context, **compare_logits(reference, logits, answer))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="*", default=[131072, 262144])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--model", help="optional Transformers checkpoint, e.g. Qwen/Qwen3-0.6B")
    ap.add_argument("--model_ctx", type=int, default=4096)
    ap.add_argument("--model_cases", nargs="+", choices=["exact_paged", "full_int8", "sparse_k16", "sparse_k64"])
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for n in args.ctx:
        check_attention(n)
    if args.model:
        check_model(args.model, args.model_ctx, args.model_cases)


if __name__ == "__main__":
    main()
