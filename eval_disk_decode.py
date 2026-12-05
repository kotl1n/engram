"""Paired teacher-forced niah_multiquery on the same prompt and answer tokens."""
import argparse
import json
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, DynamicCache

from engram.disk_decode import disk_decode
from engram.hf_kvsel import grow_cache
from ruler_eval import Builder, task


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="local Qwen3 checkpoint directory")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="UTF-8 haystack, longer than context")
    source.add_argument("--tokens", help="uint32 haystack for this tokenizer, e.g. hf_kvsel_eval PG19 cache")
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--epsilon", type=float, default=.01)
    p.add_argument("--directory", default=None)
    p.add_argument("--grow-cache", action="store_true", help="reserve suffix slots in the full SDPA baseline")
    p.add_argument("--disk-keys", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    a = p.parse_args()
    tokenizer = Tokenizer.from_file(a.model + "/tokenizer.json")
    if a.tokens:
        data = np.memmap(a.tokens, dtype=np.uint32, mode="r")
    else:
        with open(a.text) as f:
            data = np.array(tokenizer.encode(f.read()).ids)
    rng = np.random.default_rng([21, a.ctx, 4])
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                                attn_implementation="sdpa").to(a.device).eval()
    def clock():
        if torch.device(a.device).type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    for trial in range(a.n):
        seq, a0, spans, _ = task("niah_multiquery", Builder(tokenizer, data, rng), a.ctx, rng)
        ids = torch.tensor(seq, device=a.device)[None]
        # Route the last question tokens too. Both backends see identical teacher-forced inputs.
        start = a0 - 4
        def run(step):
            t = clock()
            y = step(ids[:, :start])
            pre = clock() - t
            pred = []
            t = clock()
            for i in range(start, len(seq)):
                if i >= a0:
                    pred.append(int(y.argmax(-1).item()))
                if i + 1 < len(seq):
                    y = step(ids[:, i:i+1])
            ms = (clock() - t) * 1000 / (len(seq) - start - 1)
            items = [pred[s:e] == seq[a0+s:a0+e] for s, e in spans]
            return dict(prefill_s=pre, decode_ms=ms, correct=items, pred=pred)

        cache = DynamicCache(config=model.config)
        def full_step(x):
            out = model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            if a.grow_cache and x.shape[1] > 1:
                grow_cache(cache, extra=len(seq) - start)
            return out.logits[:, -1]
        ref = run(full_step)
        del cache
        stats = {}
        with disk_decode(model, a.directory, epsilon=a.epsilon, disk_keys=a.disk_keys, stats=stats) as step:
            res = run(step)
        print(json.dumps(dict(trial=trial, ctx=a.ctx, epsilon=a.epsilon, grow_cache=a.grow_cache, full=ref, disk=res, bytes=stats)), flush=True)


if __name__ == "__main__":
    main()
