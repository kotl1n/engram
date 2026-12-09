"""
Сквозная генерация с кэшем префикса на CPU (engram/hf_offload.py) против полного внимания.
  скорость: случайные токены длины --ctx, мс/токен для gpu (кэш на GPU, sdpa), cpu_full (весь префикс с CPU на
            каждом шаге), cpu_sel (выбранные чанки);
  качество: passkey-задачи (ruler_eval) длины --qctx, ответ генерируется жадно, сравнение с правильным.

  python bench_offload.py --model Qwen/Qwen3-4B --pool pool.pt --ctx 32768 131072 --qctx 32768 --n 20
"""
import argparse, json, os, time
import numpy as np
import torch

from engram.hf_offload import cache_argument, offload, slot_miss_rate


def load(name, ctx):
    from transformers import AutoModelForCausalLM, AutoConfig
    cfg = AutoConfig.from_pretrained(name)
    tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg       # multimodal configs nest the text model
    rp = dict(getattr(tc, "rope_parameters", None) or getattr(tc, "rope_scaling", None) or {})
    original = rp.get("original_max_position_embeddings", 32768 if tc.model_type == "qwen3"
                      and tc.max_position_embeddings == 40960 else tc.max_position_embeddings)
    if ctx > original:
        theta = rp.get("rope_theta", getattr(tc, "rope_theta", 1e6))
        rp.update(rope_type="yarn", rope_theta=theta, factor=ctx / original,
                  original_max_position_embeddings=original)
        if hasattr(tc, "rope_parameters"):
            tc.rope_parameters = rp
        else:
            tc.rope_scaling = rp
        tc.max_position_embeddings = ctx
    # With GQA, PyTorch's default SDPA dispatch can pick the math backend, which materializes the full attention
    # matrix (>93 GiB for a 64k prefill on Qwen3-4B). Flash/memory-efficient kernels need 12 GiB there.
    torch.backends.cuda.enable_math_sdp(False)
    if not getattr(tc, "ple_layer_ids", None):
        # Load straight onto the GPU: a 70 GB model staged in host RAM first got the whole job killed.
        try:
            return AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                        device_map={"": 0}).eval()
        except ImportError:                                                     # no accelerate
            pass
    m = AutoModelForCausalLM.from_pretrained(name, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    # Qwen4: the per-layer n-gram embedding table (~41 GB) is only gathered from and runs on its weight's device;
    # keep it in host RAM and move everything else to the GPU.
    tables = [(mod, mod.ngram_embedding) for mod in m.modules() if hasattr(mod, "ngram_embedding")]
    for mod, _ in tables:
        del mod.ngram_embedding
    m.cuda()
    for mod, emb in tables:
        mod.ngram_embedding = emb
    return m.eval()


def reset(m):
    for mod in m.modules():
        for a_ in ("_kvsel_g", "_kvsel_sum"):
            mod.__dict__.pop(a_, None)
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "sdpa"
        mod.__dict__.pop("_off", None)
    m.config._attn_implementation = "sdpa"


@torch.no_grad()
def generate(m, ids, steps, variant, a):
    from transformers import DynamicCache
    reset(m)
    cache = DynamicCache(config=m.config)
    cache_kw = cache_argument(m, cache)
    out = m(ids, **cache_kw, use_cache=True, logits_to_keep=1)
    nxt = out.logits[:, -1:].argmax(-1)
    del out
    if variant.startswith("gpu"):
        from engram.hf_kvsel import grow_cache, enable
        grow_cache(cache, steps + 8)
        if variant != "gpu":       # gpu_sel / gpu_graph: весь кэш на GPU, читаются sink + окно + выбранные (по головам, Quest)
            enable(m, chunk=a.chunk, window_chunks=a.window, sel_k=a.gpu_k, sink_chunks=1, score="quest", per_group=True if a.gpu_group else "head",
                   compile_decode="graph" if variant == "gpu_graph" else False)
    else:
        offload(m, cache, chunk=a.chunk, window_chunks=a.window, sel_k=a.sel_k, score="pool" if a.pool else "quest",
                pool=a.pool, mode="full" if variant == "cpu_full" else "sparse",
                gpu_slots=a.slots_mult * a.sel_k if variant == "cpu_slots" else 0,
                sum_dtype=torch.bfloat16 if a.sum_bf16 else torch.float32)
    toks, t0 = [], None
    for i in range(steps):
        if i == a.warm:
            torch.cuda.synchronize(); t0 = time.time()
        toks.append(nxt)
        nxt = m(nxt, **cache_kw, use_cache=True, logits_to_keep=1).logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / (steps - a.warm) * 1000 if steps > a.warm else 0
    rate = slot_miss_rate(cache)
    if rate is not None:
        print(json.dumps(dict(kind="slots", v=variant, miss_rate=round(rate, 3))), flush=True)
    del cache, cache_kw
    reset(m)
    torch.cuda.empty_cache()
    return torch.cat(toks, -1)[0].tolist() if toks else [], ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--pool")
    ap.add_argument("--ctx", type=int, nargs="+", default=[32768, 131072]); ap.add_argument("--qctx", type=int, default=32768)
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--window", type=int, default=32); ap.add_argument("--sel_k", type=int, default=256)
    ap.add_argument("--variants", nargs="+", default=["gpu", "cpu_full", "cpu_sel", "cpu_slots"])
    ap.add_argument("--gpu_group", action="store_true", help="choose per KV group to match RAM selection")
    ap.add_argument("--gpu_k", type=int, default=64, help="gpu_sel/gpu_graph: чанков на голову")
    ap.add_argument("--warm", type=int, default=8, help="шагов прогрева до замера (CUDA graph записывается на первых)")
    ap.add_argument("--slots_mult", type=int, default=2, help="cpu_slots: слотов на GPU = slots_mult · sel_k на KV-группу")
    ap.add_argument("--sum_bf16", action="store_true", help="сводки для выбора в bf16 (вдвое меньше на GPU)")
    ap.add_argument("--hay_dir", default="/root/w"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = load(a.model, max(a.ctx + [a.qctx]))
    for ctx in a.ctx:
        ids = torch.randint(100, 50000, (1, ctx), device="cuda")
        for v in a.variants:
            _, ms = generate(m, ids, a.steps, v, a)
            print(json.dumps(dict(kind="speed", ctx=ctx, v=v, ms_per_token=round(ms, 1))), flush=True)
    if a.n:
        from tokenizers import Tokenizer
        from huggingface_hub import snapshot_download
        import ruler_eval
        from hf_kvsel_eval import haystack
        path = snapshot_download(a.model)
        tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        data = haystack(tok, 6_000_000, a.hay_dir, split="validation")
        g = np.random.default_rng([a.seed, a.qctx])
        b = ruler_eval.Builder(tok, data, g)
        ok = {v: 0 for v in a.variants}
        for i in range(a.n):
            seq, a0, spans, _ = ruler_eval.task("passkey", b, a.qctx, g)
            gold = seq[a0:a0 + spans[-1][1]]
            ids = torch.tensor(seq[:a0], device="cuda")[None]
            for v in a.variants:
                toks, _ = generate(m, ids, len(gold) + 1, v, a)
                ok[v] += int(list(toks[:len(gold)]) == list(gold))
            print(json.dumps(dict(kind="passkey", i=i, **ok)), flush=True)
        print(json.dumps(dict(kind="passkey_total", ctx=a.qctx, n=a.n, **{v: ok[v] / a.n for v in ok})), flush=True)


if __name__ == "__main__":
    main()
