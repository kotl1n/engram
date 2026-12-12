"""
Память на токен контекста против качества: одна таблица для плотного кэша в 16/8/4/2 битах и выборочного чтения
(в RAM или на SSD). Качество меряется на реальном тексте (PG19): KL и совпадение top-1 с плотным bf16-вниманием,
разница NLL на настоящем продолжении текста (teacher forcing), passkey. Память — байты на токен: на GPU (кэш,
сводки, слоты), в RAM (страницы) и на диске.

    python bench_pareto.py --ctx 32768 --configs full full:b8 full:b4 full:b2 sel:k256 sel:k256:b4 sel:k256:b4:ssd
"""
import argparse, json, os, tempfile, time
import numpy as np
import torch

from bench_offload import load, reset
from engram.hf_offload import OffloadCache, cache_argument, prefill, slot_miss_rate
from engram.kv_pages import page_bytes


def parse(spec):
    """full[:bN][:vN] | sel:kK[:bN][:vN][:sN][:pN][:tN][:pool][:ssd][:mapped]   (vN — биты значений, gN — каналов на масштаб значений, ps — упакованный кэш слотов)
    (sN — сводки в N битах, pN — разреженный префилл блоками по N, tN — N последних слоёв читают весь архив)"""
    parts = spec.split(":")
    cfg = dict(mode="full" if parts[0] == "full" else "sparse", kv_bits=0, sel_k=0, ssd=False, mapped=False, sbits=0, pool=False,
               pblock=0, tail=0, vbits=0, vgroup=0, packed=False)
    for p in parts[1:]:
        if p.startswith("s") and p[1:].isdigit():
            cfg["sbits"] = int(p[1:])
        elif p.startswith("p") and p[1:].isdigit():
            cfg["pblock"] = int(p[1:])
        elif p.startswith("t") and p[1:].isdigit():
            cfg["tail"] = int(p[1:])
        elif p.startswith("g") and p[1:].isdigit():
            cfg["vgroup"] = int(p[1:])
        elif p.startswith("v") and p[1:].isdigit():
            cfg["vbits"] = int(p[1:])
        elif p.startswith("b"):
            cfg["kv_bits"] = int(p[1:])
        elif p.startswith("k"):
            cfg["sel_k"] = int(p[1:])
        elif p == "ps":
            cfg["packed"] = True
        elif p in ("ssd", "mapped", "pool"):
            cfg[p] = True
        else:
            raise ValueError(f"unknown part {p!r} in {spec!r}")
    if cfg["mode"] == "sparse" and not cfg["sel_k"]:
        cfg["sel_k"] = 256
    if cfg["kv_bits"] == 16:
        cfg["kv_bits"] = 0
    return cfg


def storage(cache, tokens):
    ram = disk = 0
    for layer in cache.layers:
        store = getattr(layer, "store", None)
        if store is None:
            continue
        for i, page in enumerate(store.pages):
            b = sum(t.untyped_storage().nbytes() for t in page)
            if store.directory is not None and i >= store.ram_pages:
                disk += b
            else:
                ram += b
    return ram / tokens, disk / tokens


@torch.inference_mode()
def run(m, ids, cont, spec, a, spill):
    """Prefill ids, then teacher-force `cont` and return logits [T+1, V] and stats."""
    c = parse(spec)
    reset(m)
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    cache = OffloadCache(
        m, chunk=a.chunk, window_chunks=a.window, sel_k=c["sel_k"] or 1, mode=c["mode"],
        capacity=ids.shape[1] + cont.shape[1], score="pool" if c["pool"] else "quest",
        pool=a.pool if c["pool"] else None, sum_dtype=torch.bfloat16,
        gpu_slots=a.slots_mult * c["sel_k"] if c["mode"] == "sparse" else 0, kv_bits=c["kv_bits"], value_bits=c["vbits"], value_group=c["vgroup"], packed_slots=c["packed"], summary_bits=c["sbits"],
        mapped_decode=c["mapped"], spill_directory=spill if c["ssd"] else None, ram_pages=0,
        prefill_block=c["pblock"], dense_tail_layers=c["tail"])
    kw = cache_argument(m, cache)
    t0 = time.perf_counter()
    last = prefill(m, ids, cache, step=a.step)
    torch.cuda.synchronize()
    pre_s = time.perf_counter() - t0
    logits = [last.float()]
    t1 = None
    for i in range(cont.shape[1]):
        if i == a.warm:
            torch.cuda.synchronize(); t1 = time.perf_counter()
        logits.append(m(cont[:, i:i + 1], **kw, use_cache=True, logits_to_keep=1).logits[:, -1].float())
    torch.cuda.synchronize()
    n = ids.shape[1]
    ram, disk = storage(cache, n)
    res = dict(prefill_s=round(pre_s, 1),
               ms_per_token=round((time.perf_counter() - t1) / (cont.shape[1] - a.warm) * 1000, 1) if t1 else None,
               # the teacher-forced logits are bench state, not cache: leave them out
               gpu_bytes_per_token=round((torch.cuda.memory_allocated() - base - sum(x.nbytes for x in logits)) / n, 1),
               peak_gpu_gib=round((torch.cuda.max_memory_allocated() - base) / 2**30, 2),
               ram_bytes_per_token=round(ram, 1), disk_bytes_per_token=round(disk, 1))
    rate = slot_miss_rate(cache)
    if rate is not None:
        res["miss_rate"] = round(rate, 3)
    del cache, kw
    reset(m)
    return torch.cat(logits), res


@torch.inference_mode()
def dense_reference(m, seq, t):
    """Plain bf16 attention with the whole cache on GPU: logits for the last t+1 positions in one forward."""
    reset(m)
    torch.cuda.empty_cache()
    lg = m(seq, use_cache=False, logits_to_keep=t + 1).logits[0].float()
    c = m.config.get_text_config()
    attn = sum(t in ("full_attention", "indexed_attention") for t in getattr(c, "layer_types", None) or ["full_attention"] * c.num_hidden_layers)
    kv = attn * c.num_key_value_heads * (getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads) * 2 * 2
    return lg, dict(gpu_bytes_per_token=float(kv), ram_bytes_per_token=0.0, disk_bytes_per_token=0.0)


@torch.inference_mode()
def passkey(m, b, g, ctx, spec, a, spill, n):
    import ruler_eval
    ok = 0
    for _ in range(n):
        seq, a0, spans, _ = ruler_eval.task("passkey", b, ctx, g)
        if spec == "full":                                                      # plain bf16 cache on GPU
            reset(m)
            from transformers import DynamicCache
            cache = DynamicCache(config=m.config)
            prompt = torch.tensor(seq[:a0], device="cuda")[None]
            for s0 in range(0, a0, a.step):                             # stepwise: Qwen4's indexer scores are O(step * T)
                logits = m(prompt[:, s0:s0 + a.step], past_key_values=cache, use_cache=True, logits_to_keep=1).logits
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            out = []
            for _ in range(spans[-1][1]):
                out.append(int(nxt))
                nxt = m(nxt, past_key_values=cache, use_cache=True).logits[:, -1].argmax(-1, keepdim=True)
            ok += int(out == list(seq[a0:a0 + spans[-1][1]]))
            del cache
            continue
        gold = seq[a0:a0 + spans[-1][1]]
        c = parse(spec)
        reset(m)
        cache = OffloadCache(
            m, chunk=a.chunk, window_chunks=a.window, sel_k=c["sel_k"] or 1, mode=c["mode"], capacity=a0 + 64,
            score="pool" if c["pool"] else "quest", pool=a.pool if c["pool"] else None,
            sum_dtype=torch.bfloat16, gpu_slots=a.slots_mult * c["sel_k"] if c["mode"] == "sparse" else 0,
            kv_bits=c["kv_bits"], value_bits=c["vbits"], value_group=c["vgroup"], packed_slots=c["packed"], summary_bits=c["sbits"], mapped_decode=c["mapped"],
            spill_directory=spill if c["ssd"] else None, ram_pages=0, prefill_block=c["pblock"],
            dense_tail_layers=c["tail"])
        kw = cache_argument(m, cache)
        nxt = prefill(m, torch.tensor(seq[:a0], device="cuda")[None], cache, step=a.step).argmax(-1, keepdim=True)
        out = []
        for _ in range(len(gold)):
            out.append(int(nxt))
            nxt = m(nxt, **kw, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
        ok += int(out == list(gold))
        del cache, kw
        reset(m)
    return ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B"); ap.add_argument("--pool", help="обученные пробы (.pt) для :pool")
    ap.add_argument("--ctx", type=int, nargs="+", default=[32768])
    ap.add_argument("--configs", nargs="+", default=["full", "full:b8", "full:b4", "full:b2", "sel:k256",
                                                     "sel:k256:b8", "sel:k256:b4", "sel:k256:b2", "sel:k128:b4",
                                                     "sel:k64:b4", "sel:k256:b4:ssd"])
    ap.add_argument("--docs", type=int, default=2, help="кусков текста на контекст")
    ap.add_argument("--cont", type=int, default=128, help="токенов продолжения для KL/NLL")
    ap.add_argument("--passkey", type=int, default=10)
    ap.add_argument("--step", type=int, default=32768); ap.add_argument("--warm", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--slots_mult", type=int, default=1)
    ap.add_argument("--hay_dir", default="/root/w"); ap.add_argument("--spill_dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    from huggingface_hub import snapshot_download
    import ruler_eval
    from hf_kvsel_eval import haystack
    m = load(a.model, max(a.ctx))
    root = snapshot_download(a.model)
    tf = os.path.join(root, "tokenizer.json")
    tok = Tokenizer.from_file(tf if os.path.exists(tf) else os.path.join(root, "tokenizer-compat", "tokenizer.json"))
    data = haystack(tok, max(6_000_000, 2 * max(a.ctx) * a.docs), a.hay_dir, split="validation")
    spill = tempfile.mkdtemp(dir=a.spill_dir)
    for ctx in a.ctx:
        rng = np.random.default_rng([a.seed, ctx])
        starts = rng.integers(0, len(data) - ctx - a.cont - 1, a.docs)
        acc = {s: [] for s in a.configs}
        for d, s0 in enumerate(starts):
            seq = torch.tensor(data[s0:s0 + ctx + a.cont].astype(np.int64), device="cuda")[None]
            ids, cont = seq[:, :ctx], seq[:, ctx:]
            ref = None
            try:
                ref, ref_res = dense_reference(m, seq, cont.shape[1])
            except torch.OutOfMemoryError:
                pass                                # leave the except block first: its traceback pins the failed tensors
            if ref is None:                                                     # long context: exact streamed attention
                torch.cuda.empty_cache()
                ref, ref_res = run(m, ids, cont, "full:b16", a, spill)
            lr = ref.log_softmax(-1)
            target = cont[0]
            ref_nll = -lr[:-1].gather(-1, target[:, None]).mean()
            for spec in a.configs:
                lg, res = (ref, ref_res) if spec == "full" else run(m, ids, cont, spec, a, spill)
                la = lg.log_softmax(-1)
                q = dict(kl=float((lr.exp() * (lr - la)).sum(-1).mean()),
                         top1=float((lr.argmax(-1) == la.argmax(-1)).float().mean()),
                         dnll=float(-la[:-1].gather(-1, target[:, None]).mean() - ref_nll), nll_full=float(ref_nll))
                acc[spec].append({**res, **q})
                print(json.dumps(dict(kind="doc", ctx=ctx, doc=d, cfg=spec, **res, **q)), flush=True)
        g = np.random.default_rng([a.seed, ctx, 1])
        b = ruler_eval.Builder(tok, data, g)
        for spec in a.configs:
            rows = acc[spec]
            mean = {k: round(float(np.mean([r[k] for r in rows if r.get(k) is not None])), 5)
                    for k in (rows[0] if rows else ()) if any(r.get(k) is not None for r in rows)}
            pk = passkey(m, b, np.random.default_rng([a.seed, ctx, 2]), ctx, spec, a, spill, a.passkey) if a.passkey else None
            print(json.dumps(dict(kind="summary", ctx=ctx, cfg=spec, passkey=pk, **mean)), flush=True)


if __name__ == "__main__":
    main()
