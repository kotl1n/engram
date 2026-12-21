# Engram: long context without a growing KV cache

**English** | [Русский](README_ru.md)

[![Website](https://img.shields.io/badge/website-lindot.xyz-257de0)](https://lindot.xyz)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20model-LindotAI%2FLin--1.1--Epsilon-ffcc4d)](https://huggingface.co/LindotAI/Lin-1.1-Epsilon)
[![License](https://img.shields.io/badge/license-Apache--2.0-00a888)](LICENSE)

Engram is a memory architecture for transformers whose **GPU memory barely grows with context
length**. Instead of keeping a KV cache for every past token, the model keeps:
- a short window;
- a small router that selects the relevant past chunks;
- **exact re-reading** of the selected chunks: their K/V are recomputed from stored token ids
  (4 bytes per token) or loaded from SSD.

An existing pretrained model can be converted to Engram **without retraining its weights**: only
the router and adapters are trained, about 3% of the parameters.

Project page: **[lindot.xyz](https://lindot.xyz)**

![Long context](docs/long_context_en.svg)

## Long context for stock Hugging Face models (no training)

**Quickest way:** read a long file once, then ask questions about it. The memory planner, the paged 4-bit cache,
one prefill shared by all questions and the replay/cache router are chosen automatically.

```bash
pip install -e .            # Qwen3.5 also needs flash-linear-attention
python -m engram --model Qwen/Qwen3.5-9B --file book.txt -q "What is the combination for the strongbox?"
```

```python
from engram.session import Session
s = Session.load("Qwen/Qwen3.5-9B", context=300_000)    # optional: ram_gib=, vram_gib=
s.read(open("book.txt").read())
r = s.ask("What is the combination for the strongbox?")
print(r.text, r.path)       # "replay": exact re-read of one window; "engram": the whole cached document
```

Questions whose rare words occur in the text (codes, names, log lines) are answered by re-reading one window
exactly, without touching the cache (V13 replay: 33/36 keys at 1M on Qwen4-35B-A3B);
everything else, and anything replay says it cannot find, is answered from the whole
cached document (RESULTS.md §17-18).

Options: `--compact` (or `Session.freeze()`) packs the token archive of a book that will not change; `--records kv`
answers `GET name` from `KEY name = value` lines exactly, without the model, and says `no_matching_record` when there
is none; `--semantic-dir` (after `python get_replay_models.py ./retrievers`, `pip install -e '.[semantic]'`) adds a
sentence index (MiniLM + MS MARCO reranker on CPU, ~30 MB per 1M tokens) that is tried when the question's words
are not found together. `--person-names` adds a heuristic for who/which-character questions that was tuned on
NoLiMa (RESULTS.md §19). The semantic route is experimental: on NoLiMa it answers in 0.3 s instead of 2-13 s, with no significant accuracy gain over the whole cache (17 vs 10 of 174 at 128k, 32 vs 31 at 32k).

Read a document once and reopen it later without a second prefill (~7 minutes for 1M tokens): `--file book.txt
--save book.engram`, then `--open book.engram -q "..."` (or `Session.save` / `Session.open`). The file is the RAM
cache on disk (Qwen3.5-9B: ~6 GB per 1M tokens) plus the token archive; it is opened with
`torch.load(weights_only=True)`, which runs no code.

`engram/hf_offload.py` is a drop-in KV cache for Hugging Face Transformers models. It keeps a short
window on the GPU, moves older keys/values to paged host RAM (optionally 4-bit), and on each decoding
step reads back only the chunks that matter. It works with full-attention models (Qwen3 tested) and
hybrids: Qwen3.5 (Gated DeltaNet + attention) and Qwen4 (DeltaNet + its own token indexer, whose
selection is used as is). Measured on one RTX PRO 6000 (95 GB), PG19, KL to an exact reference:

| model, context | KV memory per token (GPU + RAM) | full bf16 KV | KL | passkey | decode |
|---|---|---|---|---|---|
| Qwen4-35B-A3B, 128k | 2.4 KB + 6.4 KB | 20 KB | 0.026 | 4/4 | 71 ms/token (exact: 85) |
| Qwen4-35B-A3B, 1M | 0.8 KB + 6.4 KB | 20 KB (does not fit next to the weights) | 0.014 | 2/2 | 69 ms/token |
| Qwen3.5-35B-A3B, 1M | 0.4 KB + 6.1 KB | 20 KB | 0.009 | 2/2 | 50 ms/token |
| Qwen3.5-27B, 256k | 2.0 KB + 19.5 KB | 65 KB | 0.003 | 4/4 | 129 ms/token |
| Qwen3.5-9B, 256k | 0.8 KB + 9.7 KB | 32 KB | 0.003 | 4/4 | 60 ms/token |
| Qwen3.5-2B, 128k (dense 4-bit) | 0.3 KB + 3.7 KB | 12 KB | 0.0009 | 6/6 | 28 ms/token |

Small samples (1–2 texts, 2–8 passkeys); details and caveats in `RESULTS.md`, sections 12–16. End to end
(planner options, `prefill`, plain `model.generate`), Qwen3.5-9B found the passkey in 3/3 260k-token haystacks
and Qwen3.5-35B-A3B in 3/3 one-million-token haystacks (7 min prefill, 1.3 GiB GPU over the weights, 5.7 GiB RAM).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from engram.hf_offload import OffloadCache, cache_argument, prefill

name = "Qwen/Qwen3.5-2B"
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
tok = AutoTokenizer.from_pretrained(name)
ids = tok(long_text, return_tensors="pt").input_ids.cuda()

cache = OffloadCache(model, mode="sparse", sel_k=2048, gpu_slots=0, kv_bits=4, summary_bits=8, mapped_decode=True,
                     dense_tail_layers=1, capacity=ids.shape[1] + 512)
prefill(model, ids[:, :-1], cache)        # long prompt: exact attention, streamed in bounded steps
out = model.generate(ids, **cache_argument(model, cache), max_new_tokens=256, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:]))
```

Past the trained length, `engram.plan.extend_context(config, context)` sets static YaRN before loading.
`engram.plan.plan(config, context, ram_gib)` picks these options for a model, context and RAM budget and
estimates the archive size. KV memory at 1M tokens (4-bit pages; in brackets, 2-bit keys, which the planner uses only when RAM is short; weights not included):

| model | stock bf16 KV | Engram archive (RAM) | default mode at 1M |
|---|---|---|---|
| Qwen3.5-2B | 12 GiB | 3.6 GiB (2.8 with 2-bit keys) | select 2048 chunks, streamed |
| Qwen3.5-9B | 32 GiB | 9.5 GiB (7.5) | select 2048 chunks, streamed |
| Qwen3.5-27B | 64 GiB | 19 GiB (15) | select 2048 chunks, streamed |
| Qwen3.5-35B-A3B | 20 GiB | 5.9 GiB (4.7) | select 2048 chunks, streamed |
| Qwen4-35B-A3B | 20 GiB | 6.0 GiB | model's own indexer, streamed |
| Qwen3-4B (all layers attend) | 144 GiB | 43 GiB (37 with 2-bit values) | select 1024 chunks; SSD below ~40 GiB RAM |

Hybrid models keep few attention layers, so a 1M-token archive fits in ordinary desktop RAM.

Main options: `sel_k` chunks of 32 tokens read per step, `kv_bits` (0/2/4/8) for the RAM pages,
`mapped_decode` reads 4/2-bit chunks straight from pinned RAM with a Triton kernel (with `gpu_slots=0` it
streams them every step and keeps no per-layer GPU cache; `gpu_slots >= sel_k` caches recent chunks instead),
`value_bits=2` stores values in 2 bits (keys stay 4), `dense_tail_layers` lets the last attention layers read everything,
`spill_directory` moves pages to disk. Benchmarks: `bench_pareto.py`.

## Highlights

All measurements were taken on a single NVIDIA L4 (22 GiB). The model is
[Lin-1.1-Epsilon](https://huggingface.co/LindotAI/Lin-1.1-Epsilon) (Qwen2.5-0.5B, trained on a 32k
context) converted to Engram. Full numbers and caveats are in [`RESULTS.md`](RESULTS.md) (in Russian).

| context | Engram context memory | standard KV cache | smaller by | NLL, farthest segment | fact found when the right chunk is given |
|---|---|---|---|---|---|
| 128k | 49 MiB | 1.5 GiB | 31× | 3.86 | 9 / 10; learned router 8 / 10 (transformer: 1 / 10) |
| 1M | 153 MiB | 12 GiB | 80× | 3.79 | 8 / 10 |
| 2M | 260 MiB | 22.9 GiB (does not fit on an L4) | 90× | 3.72 | 8 / 10 |

"Context memory" is the memory that grows with the text. Model weights (~0.92 GiB) are the same for
both and are excluded. Engram's context memory has two parts:
- a **constant part**, ~38 MiB: window, sink tokens and the cache of re-read chunks;
- a **store**, ~118 bytes per token. 112 of those bytes are compressed engrams that the current mode
  does not use; without them the store would be ~6 bytes per token, or ~11 MiB at 2M.

Peak total GPU memory (weights, prefill buffers and state) is 2.6–2.8 GiB at any length.

- **2M tokens on a single GPU.** This is 61× the model's training context. Context memory is 30–90×
  smaller than the KV cache, prefill runs at ~1,250–1,380 tokens/s, and text quality does not degrade
  with length.
- **Facts stay reachable far beyond the training length.** Given the right chunk, the model finds a
  fact anywhere in 2M tokens. The full-attention model at 128k only finds what sits near the very end.
- **Short context (4k): retrieval on par with the transformer.** On RULER-style tasks in generation
  mode, the learned router scores 0.80 vs 0.80 on single-key retrieval and 0.55 vs 0.55 on
  collecting 4 values. With the right chunks re-read jointly, Engram matches or beats full
  attention on 4 of 5 tasks.
- **Trained from scratch (~150M, 1B tokens of PG19).** With a 1024-token exact window, Engram
  matches a same-size transformer at the training length (validation 3.036 vs 3.029; next-token
  accuracy 41.98% vs 41.95%; the two agree on the top-1 token 76% of the time). At 16× the training
  length (64k) Engram holds 2.93 while the transformer collapses to 6.73, with ~40 MB of context
  memory vs 2.3 GB. Training step: +11% at 4k, −18% at 16k. An earlier ~65M prototype showed the
  same pattern (3.874 vs 3.876; 3.94–3.98 vs 5.5–5.7 at 16–32×).
- **Runs in llama.cpp.** The patch with the Engram window and memory slots matches the PyTorch
  reference to within 0.001 NLL. With the window alone, without memory, CPU decoding at 16k is faster
  than stock llama.cpp: 65 vs 19 tokens/s. Re-reading is not in the engine yet.

**Routing on long contexts: in progress.** A router trained only on 4k texts (at most 32 candidates)
found 1 / 10 needles at 128k. After supervised training on 128k–512k texts (`router_long.py`, ~25 min
on one RTX PRO 6000), it finds **8 / 10 at 128k and 4 / 10 at 512k** among thousands of candidates,
against 9 / 10 when the right chunks are given. At 1M retrieval still fails (see Limitations).

## Why

A standard transformer stores K/V for every past token in every layer and reads all of them at every
generation step. Memory grows linearly: a 0.5B model needs 12 GiB of KV cache for 1M tokens, a 7B model
about 56 GiB. Offloading the cache to SSD does not help, because every token still reads the whole
cache, which is gigabytes per step.

Engram changes how the context is accessed:
- at each step the model sees a **window** and **a few selected past chunks**;
- the selected chunks are read **exactly**, not in compressed form;
- everything else lives in cheap storage at 4 bytes per token.

## How it works

```
text ─► chunks of 128 tokens
        │
        ├─ window: previous + current chunk + sink tokens (exact KV, constant size)
        │
        ├─ when a chunk closes: token ids → store (4 B/token), chunk signature → router index
        │
        ├─ router: picks up to 8 past chunks from the index using the question tokens
        │
        ├─ re-reading of the selected chunks:
        │     • K/V recomputed by the frozen model from token ids, or
        │     • precomputed K/V loaded from SSD (1.1 MB per chunk for a 0.5B model)
        │     • separately (each chunk with its neighbour) or jointly (chunks attend to each other)
        │
        └─ upper-layer attention: window ∪ re-read chunks
```

Key design choices:
- **Split by depth.** Lower layers see only the window, and chunk signatures are built from their
  output. Memory enters in the upper layers.
- **Exact re-reading instead of compression.** Compressed representations (engrams) do not keep
  exact values: without re-reading, number retrieval scores 0. So the selected chunks are restored
  in full.
- **Joint re-reading** is needed when facts must be linked: collect all values, follow a chain of
  assignments, tell the right key from similar ones. Separate re-reading plateaus at ~0.25 on these
  tasks; joint re-reading reaches the transformer's level.
- **Position compaction.** Keys of sink tokens and re-read chunks are moved by a RoPE rotation to
  positions just before the window, and chunks are recomputed as if they were at the start of a
  document. Attention distances therefore stay within ~1.3k tokens at any length, inside the range
  the model was trained on. Without this, retrieval breaks after ~350k tokens.
- **Router trained on actual usefulness (GRPO).** The reward is how much the chosen memory lowers
  the frozen model's NLL. GRPO raised passkey retrieval from 5 to 16 out of 30.
- **SSD.** Only the selected chunks are read from disk. Even from a 230 MB/s cloud disk a chunk loads
  ~6× faster than it can be recomputed, with the same quality.

Converting a pretrained model (`convert_hf.py`): base weights stay frozen, and only the writer
(signatures), router and per-layer adapters are trained. First KL distillation to the original
model, then GRPO for the router.

## Limitations

- **Routing on long contexts.** See above; this is the main open problem.
- **Distractors.** At 4k the router trails the transformer on the task with 4 similar keys (0.60 vs
  0.87). With the right chunks given, there is no gap.
- **Cost of conversion: mostly fixed by a wider window.** With a 256-token exact window, the converted
  model's NLL is ~0.28 worse than the full model's (1M-token text). A ~4k-token window (+45 MiB of
  constant memory) cuts the gap to 0.05 (3.54 vs 3.49 for full attention with a 32k window), and
  retrieval keeps working. Long-range memory barely affects plain-text NLL; its job is fact retrieval.
- **Joint re-reading degrades past ~700k tokens.** With the right chunks given: 9 / 10 at 512k,
  7 / 10 at 768k, 0 at 1M. The router also needs joint re-reading, because it brings in chunks with
  similar distractor facts. The cause is under investigation; the current suspect is bf16 precision
  of RoPE rotations at positions ~10⁶ (an fp32 switch, `ENGRAM_ROPE_FP32=1`, is being tested).
- **Scale.** All results are on a 0.5B model and a single L4. Models of 1.5B–7B and from-scratch
  training at ~1B are the next step.
- **NLL by segment fluctuates because of different books.** The 1M-token test text is 16 PG19 books
  in a row, and their average NLL differs by 1.5–2 nats. Engram and the full model fluctuate in sync
  (correlation 0.92–0.995).

## Related work

The idea of a window plus selected past blocks also appears in InfLLM, Landmark Attention and Quest,
and in native architectures such as NSA (DeepSeek) and MoBA (Moonshot). Engram differs in four ways:
1. **Re-reading from token ids.** The past is stored as ids (4 bytes per token), not as K/V or
   compressed vectors. Selected chunks are restored exactly, by recomputation or by an SSD read.
2. **Joint re-reading.** Selected chunks are recomputed together, which keeps links between facts.
3. **Position compaction** for re-read chunks. Thanks to it, a model trained on 32k works on
   2M tokens.
4. **A router trained with GRPO on actual memory usefulness.** Plus oracle diagnostics that separate
   routing errors from architecture limits.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/                      # parallel vs step-by-step consistency

# Convert a pretrained model (any Qwen2/Qwen2.5)
huggingface-cli download LindotAI/Lin-1.1-Epsilon --local-dir models/lin
python convert_hf.py prepare  --model models/lin --dataset pg19 --out data/lin
python convert_hf.py distill  --model models/lin --data data/lin_train.bin --route_every 16 --out runs/lin_engram
python convert_hf.py grpo     --model models/lin --data data/lin_train.bin --adapter runs/lin_engram \
    --mem_bias zero --temp 2 --reread_k 8 --no_slots --pk_frac 0.5 \
    --pk_tasks passkey niah_single niah_multikey niah_multivalue niah_multiquery vt \
    --seq 2048 --steps 300 --out runs/lin_engram_grpo

# Evaluation
python ruler_decode.py --model models/lin --adapter runs/lin_engram_grpo --data data/lin_val.bin \
    --ctx 4096 --n 15 --mem_bias zero --reread_k 8 --variants full lag token lag_joint token_joint oracle
python long_ctx.py --model models/lin --adapter runs/lin_engram_grpo --data data/lin_val.bin \
    --lengths 131072 524288 1048576 --variants token_joint oracle oracle_joint
python kv_ssd_bench.py --model models/lin --adapter runs/lin_engram_grpo --data data/lin_val.bin \
    --ctx 16384 32768 --kv_dir /path/on/ssd

# Generation
python convert_hf.py generate --model models/lin --adapter runs/lin_engram_grpo --prompt "..."
```

llama.cpp engine: [`engine/llama.cpp/README.md`](engine/llama.cpp/README.md).

From-scratch models (prototype on synthetic data and PG19):
```bash
python prepare_data.py --dataset pg19 --max_tokens 300000000
python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin \
    --mode engram --reread_k 2 --preset small --seq 4096 --steps 3000 --amp --out runs/pg19_engram
```

## Repository layout

| path | contents |
|---|---|
| `engram/qwen.py` | Engram for pretrained Qwen2 models: window, router, re-reading (separate/joint), position compaction, stores (VRAM/RAM/SSD), step-by-step inference |
| `convert_hf.py` | model conversion: data prep, distillation, router training (teacher attention, GRPO), evaluation, generation |
| `ruler_eval.py`, `ruler_decode.py` | RULER-style tasks: parallel and generation-mode evaluation |
| `long_ctx.py` | long context up to 2M: NLL by position, needle retrieval, memory, speed |
| `kv_ssd_bench.py` | re-reading from SSD vs recomputation |
| `nll_analysis.py` | NLL of long texts by book and by position |
| `engram/model.py`, `train.py` | from-scratch prototype (compressed engrams + Reader) |
| `engine/llama.cpp/` | llama.cpp patch: Engram window, memory slots, `llama-engram` driver |
| `docs/` | figures and [`REPRODUCE.md`](docs/REPRODUCE.md): commands for every result |
| `RESULTS.md` | all measurements with caveats, including negative results (in Russian) |

## Roadmap

1. Router on 512k–2M contexts and joint re-reading past ~700k.
2. Scale to 1.5B–7B models.
3. Engram trained from scratch at ~0.5–1B, on mixed data (FineWeb), with retrieval tasks.
4. Re-reading and SSD-backed K/V in llama.cpp (engine stage 3).

## Links

- Website: [lindot.xyz](https://lindot.xyz)
- Base model: [LindotAI/Lin-1.1-Epsilon on Hugging Face](https://huggingface.co/LindotAI/Lin-1.1-Epsilon)
- Code: [github.com/kotl1n/engram](https://github.com/kotl1n/engram)

## License

Apache License 2.0 (`LICENSE`). Third-party components and models are listed in `NOTICE`: the
llama.cpp patch applies to MIT-licensed code, and the Qwen2.5 and Lin-1.1-Epsilon weights are under
their own licenses (Apache-2.0).
