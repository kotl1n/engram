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

## Highlights

Long-context memory and 2M-token runs (`window_chunks=2`, 256-token window) were measured on a
single **NVIDIA L4 (22 GiB)**; long-context router runs (`window_chunks=32`, ~4k window) and
from-scratch ~150M–171M runs used an **NVIDIA RTX PRO 6000 (95 GiB)**. The converted model is
[Lin-1.1-Epsilon](https://huggingface.co/LindotAI/Lin-1.1-Epsilon) (Qwen2.5-Coder-0.5B fine-tuned on
Rust, trained on a 32k context). All runs use a single seed; 128k–2M evaluations use `n=1` text per
length. Full numbers and caveats are in [`RESULTS.md`](RESULTS.md) (in Russian).

**L4 (22 GiB), `window_chunks=2` (256-token window, separate re-reading):**

| context | Engram context memory | standard KV cache | smaller by | NLL, farthest segment | fact found (oracle / 4k-trained router / transformer) |
|---|---|---|---|---|---|
| 128k | 49 MiB | 1.5 GiB | 31× | 3.86 | 5 / 10 (joint: 5–8) / 0 / 10 / 1 / 10 |
| 1M | 153 MiB | 12 GiB | 80× | 3.79 | 8 / 10 / 0 / 10 / OOM |
| 2M | 260 MiB | 22.9 GiB (does not fit on L4) | 90× | 3.72 | 8 / 10 / 0 / 10 / OOM |

**RTX PRO 6000 (95 GiB), `window_chunks=32` (~4k window, joint re-reading, router trained with `router_long.py`):**

| context | Engram context memory | standard KV cache | smaller by | oracle (`oracle_joint`) | learned router (`token_joint`) |
|---|---|---|---|---|---|
| 128k | 94 MiB | 1.5 GiB | 16× | 9 / 10 | **8 / 10** |
| 512k | ~139 MiB | 6 GiB | ~44× | 9 / 10 | **4 / 10** |
| 1M | 198 MiB | 12 GiB | 62× | 9 / 10 (bf16), 10 / 10 (fp32) | **6 / 10** |

"Context memory" is the memory that grows with the text (model weights ~0.92 GiB are the same for
both and excluded). For `window_chunks=2`, Engram's context memory has two parts:
- a **constant part**, ~35–38 MiB: window, sink tokens and the cache of re-read chunks (plus ~45 MiB
  when using `window_chunks=32`, i.e., ~80–83 MiB constant + signatures);
- a **store**, ~118 bytes per token (`112` B compressed engrams unused in no-slots mode, `4` B token
  ids, `2` B router signatures; without engrams: ~6 bytes per token, or ~11 MiB at 2M).

Peak total GPU memory (weights, prefill buffers and state) on L4 (`window_chunks=2`) is 2.6–2.8 GiB
at any length up to 2M.

- **2M tokens on a single L4 GPU.** This is 61× the model's training context. With `window_chunks=2`,
  context memory is 31–90× smaller than the KV cache, prefill runs at ~1,250–1,380 tokens/s, and
  segment NLL does not degrade with length (`n=1` text per length).
- **Facts stay reachable far beyond the training length.** Given the right chunk, the model finds
  facts across 2M tokens (`8 / 10` separate on L4; `9–10 / 10` joint up to 1M on RTX PRO 6000). The
  full-attention model at 128k only finds what sits near the very end (`1 / 10`).
- **Short context (4k): retrieval on par with the transformer.** On RULER-style tasks in generation
  mode (`n=15`, `window_chunks=2`), taking the per-task best across separate and joint re-reading,
  the learned router scores 0.80 vs 0.80 on single-key retrieval (separate; joint gets 0.73) and
  0.55 vs 0.55 on collecting 4 values (joint; separate gets 0.53). With the right chunks re-read
  jointly, Engram matches or beats full attention on 4 of 5 tasks.
- **Trained from scratch (~150M, 1B tokens of PG19, RTX PRO 6000).** With a 1024-token exact window,
  Engram (**174M** parameters, +14.5% vs the **152M** transformer) matches the transformer at the
  training length (validation 3.036 vs 3.029; next-token accuracy 41.98% vs 41.95%; top-1 agreement
  76%). At 16× the training length (64k) Engram holds 2.93 while the transformer collapses to 6.73,
  with ~40 MiB of context memory vs 2.3 GiB. Training step: +11% at 4k, −18% at 16k. Caveats: no
  1024-window `local` control was run on this PG19 setup, and its `Reader`-based memory failed
  retrieval after fine-tuning (`0.06–0.10` vs `0.71–1.00`, Section 9b). On mixed data (1.5B tokens)
  with parameter-matched models (**170.6M** vs **170.8M**), exact KV re-reading (`mem_mode=kv`,
  Section 10) solves retrieval (`0.85–1.00` at 4k–32k). An earlier ~65M prototype (`64.8M–67.6M` vs
  `59.3M`) showed the same LM pattern (`3.874` vs `3.876`; `3.94–3.98` vs `5.5–5.7` at 16–32×).
- **Runs in llama.cpp.** The patch with the Engram window and memory slots matches the PyTorch
  reference (`0.0001` sequence-mean NLL difference; `0.0011–0.0012` mean per-token `|Δ|`). With the
  window alone, without memory, CPU decoding at 16k is faster than stock llama.cpp: 65 vs 19
  tokens/s. Re-reading is not in the engine yet.

**Routing on long contexts: scaled to 1M.** A router trained only on 4k texts (at most 32
candidates) found `0 / 10` needles at 128k–2M (`1 / 10` at 128k with `window_chunks=32`). After
supervised training on 128k–512k texts with answer-token queries (`router_long.py` on RTX PRO 6000,
`window_chunks=32`), it finds **8 / 10 at 128k, 4 / 10 at 512k, and 6 / 10 at 1M** among thousands
of candidates (vs `9 / 10` oracle in bf16). Scaling to 2M and across multiple seeds remains open.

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
        │     • precomputed K/V loaded from SSD (1.125 MiB per chunk for a 0.5B model)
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

- **Routing on long contexts.** `router_long.py` reaches 8 / 10 at 128k, 4 / 10 at 512k, and 6 / 10
  at 1M, but scaling reliably to 2M and reducing run-to-run variance remain open.
- **Distractors.** At 4k the router trails the transformer on the task with 4 similar keys (0.60 vs
  0.87). With the right chunks given, there is no gap.
- **Cost of conversion: mostly fixed by a wider window.** With a 256-token exact window, the converted
  model's NLL is ~0.28 worse than the full model's (1M-token text). A ~4k-token window (+45 MiB of
  constant memory) cuts the gap to 0.05 (3.54 vs 3.49 for full attention with a 32k window), and
  retrieval keeps working. Long-range memory barely affects plain-text NLL; its job is fact retrieval
  (`RESULTS.md`, section 8b).
- **Run-to-run variance of joint re-reading at 1M.** Earlier `distill` + `GRPO` adapter runs
  degraded past ~700k tokens (9 / 10 at 512k, 7 / 10 at 768k, 0 at 1M). An A/B test (`RESULTS.md`,
  section 8f) ruled out bf16 RoPE precision (`ENGRAM_ROPE_FP32` gives 10 / 10 fp32 vs 9 / 10 bf16);
  on a fresh `distill` → `GRPO` → `router_long` run, 1M joint retrieval reaches **9–10 / 10**
  (oracle) and **6 / 10** (router). Multi-seed variance needs systematic measurement.
- **Scale & single-seed evaluation.** Results are on a 0.5B converted model (L4 and RTX PRO 6000)
  and ~65M–171M from-scratch models, all with a single training seed (`n=1` text for 128k–2M,
  `n=15` for 4k RULER). Models of 1.5B–7B and from-scratch training at ~0.5–1B are the next step.
- **NLL by segment fluctuates because of different books.** The 1M-token test text is 16 PG19 books
  in a row, and their average NLL differs by 1.5–2 nats. Engram and the full model fluctuate in sync
  (correlation 0.92–0.995) (`RESULTS.md`, section 8a).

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
    --ctx 4096 --window_chunks 2 --n 15 --mem_bias zero --reread_k 8 \
    --variants full lag token lag_joint token_joint oracle
python long_ctx.py --model models/lin --adapter runs/lin_engram_grpo --data data/lin_val.bin \
    --lengths 131072 524288 1048576 --no_slots --variants token_joint oracle oracle_joint
python kv_ssd_bench.py --model models/lin --adapter runs/lin_engram_grpo --data data/lin_val.bin \
    --ctx 16384 32768 --kv_dir /path/on/ssd

# Generation
python convert_hf.py generate --model models/lin --adapter runs/lin_engram_grpo --prompt "..."
```

llama.cpp engine: [`engine/llama.cpp/README.md`](engine/llama.cpp/README.md) (in Russian).

From-scratch models (prototype on synthetic data and PG19):
```bash
python prepare_data.py --dataset pg19 --max_tokens 300000000
python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin \
    --mode engram --reread_k 2 --preset small --seq 4096 --bs 4 --accum 2 --steps 3000 --amp --out runs/pg19_engram
```

## Repository layout

| path | contents |
|---|---|
| `engram/qwen.py` | Engram for pretrained Qwen2 models: window, router, re-reading (separate/joint), position compaction, stores (VRAM/RAM/SSD), step-by-step inference |
| `convert_hf.py` | model conversion: data prep, distillation, router training (teacher attention, GRPO), evaluation, generation |
| `router_long.py` | supervised router training on long contexts (16k–512k) with distractor needles |
| `ruler_eval.py`, `ruler_decode.py`, `ruler_scratch.py` | RULER-style tasks: parallel, generation-mode, and from-scratch evaluation |
| `long_ctx.py` | long context up to 2M: NLL by position, needle retrieval, memory, speed |
| `kv_ssd_bench.py` | re-reading from SSD/RAM vs recomputation |
| `nll_analysis.py` | NLL of long texts by book and by position |
| `engram/model.py`, `train.py` | from-scratch models (`latent` + Reader, exact `kv`, `sel`, `kvsel`) and training loop |
| `prepare_data.py`, `prepare_mix.py` | dataset download and tokenization (PG19/WikiText/TinyStories and mixed FineWeb/code/chat) |
| `eval_long.py`, `eval_domains.py`, `oracle_eval.py` | long-context extrapolation, rare-token repetition by domain, and oracle selection diagnostics |
| `bench.py`, `bench_tasks.py` | memory/speed microbenchmarks and zero-shot LM tasks (HellaSwag, PIQA, ARC, Winogrande, LAMBADA) |
| `engine/llama.cpp/` | llama.cpp patch: Engram window, memory slots, `llama-engram` driver |
| `docs/` | figures and [`REPRODUCE.md`](docs/REPRODUCE.md): commands for `RESULTS.md` |
| `RESULTS.md` | all measurements with caveats, including negative results (in Russian) |

## Roadmap

1. Router scaling to 2M contexts and multi-seed variance evaluation.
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
