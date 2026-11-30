# Google TPU Research Cloud — application draft

> Draft for the TRC application form. Fields in [brackets] are for the applicant to fill in.
> Numbers below are from `RESULTS.md` (all measured on a single NVIDIA L4, 22 GiB).

## Project title

Engram: constant-memory long-context language models via routed exact re-reading

## Applicant

[Name, affiliation / independent researcher, country, contact e-mail]
Project page: https://lindot.xyz
Code: https://github.com/kotl1n/engram (Apache-2.0); overview: README.md (English), README_ru.md (Russian)
Base model: https://huggingface.co/LindotAI/Lin-1.1-Epsilon

## Summary (short)

The KV cache grows linearly with context length, which makes long contexts memory-bound: a 0.5B
model needs 12 GiB of KV cache for 1M tokens, and a 7B model needs ~56 GiB. Engram replaces the
growing KV cache with a constant-size working state:
- a sliding window;
- a small learned router that selects a few past chunks;
- exact re-reading of the selected chunks, recomputed from stored token ids (4 bytes/token) or
  loaded from SSD.

Pretrained models are converted without retraining the base weights: only a writer, router and
per-layer adapters (~3% of parameters) are trained.

## What we have shown so far (Qwen2.5-0.5B-based model, one L4 GPU)

- **1M-token context on a single 22 GiB GPU.** Peak GPU memory was 2.7 GiB and the working state 153 MiB.
  A standard transformer needs 12 GiB for the KV cache alone. Prefill ran at ~1,300 tok/s.
  Language-modeling loss stays flat out to 1M tokens, 32× the base model's training length:
  NLL 3.79 on the 512k–1M segment vs 3.43 on 4k–32k of the same text. At **2M tokens** peak
  GPU memory is 2.8 GiB, versus a 22.9 GiB KV cache for a standard transformer (the L4 has 22 GiB), and NLL on the
  1M–2M segment is 3.72.
- **Retrieval beyond the trained context.** With the correct chunk selected (oracle routing),
  the converted model found 8/10 needles spread over 1M- and 2M-token book haystacks (61× the
  training length) and 10/10 at 512k.
  In the same test the full-attention base model found 1/10 at 128k, and only the needle in the
  last ~13k tokens.
- **Most of the conversion penalty is a window-size effect.** Widening Engram's exact window from
  256 to ~4k tokens (+45 MiB of constant memory) lowers NLL on a 1M-token text from 3.77 to 3.54,
  versus 3.49 for the full-attention base model with a 32k sliding window and 3.56 with a 4k window.
- **Parity with full attention at short context.** RULER-style tasks at 4k (generation mode,
  learned router, re-read budget of 8 chunks): 0.80 vs 0.80 (single key) and 0.55 vs 0.55
  (multi-value). With joint re-reading and oracle routing Engram matches or exceeds full
  attention on four of five tasks and is within 0.03 on the fifth; on multi-hop variable tracking
  it scores 0.24 vs 0.13.
- **Router training with GRPO.** The reward is the frozen model's NLL on the next block given the
  chosen memory. This tripled passkey retrieval (5/30 → 16/30).
- **SSD offload that works.** The model reads only the 2–8 selected chunks (1.1 MB each),
  ~6× faster than recomputing them even from a ~230 MB/s cloud disk, with identical quality.
- **llama.cpp engine.** The Engram window and memory slots are implemented in llama.cpp, matching
  the PyTorch reference to 0.001 NLL. Window-only decode is 65 vs 19 tok/s at 16k context on CPU.

## Main open problem (what the compute is for)

With the right chunks, Engram matches full attention. The remaining gap is routing at scale: the
learned router was trained only on 2–4k contexts (≤32 candidate chunks) and fails among ~8,000
candidates at 1M tokens. Fixing this needs:
1. **Router training on 128k–1M contexts.** GRPO over long sequences, with many rollouts per
   sequence.
2. **Larger base models (1.5B–7B).** To show that the method and the memory savings scale.
3. **Engram trained from scratch (~0.5–1B).** To remove the remaining conversion penalty (0.05 NLL
   with a 4k window) and to test retrieval without a frozen base. In our small from-scratch runs
   Engram matched full attention on text quality.

These steps need far more accelerator time than a single L4. Long-context GRPO alone runs 8–10
rollouts of a 128k+ sequence per step.

## Planned use of TPUs (first 30 days)

- **Week 1.** Port the training and evaluation code to JAX (or PyTorch/XLA). Reproduce the 0.5B
  results on TPU.
- **Week 2.** Train the router with GRPO on 128k–512k contexts with RULER-style tasks. Target:
  close the gap to oracle routing at 128k–1M.
- **Week 3.** Convert Qwen2.5-1.5B and -7B. Run long-context (to 1M) and RULER evaluations.
- **Week 4.** Pretrain a ~0.5B Engram model from scratch (on the order of 10–20B tokens) and compare
  it with a same-size full-attention baseline.

Requested resources:
- **2× on-demand Cloud TPU v4-8** (or v5e-8 / v6e-8, whichever is available) for development, the
  JAX/XLA port, evaluation and conversion of 1.5B–7B models. 128 GiB of HBM per v4-8 fits a 7B model
  with long-context evaluation.
- **Preemptible TPU v4-32** (or an equivalent v5e/v6e slice) for the two compute-heavy jobs:
  long-context router GRPO (8–10 rollouts of 128k+ sequences per step) and pretraining a ~0.5B Engram
  model from scratch. 0.5B params × ~15B tokens ≈ 4.5·10¹⁹ FLOPs, roughly 7–10 hours on a v4-32 at
  realistic utilization; several runs and ablations are planned.
- Any region, preemptible capacity is fine for everything except interactive development.

## Openness

All code is Apache-2.0 on GitHub. We will publish trained adapters and checkpoints, evaluation
scripts and a technical report or arXiv preprint with all results, including negative ones. TRC
will be acknowledged in all publications.
