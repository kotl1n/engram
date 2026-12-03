# Reproducing the results

Commands behind each section of [`RESULTS.md`](../RESULTS.md). Sections 1–8b ran on a single
NVIDIA L4 (22 GiB), except 3a on a 4-core CPU; Sections 8d–8f and 9–10i ran on an NVIDIA RTX PRO 6000
(95 GiB). Hardware is noted per section below. Logs go to stdout; add `--out file.jsonl` where
supported to save JSON records.

## Data and base model

```bash
pip install -r requirements.txt

# PG19 with GPT-2 BPE (from-scratch models, sections 2–6)
python prepare_data.py --dataset pg19 --max_tokens 200000000

# Lin-1.1-Epsilon and PG19 with its tokenizer (converted model, sections 7–8)
huggingface-cli download LindotAI/Lin-1.1-Epsilon --local-dir models/lin
python convert_hf.py prepare --model models/lin --max_tokens 20000000 --val_tokens 2000000 --out data/lin
```

## Section 1: consistency

```bash
python -m pytest tests/
```

## Sections 2, 4–6: from-scratch models on PG19 (~65M, NVIDIA L4, 22 GiB)

```bash
for m in engram local full; do
  python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --mode $m --preset small \
      --seq 4096 --bs 4 --accum 2 --steps 3000 --lr 6e-4 --warmup 200 --amp --eval_every 500 --out runs/pg19_$m
done
python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --mode engram --reread_k 2 \
    --preset small --seq 4096 --bs 4 --accum 2 --steps 3000 --lr 6e-4 --warmup 200 --amp --eval_every 500 --out runs/pg19_reread

# Section 5: long context (trained on 4k, evaluated on 64k / 128k)
for ctx in 65536 131072; do for m in engram local full; do
  python eval_long.py --ckpt runs/pg19_$m/ckpt.pt --val data/pg19_val.bin --ctx $ctx --n 2
done; done

# Section 6: memory and decoding speed
python bench.py --preset small --modes full engram --ctx 4096 32768 131072 262144 --decode 256
python bench.py --preset small --modes engram --ctx 262144 --decode 256 --backend disk --disk_dir /path/on/ssd
```

## Section 3: retrieval in from-scratch models (CPU / L4)

```bash
# 3a: CPU tiny curriculum recall (4 cores; note local can relay up to n_layer*2C = 256)
for m in full local engram; do
  python train.py --task recall --mode $m --preset tiny --seq 256 --bs 16 --steps 3000 --lr 1e-3 --threads 4 --out runs/tiny_$m
done

# 3b: GPU synthetic recall beyond relay range (L4)
run() { python train.py --task recall --preset recall --seq 1024 --bs 32 --steps 4000 \
    --lr 5e-4 --amp --eval_every 250 --needles 4 --curriculum 0.5 --curriculum_hold 0.15 "$@"; }
run --mode engram --reread_k 4 --out runs/recall4_reread
run --mode engram --out runs/recall4_engram
run --mode local  --out runs/recall4_local
run --mode full   --out runs/recall4_full

# RULER-style tasks: pretrained checkpoints, then after fine-tuning with a retrieval mix
python ruler_scratch.py --ckpt runs/pg19_{full,local,engram,reread}/ckpt.pt --data data/pg19_val.bin --ctx 2048 4096 --n 20
for m in full local engram reread; do
  python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --init runs/pg19_$m/ckpt.pt \
      --seq 4096 --bs 4 --accum 2 --steps 1500 --lr 3e-4 --warmup 50 --amp --eval_every 500 \
      --mix_retrieval 0.5 --retrieval_near 0.4 --seed 1 --out runs/pg19r_$m
done
python ruler_scratch.py --ckpt runs/pg19r_{full,local,engram,reread}/ckpt.pt --data data/pg19_val.bin \
    --ctx 2048 4096 --n 20 --seed 21 --simple
```

## Section 7: converting Lin-1.1-Epsilon (NVIDIA L4, 22 GiB; 7b on 4-core CPU)

```bash
# 7a: zero-shot; 7c: distillation (chunk-level routing, then route_every 16)
python convert_hf.py eval --model models/lin --data data/lin_val.bin --ctx 4096 16384 32768 --n 2 --passkey
python convert_hf.py distill --model models/lin --data data/lin_train.bin --steps 600 --seq 4096 --out runs/lin_engram
python convert_hf.py distill --model models/lin --data data/lin_train.bin --steps 600 --seq 4096 --route_every 16 \
    --out runs/lin_engram_re16
python convert_hf.py distill-router --model models/lin --data data/lin_train.bin --adapter runs/lin_engram_re16 \
    --route_every 16 --steps 400 --seq 4096 --out runs/lin_engram_rt
python convert_hf.py eval --model models/lin --adapter runs/lin_engram_re16 --data data/lin_val.bin \
    --ctx 4096 16384 32768 --n 2 --skip_full --passkey

# 7e: oracle ceiling, memory bias modes, GRPO
python convert_hf.py eval --model models/lin --adapter runs/lin_engram_re16 --data data/lin_val.bin --ctx 4096 16384 \
    --n 2 --skip_full --mem_bias renorm --passkey --passkey_oracle
python convert_hf.py grpo --model models/lin --data data/lin_train.bin --adapter runs/lin_engram_re16 --route_every 16 \
    --mem_bias zero --temp 2 --steps 200 --seq 4096 --group 8 --out runs/lin_engram_grpo3

# 7f: RULER-style tasks and diagnostics
python ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 16384 \
    --n 10 --mem_bias zero
python ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 20 \
    --seed 11 --mem_bias zero --variants full lowloc allrr oracle engram oracle_noslots allrr_noslots

# 7g: re-reading from SSD; re-read budget
python kv_ssd_bench.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 16384 32768 \
    --decode 64 --mem_bias zero --kv_dir /path/on/ssd --passkey_n 10 --passkey_ctx 8192
for rk in 2 4 8; do
  python ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 20 \
      --seed 11 --mem_bias zero --reread_k $rk --tasks niah_single niah_multikey niah_multivalue niah_multiquery \
      --variants engram oracle oracle_noslots
done

# 7h: joint re-reading
for rk in 4 8; do
  python ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 20 \
      --seed 11 --mem_bias zero --reread_k $rk \
      --variants full engram engram_joint oracle_noslots oracle_noslots_joint oracle_joint
done

# 7i: memory selection at generation time; GRPO under the new settings
python ruler_decode.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 15 \
    --window_chunks 2 --mem_bias zero --reread_k 8 --variants full lag token quest oracle lag_joint token_joint oracle_joint
python convert_hf.py grpo --model models/lin --data data/lin_train.bin --adapter runs/lin_engram_grpo3 --route_every 16 \
    --mem_bias zero --temp 2 --reread_k 8 --no_slots --pk_frac 0.5 \
    --pk_tasks passkey niah_single niah_multikey niah_multivalue niah_multiquery vt \
    --steps 300 --seq 2048 --group 8 --lr 5e-4 --out runs/lin_engram_grpo4
python ruler_decode.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --ctx 4096 --n 15 \
    --window_chunks 2 --mem_bias zero --reread_k 8 --variants full lag token lag_joint token_joint
```

## Section 8: long context up to 2M tokens

Sections 8 and 8a used the original 2-chunk window (`--window_chunks 2`, L4); Sections 8b–8f use
32 chunks (~4k tokens, L4 in 8b–8c and RTX PRO 6000 in 8d–8f). Pass `--no_slots` to evaluate
re-reading without compressed engram slots as in `RESULTS.md` Section 8.

```bash
A=runs/lin_engram_grpo4
export WIN="--window_chunks 2"
# 8: L4 (22 GiB)
python long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin \
    --lengths 32768 131072 524288 1048576 --needles 10 --no_slots --full_max 131072 $WIN
python long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin --seed 5 \
    --lengths 131072 524288 1048576 --needles 10 --no_slots --variants token_joint oracle oracle_joint --full_max 0 $WIN
python long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin --seed 7 \
    --lengths 2000000 --needles 10 --no_slots --variants token_joint oracle oracle_joint --full_max 0 $WIN

# 8a: where the NLL jumps come from (L4)
python nll_analysis.py --model models/lin --adapter $A --data data/lin_val.bin --length 1048576 --seed 3 $WIN --out nlla_1m.json

# 8b: wider exact window (L4)
python nll_analysis.py --model models/lin --adapter $A --data data/lin_val.bin --length 1048576 --seed 3 \
    --window_chunks 32 --methods engram local --out nlla_w32.json
python long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin --seed 5 --lengths 131072 --needles 10 \
    --window_chunks 32 --no_slots --variants token token_joint oracle oracle_joint --full_max 0

# 8c: supervised long-context router training (L4, 22 GiB)
python router_long.py --model models/lin --adapter $A --data data/lin_train.bin \
    --lengths 16384 32768 65536 --steps 1500 --window_chunks 32 --out runs/lin_engram_rl1
python router_long.py --model models/lin --adapter runs/lin_engram_rl1 --data data/lin_train.bin \
    --lengths 65536 131072 --steps 800 --window_chunks 32 --out runs/lin_engram_rl2
python long_ctx.py --model models/lin --adapter runs/lin_engram_rl2 --data data/lin_val.bin --seed 5 \
    --lengths 131072 524288 1048576 --needles 10 --window_chunks 32 --no_slots \
    --variants token_joint oracle_joint --full_max 0

# 8d–8e: 128k–512k router training + answer-token queries (RTX PRO 6000, 95 GiB)
python router_long.py --model models/lin --adapter $A --data data/lin_train.bin \
    --lengths 131072 262144 524288 --steps 800 --window_chunks 32 --answer_queries 0 --out runs/lin_engram_rl512
python router_long.py --model models/lin --adapter runs/lin_engram_rl512 --data data/lin_train.bin \
    --lengths 131072 262144 524288 --steps 500 --window_chunks 32 --answer_queries 1 --out runs/lin_engram_rl512_aq
python long_ctx.py --model models/lin --adapter runs/lin_engram_rl512_aq --data data/lin_val.bin --seed 5 \
    --lengths 131072 524288 --needles 10 --window_chunks 32 --no_slots --variants token_joint oracle_joint --full_max 0

# 8f: 1M retrieval & ENGRAM_ROPE_FP32 A/B on fresh distill -> grpo -> router_long (RTX PRO 6000)
python router_long.py --model models/lin --adapter $A --data data/lin_train.bin \
    --lengths 131072 262144 524288 --steps 800 --window_chunks 32 --answer_queries 1 --out runs/lin_engram_rl1m
ENGRAM_ROPE_FP32=1 python long_ctx.py --model models/lin --adapter runs/lin_engram_rl1m --data data/lin_val.bin \
    --seed 5 --lengths 1048576 --needles 10 --window_chunks 32 --no_slots --variants token_joint oracle_joint --full_max 0
ENGRAM_ROPE_FP32=0 python long_ctx.py --model models/lin --adapter runs/lin_engram_rl1m --data data/lin_val.bin \
    --seed 5 --lengths 1048576 --needles 10 --window_chunks 32 --no_slots --variants token_joint oracle_joint --full_max 0
```

## Sections 9–9b: from-scratch ~150M models on 1B tokens of PG19 (RTX PRO 6000, 95 GiB)

```bash
# ~1.05B tokens of PG19 (GPT-2 BPE)
python prepare_data.py --dataset pg19 --max_tokens 1050000000

# 9: base preset (full 152M vs engram+reread 174M, 8000 steps x 131k tokens)
python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --mode full --preset base \
    --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/base_full
python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --mode engram --reread_k 2 --preset base \
    --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/base_engram

# 9a: wider exact window (1024 tokens = 16 chunks) with FlexAttention + long-context eval
python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --mode engram --reread_k 2 --preset base \
    --window_chunks 16 --attn flex --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile \
    --eval_every 1000 --out runs/base_engram_w16
for ctx in 4096 16384 65536; do for m in full engram engram_w16; do
  python eval_long.py --ckpt runs/base_$m/ckpt.pt --val data/pg19_val.bin --ctx $ctx --n 4
done; done

# 9b: retrieval-mix fine-tuning and evaluation (negative result for Reader)
for m in full engram_w16; do
  python train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --init runs/base_$m/ckpt.pt \
      --seq 4096 --bs 16 --accum 2 --steps 1500 --lr 3e-4 --warmup 50 --amp --compile --eval_every 500 \
      --mix_retrieval 0.5 --retrieval_near 0.4 --seed 1 --out runs/base_ret_$m
done
python ruler_scratch.py --ckpt runs/base_ret_{full,engram_w16}/ckpt.pt --data data/pg19_val.bin \
    --ctx 4096 16384 --n 20 --simple
```

## Sections 10–10i: mixed domains, matched parameters, and exact KV/selection modes (RTX PRO 6000, 95 GiB)

```bash
# Mixed corpus: FineWeb-Edu 60%, codeparrot-clean 25%, SmolTalk 15%
python prepare_mix.py --train_tokens 1500000000 --val_tokens 3000000 --weights 0.6 0.25 0.15 --out data

# 10, 10f, 10g, 10i: pretraining parameter-matched models (~170.6M–170.8M)
python train.py --task text --data data/mix_train.bin --val data/mix_val.bin --mode full --preset base --n_layer 14 \
    --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/mx_full
python train.py --task text --data data/mix_train.bin --val data/mix_val.bin --mode local --preset base --n_layer 14 \
    --window_chunks 16 --attn flex --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/mx_local
python train.py --task text --data data/mix_train.bin --val data/mix_val.bin --mode engram --preset base --n_layer 13 \
    --window_chunks 16 --attn flex --mem_mode kv --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/mx_kv
python train.py --task text --data data/mix_train.bin --val data/mix_val.bin --mode engram --preset base --n_layer 14 \
    --window_chunks 16 --attn flex --mem_mode sel --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/mx_sel
python train.py --task text --data data/mix_train.bin --val data/mix_val.bin --mode engram --preset base --n_layer 14 \
    --window_chunks 16 --attn flex --mem_mode sel --sel_gate --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/mx_selg
python train.py --task text --data data/mix_train.bin --val data/mix_val.bin --mode engram --preset base --n_layer 14 \
    --window_chunks 16 --attn flex --mem_mode sel --sel_gate --seq 16384 --bs 4 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/mx_selg14_16k
python train.py --task text --data data/mix_train.bin --val data/mix_val.bin --mode engram --preset base --n_layer 13 \
    --window_chunks 16 --attn flex --mem_mode kvsel --sel_k 4 --seq 4096 --bs 16 --accum 2 --steps 8000 --lr 6e-4 --warmup 200 --amp --compile --eval_every 1000 --out runs/mx_kvsel

# 10b: zero-shot benchmarks (base checkpoints)
python bench_tasks.py --ckpt runs/mx_{full,local,kv}/ckpt.pt --n 500

# 10c, 10f, 10g, 10i: domain NLL & rare-token repetition
python eval_domains.py --ckpt runs/mx_{full,local,kv,sel,selg,kvsel}/ckpt.pt \
    --val data/mix_val_web.bin data/mix_val_code.bin data/mix_val_chat.bin data/pg19_val.bin --ctx 4096 16384 32768 --n 4

# 10d: oracle chunk selection diagnostics (zero memory bias as in RESULTS.md 10d)
python oracle_eval.py --ckpt runs/mx_kv/ckpt.pt --val data/mix_val_code.bin data/mix_val_web.bin data/pg19_val.bin --ctx 4096 16384 --n 4 --oracle_bias zero

# 10a, 10e, 10h, 10i: retrieval-mix fine-tuning & RULER evaluation
for m in full local kv sel selg selg14_16k kvsel; do
  python train.py --task text --data data/mix_train.bin --val data/mix_val.bin --init runs/mx_$m/ckpt.pt \
      --seq 4096 --bs 16 --accum 2 --steps 1500 --lr 3e-4 --warmup 50 --amp --compile --eval_every 500 \
      --mix_retrieval 0.5 --retrieval_near 0.4 --seed 1 --out runs/mxr_$m
done
python ruler_scratch.py --ckpt runs/mxr_{full,local,kv,sel,selg,selg14_16k,kvsel}/ckpt.pt \
    --data data/mix_val.bin --ctx 4096 16384 32768 --n 20 --simple
```

## llama.cpp engine

See [`engine/llama.cpp/README.md`](../engine/llama.cpp/README.md).
