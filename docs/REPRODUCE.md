# Reproducing the results

Commands behind each section of [`RESULTS.md`](../RESULTS.md). All runs used a single NVIDIA L4
(22 GiB). Logs go to stdout; add `--out file.jsonl` where supported to save JSON records.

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

## Sections 2, 4–6: from-scratch models on PG19 (~65M)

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

## Section 3: retrieval in from-scratch models

```bash
# Synthetic recall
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

## Section 7: converting Lin-1.1-Epsilon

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

Sections 8 and 8a used the original 2-chunk window (`--window_chunks 2`); the default is now 32 (~4k tokens).

```bash
A=runs/lin_engram_grpo4
export WIN="--window_chunks 2"
python long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin \
    --lengths 32768 131072 524288 1048576 --needles 10 --full_max 131072 $WIN
python long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin --seed 5 \
    --lengths 131072 524288 1048576 --needles 10 --variants token_joint oracle oracle_joint --full_max 0 $WIN
python long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin --seed 7 \
    --lengths 2000000 --needles 10 --variants token_joint oracle oracle_joint --full_max 0 $WIN

# 8a: where the NLL jumps come from
python nll_analysis.py --model models/lin --adapter $A --data data/lin_val.bin --length 1048576 --seed 3 $WIN --out nlla_1m.json

# 8b: wider exact window
python nll_analysis.py --model models/lin --adapter $A --data data/lin_val.bin --length 1048576 --seed 3 \
    --window_chunks 32 --methods engram local --out nlla_w32.json
python long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin --seed 5 --lengths 131072 --needles 10 \
    --window_chunks 32 --variants token token_joint oracle oracle_joint --full_max 0
```

## llama.cpp engine

See [`engine/llama.cpp/README.md`](../engine/llama.cpp/README.md).
