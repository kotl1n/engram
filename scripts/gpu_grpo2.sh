#!/bin/bash
# Смещение внимания на память: renorm / zero vs logp (обычный роутер и оракул), затем GRPO с renorm.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
BASE=runs/lin_engram_re16
for mb in renorm zero; do
  $PY convert_hf.py eval --model models/lin --adapter $BASE --data data/lin_val.bin --ctx 4096 16384 --n 2 --skip_full --mem_bias $mb \
      --passkey --passkey_ctx 4096 16384 --passkey_oracle --out $O/conv_mb.jsonl > $O/conv_mb_$mb.log 2>&1
done
$PY convert_hf.py grpo --model models/lin --data data/lin_train.bin --adapter $BASE --route_every 16 --mem_bias renorm \
    --steps 200 --seq 4096 --group 8 --out runs/lin_engram_grpo2 > $O/conv_grpo2.log 2>&1
$PY convert_hf.py eval --model models/lin --adapter runs/lin_engram_grpo2 --data data/lin_val.bin --ctx 4096 16384 32768 --n 2 --skip_full \
    --passkey --passkey_ctx 4096 16384 --passkey_oracle --out $O/conv_eval_grpo2.jsonl > $O/conv_eval_grpo2.log 2>&1
echo GRPO2_DONE >> $O/conv_eval_grpo2.log
