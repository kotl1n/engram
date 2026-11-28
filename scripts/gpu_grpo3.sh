#!/bin/bash
# GRPO: семплы перечитываются в порядке семплирования, mem_bias zero при обучении, temp 2.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
BASE=runs/lin_engram_re16
$PY convert_hf.py grpo --model models/lin --data data/lin_train.bin --adapter $BASE --route_every 16 --mem_bias zero --temp 2 \
    --steps 200 --seq 4096 --group 8 --out runs/lin_engram_grpo3 > $O/conv_grpo3.log 2>&1
for mb in zero renorm; do
  $PY convert_hf.py eval --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 16384 32768 --n 2 --skip_full \
      --mem_bias $mb --passkey --passkey_ctx 4096 16384 --out $O/conv_eval_grpo3.jsonl > $O/conv_eval_grpo3_$mb.log 2>&1
done
echo GRPO3_DONE >> $O/conv_eval_grpo3_renorm.log
