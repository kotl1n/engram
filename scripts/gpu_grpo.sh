#!/bin/bash
# Потолок (оракул: чанк с паролем подставлен принудительно), затем GRPO для роутера и оценка.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
BASE=runs/lin_engram_re16; [ -f $BASE/engram_adapter.pt ] || BASE=runs/lin_engram
$PY convert_hf.py eval --model models/lin --adapter $BASE --data data/lin_val.bin --ctx 4096 --n 1 --skip_full \
    --passkey --passkey_ctx 4096 16384 --passkey_oracle --out $O/conv_oracle.jsonl > $O/conv_oracle.log 2>&1
$PY convert_hf.py grpo --model models/lin --data data/lin_train.bin --adapter $BASE --route_every 16 \
    --steps 300 --seq 4096 --group 8 --out runs/lin_engram_grpo > $O/conv_grpo.log 2>&1
$PY convert_hf.py eval --model models/lin --adapter runs/lin_engram_grpo --data data/lin_val.bin --ctx 4096 16384 32768 --n 2 --skip_full \
    --passkey --passkey_ctx 4096 16384 --passkey_oracle --out $O/conv_eval_grpo.jsonl > $O/conv_eval_grpo.log 2>&1
echo GRPO_DONE >> $O/conv_eval_grpo.log
