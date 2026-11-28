#!/bin/bash
# Обучение роутера по вниманию исходной модели + оценка (NLL, passkey).
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
while pgrep -f gpu_convert2.sh > /dev/null; do sleep 30; done
BASE=runs/lin_engram_re16; [ -f $BASE/engram_adapter.pt ] || BASE=runs/lin_engram
$PY convert_hf.py distill-router --model models/lin --data data/lin_train.bin --adapter $BASE --route_every 16 \
    --steps 400 --seq 4096 --out runs/lin_engram_rt > $O/conv_router.log 2>&1
$PY convert_hf.py eval --model models/lin --adapter runs/lin_engram_rt --data data/lin_val.bin --ctx 4096 16384 32768 --n 2 --skip_full \
    --passkey --passkey_ctx 4096 16384 --out $O/conv_eval_rt.jsonl > $O/conv_eval_rt.log 2>&1
echo RT_DONE >> $O/conv_eval_rt.log
