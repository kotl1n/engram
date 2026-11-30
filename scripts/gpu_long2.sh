#!/bin/bash
# Длинный контекст после исправления (перечитывание на виртуальных позициях): 128k/512k/1M и 2M.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
$PY long_ctx.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --seed 5 \
    --lengths 131072 524288 1048576 --needles 10 --variants token_joint oracle oracle_joint --full_max 0 \
    --out $O/long2.jsonl >> $O/long2.log 2>&1
$PY long_ctx.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --seed 7 \
    --lengths 2000000 --needles 10 --variants token_joint oracle oracle_joint --full_max 0 --out $O/long2.jsonl >> $O/long2.log 2>&1
echo LONG2_DONE >> $O/long2.log
