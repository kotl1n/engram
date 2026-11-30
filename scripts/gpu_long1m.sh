#!/bin/bash
# Длинный контекст: 32k..1M (и 2M), Engram (адаптер grpo4, без слотов, бюджет 8, уплотнение позиций) vs полная модель до 128k.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
ls -la data/lin_val.bin > $O/long1m.log
$PY long_ctx.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin \
    --lengths 32768 131072 524288 1048576 --needles 10 --full_max 131072 --out $O/long1m.jsonl >> $O/long1m.log 2>&1
$PY long_ctx.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --seed 4 \
    --lengths 2097152 --needles 10 --variants token token_joint oracle_joint --full_max 0 --out $O/long1m.jsonl >> $O/long1m.log 2>&1
echo LONG_ALL_DONE >> $O/long1m.log
