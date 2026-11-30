#!/bin/bash
# Откуда скачки NLL на длинном тексте: Engram / без памяти / полная модель (окна 4k и 32k), по книгам.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
$PY nll_analysis.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --length 1048576 --seed 3 \
    --out $O/nlla_1m.json > $O/nlla.log 2>&1
