#!/bin/bash
# RULER-подобные задачи: full / engram / oracle, с перечитыванием и без (адаптер после GRPO, mem_bias zero).
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
$PY ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 16384 --n 10 \
    --mem_bias zero --out $O/ruler.jsonl > $O/ruler.log 2>&1
