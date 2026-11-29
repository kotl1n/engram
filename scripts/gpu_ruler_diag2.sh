#!/bin/bash
# Мешают ли слоты энграмм: оракул и «перечитать всё» с энграммами и без (4k, 20 попыток).
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
while pgrep -f gpu_ruler_diag.sh > /dev/null; do sleep 20; done
$PY ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 20 --seed 11 \
    --mem_bias zero --tasks niah_single niah_multikey niah_multivalue \
    --variants oracle oracle_noslots allrr allrr_noslots --out $O/ruler_diag.jsonl > $O/ruler_diag2.log 2>&1
