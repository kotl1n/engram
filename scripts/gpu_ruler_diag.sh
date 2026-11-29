#!/bin/bash
# Откуда разрыв оракула с полной моделью (4k, 20 попыток):
#   lowloc — нижние W слоёв видят только окно, верхние — всё (точные K/V)
#   allrr  — все старые чанки перечитаны (K/V посчитаны в локальном контексте)
#   oracle на адаптере до GRPO — не переобучился ли GRPO под формулировку passkey
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
while pgrep -f gpu_ruler.sh > /dev/null; do sleep 30; done
$PY ruler_eval.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 20 --seed 11 \
    --mem_bias zero --variants full lowloc allrr oracle engram --out $O/ruler_diag.jsonl > $O/ruler_diag.log 2>&1
$PY ruler_eval.py --model models/lin --adapter runs/lin_engram_re16 --data data/lin_val.bin --ctx 4096 --n 20 --seed 11 \
    --mem_bias zero --variants oracle engram --out $O/ruler_diag.jsonl > $O/ruler_diag_re16.log 2>&1
