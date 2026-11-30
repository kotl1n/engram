#!/bin/bash
# Широкое точное окно: NLL на том же 1M-тексте (seed 3) с окном 8 и 32 чанка; поиск на 128k с окном 32.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
A=runs/lin_engram_grpo4
$PY nll_analysis.py --model models/lin --adapter $A --data data/lin_val.bin --length 1048576 --seed 3 --window_chunks 8 \
    --methods engram --out $O/nlla_w8.json > $O/nlla_w.log 2>&1
$PY nll_analysis.py --model models/lin --adapter $A --data data/lin_val.bin --length 1048576 --seed 3 --window_chunks 32 \
    --methods engram local --out $O/nlla_w32.json >> $O/nlla_w.log 2>&1
$PY long_ctx.py --model models/lin --adapter $A --data data/lin_val.bin --seed 5 --lengths 131072 --needles 10 --window_chunks 32 \
    --variants token token_joint oracle oracle_joint --full_max 0 --out $O/long_w32.jsonl >> $O/nlla_w.log 2>&1
echo WIN_DONE >> $O/nlla_w.log
