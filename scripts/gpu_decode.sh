#!/bin/bash
# Выбор памяти при генерации: lag / token / quest / oracle (RULER-подобные задачи, 4k).
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
for rk in 8; do
  $PY ruler_decode.py --model models/lin --adapter runs/lin_engram_grpo3 --data data/lin_val.bin --ctx 4096 --n 15 --variants full lag token quest oracle \
      --mem_bias zero --reread_k $rk --out $O/ruler_decode.jsonl > $O/ruler_decode_$rk.log 2>&1
done
echo DECODE_ALL_DONE >> $O/ruler_decode_8.log
