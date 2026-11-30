#!/bin/bash
# Перепроверка падения оракула на 512k (другие тексты) и 2M токенов.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
while pgrep -f gpu_long1m.sh > /dev/null; do sleep 30; done
for sd in 5 6; do
  $PY long_ctx.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --seed $sd \
      --lengths 131072 524288 --needles 10 --variants token_joint oracle oracle_joint --full_max 0 \
      --out $O/long2.jsonl >> $O/long2.log 2>&1
done
$PY long_ctx.py --model models/lin --adapter runs/lin_engram_grpo4 --data data/lin_val.bin --seed 7 \
    --lengths 2000000 --needles 10 --variants token_joint oracle oracle_joint --full_max 0 --out $O/long2.jsonl >> $O/long2.log 2>&1
echo LONG2_DONE >> $O/long2.log
