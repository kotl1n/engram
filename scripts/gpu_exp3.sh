#!/bin/bash
# Текст (PG19, GPT-2 BPE): engram / local / full, одинаковый бюджет.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
for m in engram local full; do
  $PY train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --mode $m --preset small \
     --seq 4096 --bs 4 --accum 2 --steps ${STEPS:-3000} --lr 6e-4 --warmup 200 --amp --eval_every 500 \
     --out runs/pg19_$m > $O/pg19_$m.log 2>&1
done
echo ALL_DONE > $O/exp3.log
