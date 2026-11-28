#!/bin/bash
# recall: full / local / engram последовательно
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
for m in engram full local; do
  $PY train.py --task recall --mode $m --preset small --seq 1024 --bs 16 --steps ${STEPS:-3000} \
     --lr 1e-3 --amp --eval_every 250 --needles 8 --out runs/recall_$m > $O/recall_$m.log 2>&1
done
echo ALL_DONE > $O/exp2.log
