#!/bin/bash
# Recall с curriculum; на оценке иголки дальше n_layer*2C = 1024 токенов,
# то есть вне досягаемости эстафеты локальных окон через слои.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
while pgrep -f gpu_exp3.sh > /dev/null; do sleep 60; done
for m in engram local full; do
  $PY train.py --task recall --mode $m --preset small --seq 2048 --bs 16 --steps ${STEPS:-3000} \
     --lr 1e-3 --amp --eval_every 250 --needles 8 --curriculum 0.5 --out runs/recall2_$m > $O/recall2_$m.log 2>&1
done
echo ALL_DONE > $O/exp4.log
