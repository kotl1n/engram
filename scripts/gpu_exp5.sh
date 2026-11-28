#!/bin/bash
# Recall с curriculum; на оценке иголки дальше n_layer*2C = 1024 токенов.
# Сравнение: engram + перечитывание / engram / local.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
while pgrep -f gpu_exp3.sh > /dev/null; do sleep 30; done
run() { $PY train.py --task recall --preset small --seq 2048 --bs 16 --steps ${STEPS:-3000} \
     --lr 1e-3 --amp --eval_every 250 --needles 4 --curriculum 0.5 "$@"; }
run --mode engram --reread_k 4 --out runs/recall3_reread > $O/recall3_reread.log 2>&1
run --mode engram              --out runs/recall3_engram > $O/recall3_engram.log 2>&1
run --mode local               --out runs/recall3_local  > $O/recall3_local.log 2>&1
echo ALL_DONE > $O/exp5.log
