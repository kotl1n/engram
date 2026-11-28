#!/bin/bash
# Recall (preset recall: 4 слоя => оценка на иголках дальше 4*2*64 = 512 токенов) + PG19 с перечитыванием.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
[ -n "$SKIP_WAIT" ] || true
run() { $PY train.py --task recall --preset recall --seq 1024 --bs 32 --steps ${STEPS:-4000} \
     --lr 5e-4 --amp --eval_every 250 --needles 4 --curriculum 0.5 --curriculum_hold 0.15 "$@"; }
run --mode engram --reread_k 4 --out runs/recall4_reread > $O/recall4_reread.log 2>&1
run --mode engram              --out runs/recall4_engram > $O/recall4_engram.log 2>&1
run --mode local               --out runs/recall4_local  > $O/recall4_local.log 2>&1
run --mode full                --out runs/recall4_full   > $O/recall4_full.log 2>&1
echo RECALL_DONE > $O/exp6.log
$PY train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --mode engram --reread_k 2 \
   --preset small --seq 4096 --bs 4 --accum 2 --steps 3000 --lr 6e-4 --warmup 200 --amp \
   --eval_every 500 --out runs/pg19_reread > $O/pg19_reread.log 2>&1
echo ALL_DONE >> $O/exp6.log
