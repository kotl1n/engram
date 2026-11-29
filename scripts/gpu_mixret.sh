#!/bin/bash
# Дообучение моделей PG19 с примесью задач поиска (50% строк батча), одинаково для всех режимов,
# затем RULER-подобная оценка на отложенных книгах.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
export PYTHONPATH=~/engpkgs:$PYTHONPATH
for m in full local engram reread; do
  $PY train.py --task text --data data/pg19_train.bin --val data/pg19_val.bin --init runs/pg19_$m/ckpt.pt \
     --seq 4096 --bs 4 --accum 2 --steps ${STEPS:-1500} --lr 3e-4 --warmup 50 --amp --eval_every 500 \
     --mix_retrieval 0.5 --retrieval_near 0.4 --seed 1 --out runs/pg19r_$m > $O/pg19r_$m.log 2>&1
done
$PY ruler_scratch.py --ckpt runs/pg19r_full/ckpt.pt runs/pg19r_local/ckpt.pt runs/pg19r_engram/ckpt.pt runs/pg19r_reread/ckpt.pt \
    --data data/pg19_val.bin --ctx 2048 4096 --n 20 --seed 21 --simple --out $O/ruler_scratch_r.jsonl > $O/ruler_scratch_r.log 2>&1
