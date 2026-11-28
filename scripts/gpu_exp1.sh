#!/bin/bash
# Эксперимент 1: multi-needle recall (full / local / engram) + подготовка PG19.
# PY — интерпретатор с torch, O — куда складывать логи.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
for m in full local engram; do
  nohup $PY train.py --task recall --mode $m --preset small --seq 2048 --bs 32 --steps 6000 \
     --lr 1e-3 --amp --eval_every 500 --needles 8 --out runs/recall_$m > $O/recall_$m.log 2>&1 &
done
pip install --target ~/engpkgs datasets tiktoken > $O/pip2.log 2>&1
PYTHONPATH=~/engpkgs $PY prepare_data.py --dataset pg19 --max_tokens 200000000 > $O/prep.log 2>&1
echo PREP_DONE >> $O/prep.log
