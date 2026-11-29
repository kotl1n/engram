#!/bin/bash
# RULER-подобные задачи на моделях с нуля (PG19, ~65M): full / local / engram / engram+reread.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
PYTHONPATH=~/engpkgs:$PYTHONPATH $PY ruler_scratch.py --ckpt runs/pg19_full/ckpt.pt runs/pg19_local/ckpt.pt runs/pg19_engram/ckpt.pt \
    runs/pg19_reread/ckpt.pt --data data/pg19_val.bin --ctx 2048 4096 --n 20 --out $O/ruler_scratch.jsonl > $O/ruler_scratch.log 2>&1
