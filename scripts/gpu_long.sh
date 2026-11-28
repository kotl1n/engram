#!/bin/bash
# Длинный контекст: обученные на 4096 чекпоинты PG19 на 64k и 128k + скорость/память генерации.
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
for ctx in 65536 131072; do
  for m in engram local full; do
    $PY eval_long.py --ckpt runs/pg19_$m/ckpt.pt --val data/pg19_val.bin --ctx $ctx --n 2 --out $O/long.jsonl >> $O/long.log 2>&1
  done
done
$PY bench.py --preset small --modes full engram --ctx 4096 32768 131072 --decode 128 >> $O/bench.log 2>&1
$PY bench.py --preset small --modes engram --ctx 131072 --decode 128 --backend disk --disk_dir $HOME >> $O/bench.log 2>&1
echo LONG_DONE >> $O/long.log
