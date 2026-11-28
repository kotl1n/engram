#!/bin/bash
# Перезамер скорости генерации с честным бейзлайном full (предвыделенный KV-кэш).
PY=${PY:-python}; O=${O:-logs}; mkdir -p $O
cd "$(dirname "$0")/.."
while pgrep -f "train.py" > /dev/null; do sleep 30; done
$PY bench.py --preset small --modes full engram --ctx 4096 32768 131072 262144 --decode 256 > $O/bench2.log 2>&1
$PY bench.py --preset small --modes engram --ctx 262144 --decode 256 --backend disk --disk_dir $HOME >> $O/bench2.log 2>&1
echo BENCH_DONE >> $O/bench2.log
