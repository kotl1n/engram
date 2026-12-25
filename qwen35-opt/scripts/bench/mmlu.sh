#!/bin/bash
# MMLU in blocks of 2000 questions, K parallel processes (quality only; speed is measured by speed.sh).
# Every block is finished for both models before the next one starts, so an interrupted run still
# compares them on the same questions. MMLU_N=1140 stops after the first 1140 (20 per subject).
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
K=${K:-$((N >= 16 ? 4 : 1))}; T=$((N / K)); BLOCK=${BLOCK:-2000}
total=$(wc -l < $B/data/mmlu_all.jsonl); [ -n "$MMLU_N" ] && total=$MMLU_N
for ((b = 0; b * BLOCK < total; b++)); do
  d=$B/data/mmlu_b$b; left=$((total - b * BLOCK))
  if ! ls $d/shard_* > /dev/null 2>&1; then
    mkdir -p $d
    tail -n +$((b * BLOCK + 1)) $B/data/mmlu_all.jsonl | head -n $((left < BLOCK ? left : BLOCK)) > $d/all
    (cd $d && split -n r/$K -d all shard_)
  fi
  for who in ${WHO:-ours f16}; do
    if [ $who = ours ]; then tool=q-fork; model=$OURS; else tool=q-stock; model=$F16; fi
    step mmlu-$who block $b
    for f in $d/shard_*; do
      i=${f##*_}
      $B/work/build/$tool/qeval mc -m $model -t $f -j $O/results/mmlu_${who}_b${b}_$i.json --threads $T > $O/logs/mmlu_${who}_b${b}_$i.log 2>&1 &
    done
    wait
  done
done
step mmlu-DONE
