#!/bin/bash
# full MMLU in K parallel processes (quality only; speed is measured by speed.sh)
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
K=${K:-$((N >= 16 ? 4 : 1))}; T=$((N / K))
# MMLU_N=1140 takes the first 1140 questions (20 per subject) on a slow machine
if ! ls $B/data/mmlu_shard_* > /dev/null 2>&1; then
  head -n ${MMLU_N:-100000} $B/data/mmlu_all.jsonl > $B/data/mmlu_run.jsonl
  (cd $B/data && split -n r/$K -d mmlu_run.jsonl mmlu_shard_)
fi
for who in ${WHO:-ours f16}; do
  [ $who = ours ] && who=ours:q-fork:$OURS || who=f16:q-stock:$F16
  IFS=: read -r name tool model <<< "$who"; step mmlu-$name
  for f in $B/data/mmlu_shard_*; do
    i=${f##*_}
    $B/work/build/$tool/qeval mc -m $model -t $f -j $O/results/mmlu_${name}_$i.json --threads $T > $O/logs/mmlu_${name}_$i.log 2>&1 &
  done
  wait
done
step mmlu-DONE
