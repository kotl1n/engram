#!/bin/bash
# full HumanEval, one problem at a time, all threads
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
D=$B/data/humaneval.jsonl; H=$REPO/qwen35-opt/scripts/he_server.py
for who in ${WHO:-ours f16}; do
  step he-$who
  if [ $who = ours ]; then
    EG_KVSEL=16,8 python3 -I $H $FORK/llama-server $OURS $D $O/results/he_ours.jsonl -- -t $N --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3
  else
    python3 -I $H $STOCK/llama-server $F16 $D $O/results/he_f16.jsonl -- -t $N
  fi
done
python3 -I $REPO/qwen35-opt/scripts/score_code.py $O/results/he_*.jsonl
step he-DONE
