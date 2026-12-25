#!/bin/bash
# llama-bench with all threads on an otherwise idle machine; peak memory of each process
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
run() { local name=$1 bin=$2 model=$3; shift 3; echo "== $name $(date -u +%T)"
  python3 -I $REPO/qwen35-opt/scripts/rss.py $bin/llama-bench -m $model "$@" 2>&1 | grep -E "^\| |peak_rss"; }
SCALE=4; for t in 8 12 16 20 24 32 48 64; do [ $t -le $N ] && SCALE=$SCALE,$t; done
for round in 1 2; do
  echo "#### round $round, $N threads"
  run stock-f16  $STOCK $F16  -t $N -p 512 -n 128 -r 3
  run fork-ours  $FORK  $OURS -t $N -p 512 -n 128 -r 3
  run stock-bf16 $STOCK $BF16 -t $N -p 512 -n 128 -r 3
  run stock-ours $STOCK $OURS -t $N -p 512 -n 128 -r 3
done
echo "#### thread scaling"
run scale-stock-f16 $STOCK $F16  -t $SCALE -p 512 -n 64 -r 2
run scale-fork-ours $FORK  $OURS -t $SCALE -p 512 -n 64 -r 2
echo "#### generation after 16384 tokens of context"
run long-stock-f16 $STOCK $F16  -t $N -c 16512 -p 0 -n 0 -pg 16384,64 -r 1
run long-fork-ours $FORK  $OURS -t $N -c 16512 -p 0 -n 0 -pg 16384,64 -r 1
EG_KVSEL=16,8 run long-fork-ours-kvsel $FORK $OURS -t $N -c 16512 -p 0 -n 0 -pg 16384,64 -r 1
step speed-DONE
