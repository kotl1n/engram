#!/bin/bash
# generation speed after a long context; Engram (EG_KVSEL) only matters here
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
run() { local name=$1 bin=$2 model=$3; echo "== $name $(date -u +%T)"
  python3 -I $HERE/long_server.py $bin/llama-server $model $B/data/mmlu_all.jsonl -- -t $N 2>&1 | tail -2; }
run long-stock-f16 $STOCK $F16
run long-fork-ours $FORK $OURS
EG_KVSEL=16,8 run long-fork-ours-kvsel $FORK $OURS
step long-DONE
