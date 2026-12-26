#!/bin/bash
# stock llama.cpp (from the llama-cpp-python sdist) and the engram fork, plus qeval for both
set -eo pipefail
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
mkdir -p $B/work $O/logs
step venv
[ -x $B/venv/bin/cmake ] || { python3 -m venv $B/venv && $B/venv/bin/pip install -q cmake ninja pyarrow; }
export PATH=$B/venv/bin:$PATH CMAKE_GENERATOR=Ninja
step build
W=$B/work STOCK=1 bash $REPO/engine/qwen35/build.sh > $O/logs/build.log 2>&1
for pair in stock:llama.cpp fork:llama.cpp-engram; do
  cmake -S $REPO/qwen35-opt/tools -B $B/work/build/q-${pair%:*} -DLLAMA_DIR=$B/work/${pair#*:} >> $O/logs/build.log 2>&1
  cmake --build $B/work/build/q-${pair%:*} --target qeval >> $O/logs/build.log 2>&1
done
