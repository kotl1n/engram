#!/bin/bash
# stock llama.cpp (from the llama-cpp-python sdist) and the engram fork, plus qeval for both
set -eo pipefail
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
mkdir -p $B/work $O/logs
step venv
[ -x $B/venv/bin/cmake ] || { python3 -m venv $B/venv && $B/venv/bin/pip install -q cmake ninja pyarrow; }
export PATH=$B/venv/bin:$PATH CMAKE_GENERATOR=Ninja
step sdist
S=$B/work/sdist
if [ ! -d $S/llama_cpp_python-0.3.38/vendor/llama.cpp ]; then
  # fetched directly: "pip download --no-binary" would also build cmake from source
  mkdir -p $S
  URL=$(curl -sSf https://pypi.org/pypi/llama-cpp-python/0.3.38/json |
        python3 -c 'import sys,json; print([u["url"] for u in json.load(sys.stdin)["urls"] if u["packagetype"]=="sdist"][0])')
  curl -sSfL -o $S/llama_cpp_python-0.3.38.tar.gz "$URL"
  tar -xzf $S/llama_cpp_python-0.3.38.tar.gz -C $S
fi
step build
W=$B/work STOCK=1 bash $REPO/engine/qwen35/build.sh > $O/logs/build.log 2>&1
for pair in stock:llama.cpp fork:llama.cpp-engram; do
  cmake -S $REPO/qwen35-opt/tools -B $B/work/build/q-${pair%:*} -DLLAMA_DIR=$B/work/${pair#*:} >> $O/logs/build.log 2>&1
  cmake --build $B/work/build/q-${pair%:*} --target qeval >> $O/logs/build.log 2>&1
done
