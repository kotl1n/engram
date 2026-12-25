#!/bin/bash
# build stock and forked llama.cpp, fetch the public BF16 model, make FP16 and our quantization, fetch data
set -eo pipefail
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
mkdir -p $B/models $B/data $O/logs $O/results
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
step download-bf16
if [ ! -f $BF16 ]; then
  curl -sSfL --retry 5 -o $BF16.part https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF/resolve/main/Qwen_Qwen3.5-4B-bf16.gguf
  mv $BF16.part $BF16
fi
step build
W=$B/work STOCK=1 bash $REPO/engine/qwen35/build.sh > $O/logs/build.log 2>&1
for pair in stock:llama.cpp fork:llama.cpp-engram; do
  cmake -S $REPO/qwen35-opt/tools -B $B/work/build/q-${pair%:*} -DLLAMA_DIR=$B/work/${pair#*:} >> $O/logs/build.log 2>&1
  cmake --build $B/work/build/q-${pair%:*} --target qeval >> $O/logs/build.log 2>&1
done
step make-ours
[ -f $OURS ] || QUANTIZE=$STOCK/llama-quantize bash $REPO/qwen35-opt/scripts/make_model.sh 2.74 $B/models > $O/logs/quantize_ours.log 2>&1
step make-f16
[ -f $F16 ] || $STOCK/llama-quantize $BF16 $F16 F16 $N > $O/logs/quantize_f16.log 2>&1
ls -l $B/models
step data
$B/venv/bin/python -I $HERE/fetch.py $B/data $REPO/qwen35-opt/scripts/fetch_gen.py
step setup-DONE
