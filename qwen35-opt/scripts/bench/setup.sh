#!/bin/bash
# build stock and forked llama.cpp, fetch the public BF16 model, make FP16 and our quantization, fetch data
set -eo pipefail
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; . "$HERE/common.sh"
mkdir -p $B/models $B/data $O/logs $O/results
export PATH=$B/venv/bin:$PATH CMAKE_GENERATOR=Ninja
bash "$HERE/build_engines.sh"
step download-bf16
if [ ! -f $BF16 ]; then
  curl -sSfL --retry 5 -o $BF16.part https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF/resolve/main/Qwen_Qwen3.5-4B-bf16.gguf
  mv $BF16.part $BF16
fi
step make-ours
[ -f $OURS ] || QUANTIZE=$STOCK/llama-quantize bash $REPO/qwen35-opt/scripts/make_model.sh 2.74 $B/models > $O/logs/quantize_ours.log 2>&1
step make-f16
[ -f $F16 ] || $STOCK/llama-quantize $BF16 $F16 F16 $N > $O/logs/quantize_f16.log 2>&1
ls -l $B/models
step data
$B/venv/bin/python -I $HERE/fetch.py $B/data $REPO/qwen35-opt/scripts/fetch_gen.py
step setup-DONE
