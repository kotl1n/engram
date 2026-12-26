#!/bin/bash
# Full benchmark: FP16 Gemma 4 12B on stock llama.cpp against our model and engine.
# Builds both, fetches models and data, then measures speed, HumanEval and MMLU with the
# scripts of qwen35-opt. Every step is resumable: run it again after an interruption.
#   usage: run.sh            (B = work dir with ~75 GB free, O = results dir)
# Needs: ~64 GB RAM for the FP16 baseline, x86 CPU, gcc/g++, git, curl, patch, python3 with venv.
set -eo pipefail
G=$(cd "$(dirname "$0")" && pwd)
export HERE=$(cd "$G/../../../qwen35-opt/scripts/bench" && pwd)
export B=${B:-/tmp/gemma-bench} O=${O:-$PWD/gemma-bench}
export N=${N:-$(nproc)}
export F16=$B/models/gemma-4-12B-it-F16.gguf BF16=$B/models/gemma-4-12B-it-bf16.gguf
export OURS=${OURS:-$B/models/gemma-4-12b-it-qat-q4_0.gguf}
MTP=$B/models/mtp-gemma-4-12B-it-Q8_0.gguf
export OURS_ARGS=${OURS_ARGS:--md $MTP --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3}
# parallel MMLU processes: two FP16 copies (plus their repacked weights) only fit a really big machine
export K=${K:-$(awk '/MemTotal/ {print ($2 > 1e8) ? 2 : 1}' /proc/meminfo)}
# llama-server keeps up to 8 GB of old prompts in RAM by default; with a 12B model that can run out of memory
export SERVER_ARGS=${SERVER_ARGS:---cache-ram 0 --ctx-checkpoints 0}
export EG_KVSEL=${EG_KVSEL-}   # Engram off for Gemma: it changes the outputs, see README
. "$HERE/common.sh"
mkdir -p $B/models $B/data/qwen $O/results $O/logs

step download
H=$REPO/qwen35-opt/scripts/hfdl.py
python3 -I $H google/gemma-4-12B-it-qat-q4_0-gguf $B/models gemma-4-12b-it-qat-q4_0.gguf
python3 -I $H bartowski/gemma-4-12B-it-GGUF $B/models gemma-4-12B-it-bf16.gguf mtp-gemma-4-12B-it-Q8_0.gguf

bash "$HERE/build_engines.sh"
export PATH=$B/venv/bin:$PATH

step make-f16
[ -f $F16 ] || $STOCK/llama-quantize $BF16 $F16 F16 $N > $O/logs/quantize_f16.log 2>&1
ls -l $B/models

step data
if [ ! -f $B/data/mmlu_all.jsonl ]; then
  $B/venv/bin/python -I $HERE/fetch.py $B/data/qwen $REPO/qwen35-opt/scripts/fetch_gen.py
  python3 -I $G/../gemma_data.py $B/data $B/data/qwen/humaneval.jsonl $B/data/qwen/mmlu_all.jsonl
fi
step setup-DONE

bash "$HERE/speed.sh" 2>&1 | tee "$O/results/speed.txt"
bash "$HERE/he.sh" 2>&1 | tee "$O/logs/he.log"
bash "$HERE/mmlu.sh" 2>&1 | tee "$O/logs/mmlu.log"
echo ALL-DONE
