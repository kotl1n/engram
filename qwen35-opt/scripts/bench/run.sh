#!/bin/bash
# Full benchmark: FP16 Qwen3.5-4B on stock llama.cpp against KVOPT-2.74 on the engram fork.
# Builds both, fetches models and data, then measures speed, HumanEval and MMLU. Every step is
# resumable: run it again after an interruption.
#   usage: run.sh            (B = work dir with ~40 GB free, O = results dir)
# Needs: x86 CPU, gcc/g++, git, curl, patch, python3 with venv. cmake and ninja are installed into a venv.
set -eo pipefail
export HERE=$(cd "$(dirname "$0")" && pwd)
export B=${B:-/tmp/qwen-bench} O=${O:-$PWD/qwen-bench}
export N=${N:-$(nproc)}
mkdir -p "$B/models" "$B/data" "$O/results" "$O/logs"
bash "$HERE/setup.sh"
bash "$HERE/speed.sh" 2>&1 | tee "$O/results/speed.txt"
bash "$HERE/he.sh" 2>&1 | tee "$O/logs/he.log"
bash "$HERE/mmlu.sh" 2>&1 | tee "$O/logs/mmlu.log"
echo ALL-DONE
