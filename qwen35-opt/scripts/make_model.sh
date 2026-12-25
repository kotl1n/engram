#!/bin/bash
# Build the optimized GGUF with stock llama.cpp. Needs: llama-quantize, ~12 GB free disk.
#   usage: scripts/make_model.sh SIZE [workdir]     SIZE is one of the recipes, e.g. 2.74
# Downloads the public BF16 GGUF (bartowski/Qwen_Qwen3.5-4B-GGUF) if it is not there yet.
set -eu
SIZE=$1
HERE=$(cd "$(dirname "$0")/.." && pwd)
W=${2:-$HERE/work}
QUANTIZE=${QUANTIZE:-llama-quantize}
mkdir -p "$W"
BF16=$W/Qwen_Qwen3.5-4B-bf16.gguf
[ -f "$BF16" ] || python3 -I "$HERE/scripts/hfdl.py" bartowski/Qwen_Qwen3.5-4B-GGUF "$W" Qwen_Qwen3.5-4B-bf16.gguf
"$QUANTIZE" --imatrix "$HERE/recipes/imatrix_head.gguf" --pure \
    --tensor-type-file "$HERE/recipes/$SIZE.recipe" "$BF16" "$W/Qwen3.5-4B-KVOPT-$SIZE.gguf" Q4_K
echo "done: $W/Qwen3.5-4B-KVOPT-$SIZE.gguf"
