# paths shared by the benchmark scripts (sourced)
export B=${B:-/tmp/qwen-bench} O=${O:-$PWD/qwen-bench}
N=${N:-$(nproc)}
REPO=$(cd "$HERE/../../.." && pwd)
# every path can be overridden: gemma4-opt/scripts/bench reuses these scripts for another model
STOCK=${STOCK:-$B/work/llama.cpp/build/bin}; FORK=${FORK:-$B/work/llama.cpp-engram/build/bin}
F16=${F16:-$B/models/Qwen3.5-4B-F16.gguf}; BF16=${BF16:-$B/models/Qwen_Qwen3.5-4B-bf16.gguf}
OURS=${OURS:-$B/models/Qwen3.5-4B-KVOPT-2.74.gguf}
# speculative decoding of our HumanEval server
OURS_ARGS=${OURS_ARGS:---spec-type draft-mtp,ngram-mod --spec-draft-n-max 3}
step() { echo "#### $(date -u +%T) $*"; }
