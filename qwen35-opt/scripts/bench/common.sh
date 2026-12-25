# paths shared by the benchmark scripts (sourced)
export B=${B:-/tmp/qwen-bench} O=${O:-$PWD/qwen-bench}
N=${N:-$(nproc)}
REPO=$(cd "$HERE/../../.." && pwd)
STOCK=$B/work/llama.cpp/build/bin; FORK=$B/work/llama.cpp-engram/build/bin
F16=$B/models/Qwen3.5-4B-F16.gguf; BF16=$B/models/Qwen_Qwen3.5-4B-bf16.gguf; OURS=$B/models/Qwen3.5-4B-KVOPT-2.74.gguf
step() { echo "#### $(date -u +%T) $*"; }
