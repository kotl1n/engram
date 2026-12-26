#!/bin/bash
# Build the forked llama.cpp.   usage: W=work engine/qwen35/build.sh
# STOCK=1 also builds the unpatched copy (for before/after comparisons) in $W/llama.cpp.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${W:?set W=<work dir>}"; W=$(cd "$W" && pwd)
VENDOR=$W/sdist/llama_cpp_python-0.3.38/vendor/llama.cpp
if [ ! -d "$VENDOR" ]; then
  mkdir -p "$W/sdist"
  # fetched directly: "pip download --no-binary" would also build cmake from source
  URL=$(curl -sSf https://pypi.org/pypi/llama-cpp-python/0.3.38/json |
        python3 -c 'import sys,json; print([u["url"] for u in json.load(sys.stdin)["urls"] if u["packagetype"]=="sdist"][0])')
  curl -sSfL -o "$W/sdist/llama_cpp_python-0.3.38.tar.gz" "$URL"
  tar -xzf "$W"/sdist/llama_cpp_python-0.3.38.tar.gz -C "$W/sdist"
fi
build() {  # source dir
  cmake -S "$1" -B "$1/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
  cmake --build "$1/build" -j"$(nproc)" --target llama-bench llama-server llama-cli llama-quantize
}
SRC=$W/llama.cpp-engram
if [ ! -d "$SRC" ]; then
  cp -r "$VENDOR" "$SRC"
  patch -d "$SRC" -p1 < "$HERE/llama.cpp.patch"
fi
build "$SRC"
cmake -S "$HERE/tools" -B "$W/build/engine-tools" -DLLAMA_DIR="$SRC"
cmake --build "$W/build/engine-tools" -j"$(nproc)"
if [ "${STOCK:-0}" = 1 ]; then
  [ -d "$W/llama.cpp" ] || cp -r "$VENDOR" "$W/llama.cpp"
  build "$W/llama.cpp"
fi
echo "fork: $SRC/build/bin   tools: $W/build/engine-tools"
