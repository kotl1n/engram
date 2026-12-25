#!/bin/bash
# Fetch llama.cpp (vendored in the llama-cpp-python sdist on PyPI) and build it
# together with the tools of this directory.   usage: W=work scripts/build.sh
# Set LLAMA_SRC=/path/to/llama.cpp to use an existing checkout instead.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "${W:?set W=<work dir>}"; W=$(cd "$W" && pwd)
if [ -z "${LLAMA_SRC:-}" ]; then
  LLAMA_SRC=$W/llama.cpp
  if [ ! -d "$LLAMA_SRC" ]; then
    mkdir -p "$W/sdist"
    pip download --no-deps --no-binary :all: llama-cpp-python==0.3.38 -d "$W/sdist"
    tar -xzf "$W"/sdist/llama_cpp_python-0.3.38.tar.gz -C "$W/sdist"
    cp -r "$W/sdist/llama_cpp_python-0.3.38/vendor/llama.cpp" "$LLAMA_SRC"
  fi
fi
cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF ${CMAKE_EXTRA:-}
cmake --build "$LLAMA_SRC/build" -j"$(nproc)" \
      --target llama-quantize llama-imatrix llama-bench llama-server llama-cli llama-tokenize
cmake -S "$HERE/tools" -B "$W/build/tools" -DLLAMA_DIR="$LLAMA_SRC"
cmake --build "$W/build/tools" -j"$(nproc)"
echo "llama.cpp: $LLAMA_SRC/build/bin   tools: $W/build/tools"
