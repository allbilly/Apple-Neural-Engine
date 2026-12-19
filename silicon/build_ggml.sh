#!/usr/bin/env bash
set -euo pipefail
runtime=$(realpath "$1")
source_dir=$(realpath "$2")
backend=$3
build=$4
extra=()
checks=()
if grep -q 'option(FREEANE_SUM_ROWS ' "$source_dir/ggml/src/ggml-freeane/CMakeLists.txt"; then
    extra+=(-DFREEANE_SUM_ROWS=ON)
    checks+=(SUM_ROWS)
fi
cmake -S "$source_dir" -B "$build" -DGGML_FREEANE=ON \
    -DFREEANE_SOURCE="$runtime" -DFREEANE_BACKEND="$backend" \
    -DFREEANE_RTL_ROOT="$PWD" "${extra[@]}" -DCMAKE_BUILD_TYPE=Release
targets=(test-backend-ops)
if [[ $backend != RTL ]]; then targets+=(llama-simple); fi
cmake --build "$build" -j"${JOBS:-3}" --target "${targets[@]}"
if [[ $backend == HW ]]; then
    flock "$HOME/ane.lock" bash silicon/check_ggml.sh "$build/bin/test-backend-ops" "$backend" "${checks[@]}"
else
    bash silicon/check_ggml.sh "$build/bin/test-backend-ops" "$backend" "${checks[@]}"
fi
