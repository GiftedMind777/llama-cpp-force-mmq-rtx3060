#!/usr/bin/env bash
set -euo pipefail
# Usage: benchmark.sh MODEL BUILD_NORMAL BUILD_MMQ OUTPUT_DIR
model=${1:?GGUF model required}
normal=${2:?normal build directory required}
mmq=${3:?MMQ build directory required}
out=${4:?output directory required}
mkdir -p "$out"
sha256sum "$model" > "$out/model-sha256.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv > "$out/gpu.txt"
for round in 1 2 3; do
  if (( round % 2 )); then variants=(normal mmq); else variants=(mmq normal); fi
  for variant in "${variants[@]}"; do
    build=$normal
    if [[ $variant == mmq ]]; then build=$mmq; fi
    "$build/bin/llama-bench" -m "$model" -p 512,2048 -n 32,128 -r 5 -ngl 99 -fa on -o json > "$out/${variant}-${round}.json" 2> "$out/${variant}-${round}.log"
  done
done
