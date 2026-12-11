#!/usr/bin/env bash
# Alternating runs with a cooldown before each one and 1 Hz GPU telemetry.
# Cleaned-up version of the script used for results-cooldown/ (same benchmark
# arguments and cooldown rule; paths turned into parameters).
# Usage: benchmark-cooldown.sh MODEL BUILD_STANDARD BUILD_MMQ OUTPUT_DIR
set -euo pipefail
model=${1:?GGUF model required}
standard=${2:?standard build directory required}
mmq=${3:?MMQ build directory required}
out=${4:?output directory required}
mkdir -p "$out"
temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits; }
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu,pstate,clocks_throttle_reasons.active,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.sw_power_cap --format=csv -l 1 > "$out/telemetry.csv" &
monitor=$!
trap 'kill $monitor' EXIT
i=0
for variant in 86 86-mmq 86-mmq 86 86-mmq 86 86 86-mmq; do
  i=$((i+1))
  build=$standard
  if [[ $variant == 86-mmq ]]; then build=$mmq; fi
  # wait until the GPU is at 58 C or below (at most 3 minutes)
  for _ in $(seq 60); do (( $(temp) <= 58 )) && break; sleep 3; done
  echo "$i $variant start_temp=$(temp) $(date +%T.%N)" | tee -a "$out/order.txt"
  "$build/bin/llama-bench" -m "$model" -p 512,2048 -n 32,128 -r 5 -ngl 99 -fa on -o json > "$out/$i-$variant.json" 2> "$out/$i-$variant.log"
  echo "$i $variant end_temp=$(temp) $(date +%T.%N)" | tee -a "$out/order.txt"
done
