#!/usr/bin/env bash
# Prints each lab run's latest progress lines and the GPU state; refreshed every 2 s by `watch -n 2`.
cd "$(dirname "$0")/.."
date +%H:%M:%S
nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,memory.used,power.draw --format=csv
for f in logs/lab_cwru.log logs/lab_pu_*.log; do
  [ -f "$f" ] || continue
  echo; echo "== $f"
  grep -E '^\[[0-9]+/' "$f" | tail -1
  tail -n 3 "$f"
done
