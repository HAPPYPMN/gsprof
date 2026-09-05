#!/usr/bin/env bash
set -euo pipefail
root=/data/peiminnan/gsprof-new-baselines-20260905/fastergs
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
for variant in basis gaussian_backward optimized_torch_adam optimized_fused_adam; do
  run=bonsai_${variant}_timing_r2
  "$root/venv/bin/python" "$root/scripts/probe.py" --scene bonsai --variant "$variant" --views 0,1,2,3 --warmup 5 --repeats 30 --output "$root/results/$run" > "$root/logs/$run.log" 2>&1
done
date -u > "$root/results/TIMINGS_DONE"
