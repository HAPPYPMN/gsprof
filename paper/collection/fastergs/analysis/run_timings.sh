#!/usr/bin/env bash
set -euo pipefail
root=/data/peiminnan/gsprof-new-baselines-20260905/fastergs
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
for scene in truck bonsai; do
  for variant in basis gaussian_backward optimized_torch_adam optimized_fused_adam; do
    run=${scene}_${variant}_timing_r1
    "$root/venv/bin/python" "$root/scripts/probe.py" --scene "$scene" --variant "$variant" --views 0,1,2,3 --warmup 5 --repeats 30 --output "$root/results/$run" > "$root/logs/$run.log" 2>&1
  done
done
date -u > "$root/results/TIMINGS_DONE"
