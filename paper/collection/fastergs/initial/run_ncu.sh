#!/usr/bin/env bash
set -euo pipefail
root=/data/peiminnan/gsprof-new-baselines-20260905/fastergs
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH=/data/peiminnan/cuda-11.8/lib64:/data/peiminnan/anaconda3/envs/gaussian_splatting/lib/python3.10/site-packages/torch/lib
mkdir -p "$root/ncu"
# Wait for ordinary timings to finish so profiler replay cannot perturb them.
while [[ ! -f "$root/results/TIMINGS_DONE" ]]; do sleep 10; done
for variant in basis gaussian_backward optimized_torch_adam optimized_fused_adam; do
  for stage in forward backward update; do
    run=truck_${variant}_${stage}_ncu_r1
    /usr/local/cuda-12.1/bin/ncu --profile-from-start off --target-processes all --csv --page raw \
      --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \
      --log-file "$root/ncu/$run.csv" \
      "$root/venv/bin/python" "$root/scripts/probe.py" --scene truck --variant "$variant" --views 0 --warmup 2 --repeats 1 \
      --ncu-stage "$stage" --output "$root/results/$run" > "$root/logs/$run.log" 2>&1
    # ncu may return zero on permission failure; require an actual metric record.
    grep -q 'dram__bytes_read.sum' "$root/ncu/$run.csv"
  done
done
date -u > "$root/results/NCU_DONE"
chown -R peiminnan:peiminnan "$root/ncu" "$root/results" "$root/logs"
