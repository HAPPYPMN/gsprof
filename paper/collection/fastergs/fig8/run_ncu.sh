#!/usr/bin/env bash
set -euo pipefail
root=/data/peiminnan/gsprof-new-baselines-20260905/fastergs
run="$root/fig8_matched_r1"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH=/data/peiminnan/cuda-11.8/lib64:/data/peiminnan/anaconda3/envs/gaussian_splatting/lib/python3.10/site-packages/torch/lib
test -f "$run/timings/manifest.json"
for view in 0 1 2 3; do
  /usr/local/cuda-12.1/bin/ncu --profile-from-start off --target-processes all --csv --page raw \
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \
    --log-file "$run/ncu/view$view.csv" \
    "$root/venv/bin/python" "$run/scripts/probe.py" --views "$view" --ncu --output "$run/ncu_view$view" \
    > "$run/logs/ncu_view$view.log" 2>&1
  grep -q 'dram__bytes_read.sum' "$run/ncu/view$view.csv"
done
chown -R peiminnan:peiminnan "$run"
date -u > "$run/NCU_DONE"
