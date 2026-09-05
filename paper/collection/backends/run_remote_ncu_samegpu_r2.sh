#!/usr/bin/env bash
set -u

root=/data/peiminnan/fig8-same-input-r1
ncu=/usr/local/cuda-12.1/bin/ncu
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum
source=/data/peiminnan/gaussian-splatting/data/truck
model=/data/peiminnan/gaussian-splatting/output/truck
adapters=$root/adapters
common=(--source "$source" --model "$model" --iteration 30000 --resolution 800 --height 446 --views 0,1,2,3 --warmup 5 --repeats 1)
gpu=0
mkdir -p "$root/ncu" "$root/logs" "$root/results" "$root/provenance"

run_profile() {
  local cwd=$1 python=$2 adapter=$3 name=$4 torch_lib=$5 extra_pythonpath=${6:-}
  local pythonpath=$adapters
  [[ -n "$extra_pythonpath" ]] && pythonpath=$extra_pythonpath:$pythonpath
  (
    cd "$cwd" || exit
    env CUDA_VISIBLE_DEVICES="$gpu" FIG8_NCU_CAPTURE=1 \
      GRAPHDECO_REPO=/data/peiminnan/gaussian-splatting-official-legacy \
      PYTHONPATH="$pythonpath" LD_LIBRARY_PATH="$torch_lib:/data/peiminnan/cuda-11.8/lib64" \
      "$ncu" --profile-from-start off --target-processes all --csv --page raw \
      --metrics "$metrics" --log-file "$root/ncu/${name}_samegpu_allviews_r2.csv" \
      "$python" "$adapter" "${common[@]}" --output "$root/results/${name}_ncu_samegpu_allviews_r2"
  ) >"$root/logs/${name}_ncu_samegpu_allviews_r2.log" 2>&1
  local status=$?
  printf '%s,%s\n' "$name" "$status" | tee -a "$root/provenance/ncu_samegpu_exit_codes.csv"
  return "$status"
}

: > "$root/provenance/ncu_samegpu_exit_codes.csv"
run_profile /data/peiminnan/gaussian-splatting-official-legacy \
  /data/peiminnan/3dgs-qfig-r2-20260830/measurement_r2/venv/base21_attempt3/bin/python \
  "$adapters/graphdeco_probe.py" graphdeco \
  /data/peiminnan/anaconda3/envs/gaussian_splatting/lib/python3.10/site-packages/torch/lib || exit $?
run_profile /data/peiminnan/3dgs-qfig-r2-20260830/src/gsplat \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/gsplat/bin/python \
  "$adapters/gsplat_r2.py" gsplat \
  /data/peiminnan/anaconda3/envs/3dgs_arch/lib/python3.10/site-packages/torch/lib || exit $?
run_profile /data/peiminnan/3dgs-qfig-r2-20260830/src/stopthepop \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/stopthepop/bin/python \
  "$adapters/stopthepop_r2.py" stopthepop \
  /data/peiminnan/anaconda3/envs/gaussian_splatting/lib/python3.10/site-packages/torch/lib || exit $?
run_profile /data/peiminnan/3dgs-qfig-r2-20260830/src/speedy_splat \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/speedy_splat/bin/python \
  "$adapters/speedy_r2.py" speedy \
  /data/peiminnan/anaconda3/envs/gaussian_splatting/lib/python3.10/site-packages/torch/lib || exit $?

(
  cd "$root/src/flashgs" || exit
  env CUDA_VISIBLE_DEVICES="$gpu" FIG8_NCU_CAPTURE=1 \
    PYTHONPATH="$root/src/flashgs:$adapters" \
    LD_LIBRARY_PATH=/data/peiminnan/anaconda3/envs/3dgs_arch/lib/python3.10/site-packages/torch/lib:/data/peiminnan/cuda-11.8/lib64 \
    "$ncu" --profile-from-start off --target-processes all --csv --page raw \
    --metrics "$metrics" --log-file "$root/ncu/flashgs_samegpu_allviews_r2.csv" \
    /data/peiminnan/3dgs-qfig-r2-20260830/venv/gsplat/bin/python \
    "$adapters/flashgs_probe.py" --source "$source" --model "$model" --iteration 30000 \
    --width 800 --height 446 --views 0 1 2 3 --warmup 5 --repeats 1 \
    --output "$root/results/flashgs_ncu_samegpu_allviews_r2"
) >"$root/logs/flashgs_ncu_samegpu_allviews_r2.log" 2>&1
status=$?
printf 'flashgs,%s\n' "$status" | tee -a "$root/provenance/ncu_samegpu_exit_codes.csv"
exit "$status"
