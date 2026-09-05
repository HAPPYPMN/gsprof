#!/usr/bin/env bash
set -u

root=/data/peiminnan/fig8-same-input-r1
adapters=$root/adapters
source=/data/peiminnan/gaussian-splatting/data/truck
model=/data/peiminnan/gaussian-splatting/output/truck
common=(--source "$source" --model "$model" --iteration 30000 --resolution 800 --height 446 --views 0,1,2,3 --warmup 5 --repeats 30)
gpu=0
mkdir -p "$root/results" "$root/logs" "$root/provenance"
nvidia-smi --query-gpu=index,uuid,name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw --format=csv,noheader -i "$gpu" > "$root/provenance/same_gpu_before.csv"

run_one() {
  local cwd=$1
  local python=$2
  local adapter=$3
  local name=$4
  shift 4
  (
    cd "$cwd" || exit
    env CUDA_VISIBLE_DEVICES="$gpu" GRAPHDECO_REPO=/data/peiminnan/gaussian-splatting-official-legacy \
      PYTHONPATH="$adapters" "$python" "$adapter" "${common[@]}" "$@" \
      --output "$root/results/${name}_formal_samegpu_r2"
  ) >"$root/logs/${name}_formal_samegpu_r2.log" 2>&1
  local status=$?
  printf '%s,%s\n' "$name" "$status" | tee -a "$root/provenance/same_gpu_exit_codes.csv"
  return "$status"
}

: > "$root/provenance/same_gpu_exit_codes.csv"
run_one /data/peiminnan/gaussian-splatting-official-legacy \
  /data/peiminnan/3dgs-qfig-r2-20260830/measurement_r2/venv/base21_attempt3/bin/python \
  "$adapters/graphdeco_probe.py" graphdeco || exit $?
run_one /data/peiminnan/3dgs-qfig-r2-20260830/src/gsplat \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/gsplat/bin/python \
  "$adapters/gsplat_r2.py" gsplat || exit $?
run_one /data/peiminnan/3dgs-qfig-r2-20260830/src/stopthepop \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/stopthepop/bin/python \
  "$adapters/stopthepop_r2.py" stopthepop || exit $?
run_one /data/peiminnan/3dgs-qfig-r2-20260830/src/speedy_splat \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/speedy_splat/bin/python \
  "$adapters/speedy_r2.py" speedy || exit $?

(
  cd "$root/src/flashgs" || exit
  env CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$root/src/flashgs:$adapters" \
    /data/peiminnan/3dgs-qfig-r2-20260830/venv/gsplat/bin/python \
    "$adapters/flashgs_probe.py" --source "$source" --model "$model" --iteration 30000 \
    --width 800 --height 446 --views 0 1 2 3 --warmup 5 --repeats 30 \
    --output "$root/results/flashgs_formal_samegpu_r2"
) >"$root/logs/flashgs_formal_samegpu_r2.log" 2>&1
status=$?
printf 'flashgs,%s\n' "$status" | tee -a "$root/provenance/same_gpu_exit_codes.csv"
test "$status" -eq 0 || exit "$status"

nvidia-smi --query-gpu=index,uuid,name,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw --format=csv,noheader -i "$gpu" > "$root/provenance/same_gpu_after.csv"
