#!/usr/bin/env bash
set -u

root=/data/peiminnan/fig8-same-input-r1
ncu=/usr/local/cuda-12.1/bin/ncu
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum
source=/data/peiminnan/gaussian-splatting/data/truck
model=/data/peiminnan/gaussian-splatting/output/truck
adapters=$root/adapters
common=(--source "$source" --model "$model" --iteration 30000 --resolution 800 --height 446 --views 0,1,2,3 --warmup 5 --repeats 1)

run_profile() {
  local gpu=$1
  local cwd=$2
  local python=$3
  local adapter=$4
  local name=$5
  local torch_lib=$6
  local extra_pythonpath=${7:-}
  local result=$root/results/${name}_ncu_allviews_r1
  local logfile=$root/logs/${name}_ncu_allviews_r1.log
  local report=$root/ncu/${name}_allviews_r1.csv
  local pythonpath=$adapters
  if [[ -n "$extra_pythonpath" ]]; then
    pythonpath=$extra_pythonpath:$pythonpath
  fi
  (
    cd "$cwd" || exit
    env CUDA_VISIBLE_DEVICES="$gpu" FIG8_NCU_CAPTURE=1 \
      GRAPHDECO_REPO=/data/peiminnan/gaussian-splatting-official-legacy \
      PYTHONPATH="$pythonpath" \
      LD_LIBRARY_PATH="$torch_lib:/data/peiminnan/cuda-11.8/lib64" \
      "$ncu" --profile-from-start off --target-processes all --csv --page raw \
      --metrics "$metrics" --log-file "$report" \
      "$python" "$adapter" "${common[@]}" --output "$result"
  ) >"$logfile" 2>&1 &
  PROFILE_PID=$!
}

mkdir -p "$root/ncu" "$root/logs" "$root/results"

run_profile 0 /data/peiminnan/gaussian-splatting-official-legacy \
  /data/peiminnan/3dgs-qfig-r2-20260830/measurement_r2/venv/base21_attempt3/bin/python \
  "$adapters/graphdeco_probe.py" graphdeco \
  /data/peiminnan/anaconda3/envs/gaussian_splatting/lib/python3.10/site-packages/torch/lib
p1=$PROFILE_PID
run_profile 1 /data/peiminnan/3dgs-qfig-r2-20260830/src/gsplat \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/gsplat/bin/python \
  "$adapters/gsplat_r2.py" gsplat \
  /data/peiminnan/anaconda3/envs/3dgs_arch/lib/python3.10/site-packages/torch/lib
p2=$PROFILE_PID
run_profile 2 /data/peiminnan/3dgs-qfig-r2-20260830/src/stopthepop \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/stopthepop/bin/python \
  "$adapters/stopthepop_r2.py" stopthepop \
  /data/peiminnan/anaconda3/envs/gaussian_splatting/lib/python3.10/site-packages/torch/lib
p3=$PROFILE_PID
run_profile 3 /data/peiminnan/3dgs-qfig-r2-20260830/src/speedy_splat \
  /data/peiminnan/3dgs-qfig-r2-20260830/venv/speedy_splat/bin/python \
  "$adapters/speedy_r2.py" speedy \
  /data/peiminnan/anaconda3/envs/gaussian_splatting/lib/python3.10/site-packages/torch/lib
p4=$PROFILE_PID

# FlashGS uses a different CLI for the image width and a private extension path.
(
  cd "$root/src/flashgs" || exit
  env CUDA_VISIBLE_DEVICES=4 FIG8_NCU_CAPTURE=1 \
    PYTHONPATH="$root/src/flashgs:$adapters" \
    LD_LIBRARY_PATH=/data/peiminnan/anaconda3/envs/3dgs_arch/lib/python3.10/site-packages/torch/lib:/data/peiminnan/cuda-11.8/lib64 \
    "$ncu" --profile-from-start off --target-processes all --csv --page raw \
    --metrics "$metrics" --log-file "$root/ncu/flashgs_allviews_r1.csv" \
    /data/peiminnan/3dgs-qfig-r2-20260830/venv/gsplat/bin/python \
    "$adapters/flashgs_probe.py" --source "$source" --model "$model" \
    --iteration 30000 --width 800 --height 446 --views 0 1 2 3 --warmup 5 --repeats 1 \
    --output "$root/results/flashgs_ncu_allviews_r1"
) >"$root/logs/flashgs_ncu_allviews_r1.log" 2>&1 &
p5=$!

wait "$p1"; r1=$?
wait "$p2"; r2=$?
wait "$p3"; r3=$?
wait "$p4"; r4=$?
wait "$p5"; r5=$?
printf 'graphdeco=%s gsplat=%s stopthepop=%s speedy=%s flashgs=%s\n' "$r1" "$r2" "$r3" "$r4" "$r5"
test "$r1" -eq 0 -a "$r2" -eq 0 -a "$r3" -eq 0 -a "$r4" -eq 0 -a "$r5" -eq 0
