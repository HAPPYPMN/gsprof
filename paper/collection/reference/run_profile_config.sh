#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 10 ]]; then
  echo "usage: $0 RUN_ID SCENE ITER WIDTH HEIGHT TILE START_VIEW VIEWS WARMUP REPEATS" >&2
  exit 2
fi

run_id=$1
scene=$2
iteration=$3
width=$4
height=$5
tile=$6
start_view=$7
views=$8
warmup=$9
repeats=${10}

run_root=/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805
out_dir=${run_root}/profiles/${run_id}
runner=${run_root}/workspace/profile_runner.py
python_bin=/data/peiminnan/anaconda3/envs/3dgs_arch/bin/python
cuda_home=/data/peiminnan/cuda-11.8
source_root=${run_root}/workspace/instrumented_tile${tile}
build_lib=${run_root}/workspace/build_tile${tile}/lib

if [[ -e "${out_dir}" ]]; then
  echo "Refusing to overwrite existing output: ${out_dir}" >&2
  exit 2
fi
if [[ ! -f "${build_lib}/diff_gaussian_rasterization/_C.cpython-310-x86_64-linux-gnu.so" ]]; then
  echo "Missing tile-${tile} extension under ${build_lib}" >&2
  exit 3
fi
if [[ ! -x "${cuda_home}/bin/nvcc" ]]; then
  echo "Missing CUDA compiler: ${cuda_home}/bin/nvcc" >&2
  exit 3
fi
mkdir -p "${out_dir}"

finish() {
  local rc=$?
  printf '%s\n' "${rc}" > "${out_dir}/exit_code"
}
trap finish EXIT

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=${cuda_home}
export PATH=${CUDA_HOME}/bin:${PATH}
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export PYTHONPATH=${build_lib}
export PYTHONDONTWRITEBYTECODE=1

nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu,temperature.gpu \
  --format=csv,noheader -i 0 > "${out_dir}/gpu_before.csv"

"${python_bin}" "${runner}" \
  --run-id "${run_id}" \
  --code-root /data/peiminnan/3DGS-Arch/Hardaware/Simulator \
  --source-root "${source_root}" \
  --data-root /data/peiminnan/3DGS-Arch/data \
  --model-root /data/peiminnan/3DGS-Arch/model \
  --build-lib "${build_lib}" \
  --ssim-source /data/peiminnan/gaussian-splatting/utils/loss_utils.py \
  --scene "${scene}" \
  --iteration "${iteration}" \
  --width "${width}" \
  --height "${height}" \
  --tile-size "${tile}" \
  --start-view "${start_view}" \
  --views "${views}" \
  --warmup "${warmup}" \
  --repeats "${repeats}" \
  --save-images 2 \
  --out-dir "${out_dir}" \
  2>&1 | tee "${out_dir}/runner.log"

nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu,temperature.gpu \
  --format=csv,noheader -i 0 > "${out_dir}/gpu_after.csv"

find "${out_dir}" -type f ! -name exit_code ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > "${out_dir}/SHA256SUMS"
