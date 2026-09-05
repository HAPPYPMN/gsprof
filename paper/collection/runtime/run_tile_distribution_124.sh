#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo "usage: $0 RUN_ID SCENE ITER WIDTH HEIGHT TILE" >&2
  exit 2
fi

run_id=$1
scene=$2
iteration=$3
width=$4
height=$5
tile=$6

experiment_root=/data/peiminnan/3dgs-runtime-profile-r1
validated_root=/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805
out_dir=${experiment_root}/results/tile_distribution/${run_id}
runner=${experiment_root}/scripts/collect_tile_distribution.py
python_bin=/data/peiminnan/anaconda3/envs/3dgs_arch/bin/python
cuda_home=/data/peiminnan/cuda-11.8
source_root=${validated_root}/workspace/instrumented_tile${tile}
build_lib=${validated_root}/workspace/build_tile${tile}/lib

if [[ -e "${out_dir}" ]]; then
  echo "Refusing to overwrite existing output: ${out_dir}" >&2
  exit 2
fi
mkdir -p "${out_dir%/*}"

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=${cuda_home}
export PATH=${CUDA_HOME}/bin:${PATH}
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
export PYTHONPATH=${build_lib}
export PYTHONDONTWRITEBYTECODE=1

"${python_bin}" "${runner}" \
  --run-id "${run_id}" \
  --base-runner "${validated_root}/workspace/profile_runner.py" \
  --code-root /data/peiminnan/3DGS-Arch/Hardaware/Simulator \
  --source-root "${source_root}" \
  --data-root /data/peiminnan/3DGS-Arch/data \
  --model-root /data/peiminnan/3DGS-Arch/model \
  --build-lib "${build_lib}" \
  --scene "${scene}" \
  --iteration "${iteration}" \
  --width "${width}" \
  --height "${height}" \
  --tile-size "${tile}" \
  --start-view 0 \
  --views 16 \
  --out-dir "${out_dir}" \
  2>&1 | tee "${out_dir}.log"

find "${out_dir}" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > "${out_dir}/SHA256SUMS"

