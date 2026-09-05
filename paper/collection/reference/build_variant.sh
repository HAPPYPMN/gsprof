#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(8|32)$ ]]; then
  echo "usage: $0 8|32" >&2
  exit 2
fi

tile=$1
run_root=/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805
source_root=${run_root}/workspace/instrumented_tile${tile}
build_root=${run_root}/workspace/build_tile${tile}
python_bin=/data/peiminnan/anaconda3/envs/3dgs_arch/bin/python

mkdir -p "${build_root}/temp" "${build_root}/lib" "${run_root}/manifest"
cd "${source_root}"

export CUDA_HOME=/data/peiminnan/cuda-11.8
export PATH=/data/peiminnan/cuda-11.8/bin:/data/peiminnan/anaconda3/envs/3dgs_arch/bin:/usr/bin:/bin
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
export PYTHONDONTWRITEBYTECODE=1

"${python_bin}" setup.py build_ext \
  --build-temp "${build_root}/temp" \
  --build-lib "${build_root}/lib" \
  2>&1 | tee "${run_root}/manifest/build_tile${tile}.log"

"${python_bin}" setup.py build_py \
  --build-lib "${build_root}/lib" \
  >> "${run_root}/manifest/build_tile${tile}.log" 2>&1

find "${build_root}/lib" -type f -name '*.so' -print -exec sha256sum {} \; \
  | tee "${run_root}/manifest/build_tile${tile}.sha256"
