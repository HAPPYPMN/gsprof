#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 8 ]]; then
  echo "usage: $0 ORDER VARIANT BRACKET SCENE WIDTH HEIGHT BUILD_NAME SOURCE_NAME" >&2
  exit 2
fi

order=$1
variant=$2
bracket=$3
scene=$4
width=$5
height=$6
build_name=$7
source_name=$8

root=/data/peiminnan/3dgs-runtime-profile-r1
validated=/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805
run_id=$(printf 'localgs_%02d_%s_%s_%s' "${order}" "${variant}" "${bracket}" "${scene}")
out_dir=${root}/results/localgs_forward/${run_id}

if [[ -e "${out_dir}" ]]; then
  echo "Refusing to overwrite existing output: ${out_dir}" >&2
  exit 2
fi
mkdir -p "${out_dir%/*}"

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/data/peiminnan/cuda-11.8
export PATH=/data/peiminnan/anaconda3/envs/gaussian_splatting/bin:/data/peiminnan/cuda-11.8/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/data/peiminnan/cuda-11.8/lib64
export PYTHONPATH=${root}/env/${build_name}
export PYTHONDONTWRITEBYTECODE=1

/data/peiminnan/anaconda3/envs/gaussian_splatting/bin/python \
  "${root}/scripts/benchmark_localgs_forward.py" \
  --run-id "${run_id}" \
  --base-runner "${validated}/workspace/profile_runner.py" \
  --code-root /data/peiminnan/3DGS-Arch/Hardaware/Simulator \
  --data-root /data/peiminnan/3DGS-Arch/data \
  --model-root /data/peiminnan/3DGS-Arch/model \
  --build-lib "${root}/env/${build_name}" \
  --source-root "${root}/src/${source_name}/submodules/diff-gaussian-rasterization" \
  --source-commit cc141d1ab32c3aafe436b0ae312a4819d0e3601b \
  --variant "${variant}" \
  --bracket "${bracket}" \
  --scene "${scene}" \
  --iteration 30000 \
  --width "${width}" \
  --height "${height}" \
  --start-view 0 \
  --views 16 \
  --warmup 5 \
  --repeats 30 \
  --save-raw-views 2 \
  --ssim-source /data/peiminnan/gaussian-splatting/utils/loss_utils.py \
  --out-dir "${out_dir}" \
  2>&1 | tee "${out_dir}.log"

find "${out_dir}" -type f ! -name SHA256SUMS -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > "${out_dir}/SHA256SUMS"

