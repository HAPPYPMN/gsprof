#!/usr/bin/env bash
set -euo pipefail

run_root=/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805
out_dir=${run_root}/validated/truck_30k_800x446_tile16_e0_final
runner=${run_root}/workspace/e0_runner.py
python_bin=/data/peiminnan/anaconda3/envs/3dgs_arch/bin/python
build_lib=${run_root}/workspace/build_tile16/lib

if [[ -e "${out_dir}" ]]; then
  echo "Refusing to overwrite existing output: ${out_dir}" >&2
  exit 2
fi
mkdir -p "${out_dir}" "${run_root}/validated"

finish() {
  local rc=$?
  printf '%s\n' "${rc}" > "${out_dir}/exit_code"
}
trap finish EXIT

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=${build_lib}
export PYTHONDONTWRITEBYTECODE=1

"${python_bin}" "${runner}" \
  --code-root /data/peiminnan/3DGS-Arch/Hardaware/Simulator \
  --data-root /data/peiminnan/3DGS-Arch/data \
  --model-root /data/peiminnan/3DGS-Arch/model \
  --build-lib "${build_lib}" \
  --ssim-source /data/peiminnan/gaussian-splatting/utils/loss_utils.py \
  --scene truck \
  --iteration 30000 \
  --width 800 \
  --height 446 \
  --tile-size 16 \
  --start-view 0 \
  --views 2 \
  --warmup 5 \
  --repeats 30 \
  --out-dir "${out_dir}" \
  2>&1 | tee "${out_dir}/runner.log"

find "${out_dir}" -type f ! -name exit_code -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > "${run_root}/manifest/e0_output.sha256"
