#!/usr/bin/env bash
set -euo pipefail

root=/data/peiminnan/3dgs-runtime-profile-r1
validated=/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805
matrix=${root}/config/localgs_pair_matrix.csv
manifest=${root}/results/localgs_pair_counts/matrix_status.csv
mkdir -p "${manifest%/*}"
printf 'run_id,status,start_utc,end_utc\n' > "${manifest}"

tail -n +2 "${matrix}" | while IFS=, read -r order variant scene width height build_name source_name; do
  [[ -z "${order}" ]] && continue
  run_id=$(printf 'localgs_pair_%02d_%s_%s' "${order}" "${variant}" "${scene}")
  out_dir=${root}/results/localgs_pair_counts/${run_id}
  if [[ -e "${out_dir}" ]]; then
    echo "Refusing to overwrite existing output: ${out_dir}" >&2
    exit 2
  fi
  start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  status=ok
  CUDA_VISIBLE_DEVICES=0 \
  CUDA_HOME=/data/peiminnan/cuda-11.8 \
  PATH=/data/peiminnan/anaconda3/envs/gaussian_splatting/bin:/data/peiminnan/cuda-11.8/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  LD_LIBRARY_PATH=/data/peiminnan/cuda-11.8/lib64 \
  PYTHONPATH=${root}/env/${build_name} \
  PYTHONDONTWRITEBYTECODE=1 \
  /data/peiminnan/anaconda3/envs/gaussian_splatting/bin/python \
    "${root}/scripts/collect_localgs_pair_counts.py" \
    --run-id "${run_id}" \
    --base-runner "${validated}/workspace/profile_runner.py" \
    --code-root /data/peiminnan/3DGS-Arch/Hardaware/Simulator \
    --data-root /data/peiminnan/3DGS-Arch/data \
    --model-root /data/peiminnan/3DGS-Arch/model \
    --build-lib "${root}/env/${build_name}" \
    --source-root "${root}/src/${source_name}/submodules/diff-gaussian-rasterization" \
    --source-commit cc141d1ab32c3aafe436b0ae312a4819d0e3601b \
    --variant "${variant}" \
    --scene "${scene}" \
    --iteration 30000 \
    --width "${width}" \
    --height "${height}" \
    --start-view 0 \
    --views 16 \
    --out-dir "${out_dir}" || status=failed
  end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf '%s,%s,%s,%s\n' "${run_id}" "${status}" "${start_utc}" "${end_utc}" >> "${manifest}"
  if [[ "${status}" != ok ]]; then
    exit 1
  fi
  find "${out_dir}" -type f ! -name SHA256SUMS -print0 \
    | sort -z | xargs -0 sha256sum > "${out_dir}/SHA256SUMS"
done

