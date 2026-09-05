#!/usr/bin/env bash
set -euo pipefail

root=/data/peiminnan/3dgs-runtime-profile-r1
matrix=${root}/config/localgs_forward_matrix.csv
runner=${root}/scripts/run_localgs_forward_124.sh
manifest=${root}/results/localgs_forward/matrix_status.csv

mkdir -p "${manifest%/*}"
printf 'run_id,status,start_utc,end_utc\n' > "${manifest}"

tail -n +2 "${matrix}" | while IFS=, read -r order variant bracket scene width height build_name source_name; do
  [[ -z "${order}" ]] && continue
  run_id=$(printf 'localgs_%02d_%s_%s_%s' "${order}" "${variant}" "${bracket}" "${scene}")
  start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  status=ok
  "${runner}" "${order}" "${variant}" "${bracket}" "${scene}" "${width}" "${height}" "${build_name}" "${source_name}" || status=failed
  end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf '%s,%s,%s,%s\n' "${run_id}" "${status}" "${start_utc}" "${end_utc}" >> "${manifest}"
  if [[ "${status}" != ok ]]; then
    exit 1
  fi
done
