#!/usr/bin/env bash
set -euo pipefail

experiment_root=/data/peiminnan/3dgs-runtime-profile-r1
runner=${experiment_root}/scripts/run_tile_distribution_124.sh
matrix=${experiment_root}/config/tile_distribution_matrix.csv
manifest=${experiment_root}/results/tile_distribution/matrix_status.csv

mkdir -p "${manifest%/*}"
printf 'run_id,status,start_utc,end_utc\n' > "${manifest}"

tail -n +2 "${matrix}" | while IFS=, read -r run_id scene iteration width height tile; do
  start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  status=ok
  "${runner}" "${run_id}" "${scene}" "${iteration}" "${width}" "${height}" "${tile}" || status=failed
  end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf '%s,%s,%s,%s\n' "${run_id}" "${status}" "${start_utc}" "${end_utc}" >> "${manifest}"
  if [[ "${status}" != ok ]]; then
    exit 1
  fi
done

