#!/usr/bin/env bash
set -euo pipefail

run_root=/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805
matrix=${run_root}/workspace/RUN_MATRIX.csv
runner=${run_root}/workspace/run_profile_config.sh

finish() {
  local rc=$?
  printf '%s\n' "${rc}" > "${run_root}/manifest/matrix_exit_code"
}
trap finish EXIT

tail -n +2 "${matrix}" | while IFS=, read -r run_id group scene iteration width height tile start_view views warmup repeats; do
  echo "MATRIX_START run_id=${run_id} group=${group}"
  "${runner}" \
    "${run_id}" "${scene}" "${iteration}" "${width}" "${height}" \
    "${tile}" "${start_view}" "${views}" "${warmup}" "${repeats}"
  echo "MATRIX_DONE run_id=${run_id}"
done
