#!/usr/bin/env bash
set -euo pipefail

run_root=/data/peiminnan/3dgs-survey-validation/pilot_e0_20260805
matrix=${run_root}/workspace/RUN_MATRIX.csv
audit=${run_root}/manifest/REMOTE_AUDIT.txt

exec > >(tee "${audit}") 2>&1

echo "REMOTE_AUDIT_START $(date -Is)"
test "$(cat "${run_root}/manifest/matrix_exit_code")" = "0"
test "$(grep -c MATRIX_DONE "${run_root}/manifest/matrix.log")" = "20"

run_count=0
tail -n +2 "${matrix}" | while IFS=, read -r run_id group scene iteration width height tile start_view views warmup repeats; do
  run_dir=${run_root}/profiles/${run_id}
  echo "AUDIT_RUN ${run_id}"
  test -d "${run_dir}"
  test "$(cat "${run_dir}/exit_code")" = "0"
  test "$(wc -l < "${run_dir}/profile_summary.csv")" = "$((views + 1))"
  test "$(wc -l < "${run_dir}/timing_raw.csv")" = "$((views * repeats + 1))"
  (cd "${run_dir}" && sha256sum -c SHA256SUMS)
  run_count=$((run_count + 1))
done

/data/peiminnan/anaconda3/envs/3dgs_arch/bin/python - "${run_root}" <<'PY'
import csv
import json
import math
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
with (root / "workspace" / "RUN_MATRIX.csv").open(newline="", encoding="utf-8") as handle:
    matrix = list(csv.DictReader(handle))
assert len(matrix) == 20
assert len({row["run_id"] for row in matrix}) == 20

summaries = {}
manifests = {}
timing_columns = (
    "preprocess_ms", "pair_scan_ms", "pair_materialize_ms", "sort_ms",
    "range_ms", "raster_ms", "stage_sum_ms", "e2e_gpu_ms", "e2e_wall_ms",
)
summary_timing_columns = (
    "preprocess_ms_median", "pair_scan_ms_median", "pair_materialize_ms_median",
    "sort_ms_median", "range_ms_median", "raster_ms_median",
    "e2e_gpu_ms_median", "e2e_wall_ms_median",
)

for cfg in matrix:
    run_id = cfg["run_id"]
    run_dir = root / "profiles" / run_id
    with (run_dir / "profile_summary.csv").open(newline="", encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    with (run_dir / "timing_raw.csv").open(newline="", encoding="utf-8") as handle:
        timing = list(csv.DictReader(handle))
    with (run_dir / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    summaries[run_id] = summary
    manifests[run_id] = manifest

    views = int(cfg["views"])
    repeats = int(cfg["repeats"])
    assert len(summary) == views
    assert len(timing) == views * repeats
    assert {int(row["view_id"]) for row in summary} == set(
        range(int(cfg["start_view"]), int(cfg["start_view"]) + views)
    )

    assert manifest["run_id"] == run_id
    assert manifest["scene"] == cfg["scene"]
    assert manifest["iteration"] == int(cfg["iteration"])
    assert manifest["width"] == int(cfg["width"])
    assert manifest["height"] == int(cfg["height"])
    assert manifest["tile_size"] == int(cfg["tile"])
    assert manifest["warmup"] == int(cfg["warmup"])
    assert manifest["repeats"] == repeats
    assert manifest["torch_cuda"] == "11.8"
    assert manifest["gpu"] == "NVIDIA GeForce RTX 3090"

    for row in summary:
        resident = int(row["n_resident"])
        nearpass = int(row["n_nearpass"])
        active = int(row["n_active"])
        candidate = int(row["n_candidate"])
        evaluated = int(row["n_eval"])
        blended = int(row["n_blend"])
        assert resident >= nearpass >= active >= 0
        assert candidate >= evaluated >= blended >= 0
        assert float(row["output_max_abs_diff"]) == 0.0
        assert row["radii_equal"].lower() == "true"
        assert all(math.isfinite(float(row[column])) and float(row[column]) > 0 for column in summary_timing_columns)
        assert all(math.isfinite(float(row[column])) for column in ("psnr", "ssim", "lpips"))

    for row in timing:
        assert all(math.isfinite(float(row[column])) and float(row[column]) > 0 for column in timing_columns)

stable_fields = ("gpu", "driver", "torch", "torch_cuda", "code_commit")
for field in stable_fields:
    assert len({manifest[field] for manifest in manifests.values()}) == 1
for tile in (8, 16, 32):
    assert len({
        manifest["extension_sha256"]
        for manifest in manifests.values()
        if manifest["tile_size"] == tile
    }) == 1

baseline = {cfg["scene"]: summaries[cfg["run_id"]] for cfg in matrix if cfg["group"] == "baseline"}
for cfg in matrix:
    if cfg["group"] == "baseline":
        continue
    keys = lambda rows: [(row["view_id"], row["camera_uid"], row["image_name"]) for row in rows]
    assert keys(summaries[cfg["run_id"]]) == keys(baseline[cfg["scene"]])

print(f"PYTHON_AUDIT_PASS runs={len(matrix)} summary_rows={sum(len(v) for v in summaries.values())} timing_rows={sum(int(c['views']) * int(c['repeats']) for c in matrix)}")
PY

echo "REMOTE_AUDIT_PASS $(date -Is)"
