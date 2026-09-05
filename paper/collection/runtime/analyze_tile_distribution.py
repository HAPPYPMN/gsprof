#!/usr/bin/env python3
"""Validate R1 raw outputs and join them to the matched E0 timing corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


COUNT_COLUMNS = ("n_pair", "n_candidate", "n_eval", "n_blend")
TIMING_COLUMNS = (
    "pair_pipeline_ms_median",
    "raster_ms_median",
    "e2e_gpu_ms_median",
)
SKEW_COLUMNS = (
    "cv",
    "p95_over_mean",
    "p99_over_mean",
    "max_over_mean",
    "gini",
    "top1pct_work_share",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-root", type=Path, required=True)
    parser.add_argument("--historical-view-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(actual, expected, rtol=1.0e-12, atol=1.0e-12):
        raise AssertionError(f"{label}: {actual} != {expected}")


def historical_run_id(scene: str, tile: int) -> str:
    prefix = "base" if tile == 16 else "tile"
    return f"{prefix}_{scene}_30k_800_t{tile}"


def verify_run(run_dir: Path) -> pd.DataFrame:
    table = pd.read_csv(run_dir / "tile_distribution.csv")
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    raw_manifest = json.loads(
        (run_dir / "raw_manifest.json").read_text(encoding="utf-8")
    )

    if len(table) != 32:
        raise AssertionError(f"{run_dir.name}: expected 32 scope rows, got {len(table)}")
    if len(raw_manifest) != 16:
        raise AssertionError(
            f"{run_dir.name}: expected 16 raw arrays, got {len(raw_manifest)}"
        )
    if sorted(table["task_scope"].unique()) != ["all_tiles", "nonempty_tiles"]:
        raise AssertionError(f"{run_dir.name}: unexpected task scopes")
    if not (table["output_max_abs_diff"] == 0.0).all():
        raise AssertionError(f"{run_dir.name}: count render changed image output")
    if not table["radii_equal"].all():
        raise AssertionError(f"{run_dir.name}: count render changed radii")
    if metadata["selected_test_indices"] != list(range(16)):
        raise AssertionError(f"{run_dir.name}: unexpected view selection")

    manifest_by_view = {int(row["view_id"]): row for row in raw_manifest}
    for view_id, scope_rows in table.groupby("view_id"):
        record = manifest_by_view[int(view_id)]
        raw_path = run_dir / record["file"]
        if sha256_file(raw_path) != record["sha256"]:
            raise AssertionError(f"{run_dir.name} view {view_id}: raw hash mismatch")
        with np.load(raw_path) as raw:
            values = raw["tile_list_length"].astype(np.float64)
        all_row = scope_rows.loc[scope_rows["task_scope"] == "all_tiles"].iloc[0]
        nonempty_row = scope_rows.loc[
            scope_rows["task_scope"] == "nonempty_tiles"
        ].iloc[0]
        if int(values.sum()) != int(all_row["n_pair"]):
            raise AssertionError(f"{run_dir.name} view {view_id}: N_pair mismatch")
        if int(values.size) != int(all_row["task_count"]):
            raise AssertionError(f"{run_dir.name} view {view_id}: tile count mismatch")
        if int((values > 0).sum()) != int(nonempty_row["task_count"]):
            raise AssertionError(f"{run_dir.name} view {view_id}: nonempty mismatch")
        assert_close(float(values.mean()), float(all_row["mean"]), "raw mean")
        assert_close(float(np.quantile(values, 0.99)), float(all_row["p99"]), "raw p99")
        if int(values.max()) != int(all_row["max"]):
            raise AssertionError(f"{run_dir.name} view {view_id}: maximum mismatch")
    return table


def aggregate_long(joined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tile, group in joined.groupby("tile_x"):
        for metric in [
            *(f"{name}_ratio_to_t16" for name in (*COUNT_COLUMNS, *TIMING_COLUMNS)),
            *SKEW_COLUMNS,
        ]:
            values = group[metric].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "tile": int(tile),
                    "metric": metric,
                    "n_views": int(values.size),
                    "median": float(np.median(values)),
                    "q25": float(np.quantile(values, 0.25)),
                    "q75": float(np.quantile(values, 0.75)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted(path for path in args.new_root.iterdir() if path.is_dir())
    if len(run_dirs) != 12:
        raise AssertionError(f"Expected 12 formal runs, found {len(run_dirs)}")
    new_table = pd.concat([verify_run(path) for path in run_dirs], ignore_index=True)
    new_all = new_table.loc[new_table["task_scope"] == "all_tiles"].copy()
    if len(new_all) != 192:
        raise AssertionError(f"Expected 192 view rows, got {len(new_all)}")

    historical = pd.read_csv(args.historical_view_csv)
    historical = historical.loc[
        historical.apply(
            lambda row: row["run_id"]
            == historical_run_id(str(row["scene"]), int(row["tile_x"])),
            axis=1,
        )
    ].copy()
    historical = historical.loc[
        (historical["iteration"] == 30000)
        & (historical["width"] == 800)
        & (historical["scene"].isin(new_all["scene"].unique()))
        & (historical["tile_x"].isin([8, 16, 32]))
    ]
    if len(historical) != 192:
        raise AssertionError(f"Expected 192 historical rows, got {len(historical)}")

    join_keys = ["scene", "view_id", "iteration", "width", "height", "tile_x"]
    historical_columns = [*join_keys, *COUNT_COLUMNS, *TIMING_COLUMNS]
    joined = new_all.merge(
        historical[historical_columns],
        on=join_keys,
        how="inner",
        suffixes=("_new", "_historical"),
        validate="one_to_one",
    )
    if len(joined) != 192:
        raise AssertionError(f"Matched only {len(joined)} of 192 view rows")
    for column in COUNT_COLUMNS:
        left = joined[f"{column}_new"].astype(np.int64)
        right = joined[f"{column}_historical"].astype(np.int64)
        if not left.equals(right):
            raise AssertionError(f"Historical mismatch in {column}")
        joined[column] = left
    for column in TIMING_COLUMNS:
        historical_name = f"{column}_historical"
        if historical_name in joined.columns:
            joined[column] = joined[historical_name]
    joined["p99_over_mean"] = joined["p99"] / joined["mean"]

    baseline = joined.loc[joined["tile_x"] == 16, ["scene", "view_id", *COUNT_COLUMNS, *TIMING_COLUMNS]].copy()
    baseline = baseline.rename(
        columns={name: f"{name}_t16" for name in (*COUNT_COLUMNS, *TIMING_COLUMNS)}
    )
    joined = joined.merge(baseline, on=["scene", "view_id"], validate="many_to_one")
    for column in (*COUNT_COLUMNS, *TIMING_COLUMNS):
        joined[f"{column}_ratio_to_t16"] = joined[column] / joined[f"{column}_t16"]

    retained = [
        "run_id",
        "scene",
        "view_id",
        "camera_uid",
        "iteration",
        "width",
        "height",
        "tile_x",
        "task_count",
        "mean",
        *SKEW_COLUMNS,
        *COUNT_COLUMNS,
        *TIMING_COLUMNS,
        *(f"{name}_ratio_to_t16" for name in (*COUNT_COLUMNS, *TIMING_COLUMNS)),
    ]
    joined[retained].sort_values(["scene", "view_id", "tile_x"]).to_csv(
        args.out_dir / "paired_view_metrics.csv", index=False
    )
    aggregate = aggregate_long(joined)
    aggregate.to_csv(args.out_dir / "aggregate_metrics.csv", index=False)

    key_metrics = aggregate.loc[
        aggregate["metric"].isin(
            [
                "n_pair_ratio_to_t16",
                "n_candidate_ratio_to_t16",
                "pair_pipeline_ms_median_ratio_to_t16",
                "raster_ms_median_ratio_to_t16",
                "e2e_gpu_ms_median_ratio_to_t16",
                "cv",
                "p99_over_mean",
                "max_over_mean",
                "top1pct_work_share",
            ]
        )
    ]
    report_lines = [
        "# Runtime tile-distribution R1 validation",
        "",
        "- Formal runs: 12/12.",
        "- Fixed test views: 192 (4 scenes x 16 views x 3 tile sizes).",
        "- Scope rows: 384 (all tiles and non-empty tiles).",
        "- Exact raw arrays: 192 compressed NPZ files; every SHA-256 matched its manifest.",
        "- Count-render agreement: max absolute image difference 0 and identical radii for all 192 views.",
        "- Historical join: all 192 rows matched the validated E0 corpus; N_pair, N_candidate, N_eval, and N_blend were bit-exact.",
        "",
        "## Aggregate statistics",
        "",
        "Values are medians over 64 paired views per tile size; ratios use the same scene/view at tile 16 as denominator.",
        "",
        "```csv",
        key_metrics.to_csv(index=False).strip(),
        "```",
        "",
    ]
    (args.out_dir / "VALIDATION_REPORT.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
