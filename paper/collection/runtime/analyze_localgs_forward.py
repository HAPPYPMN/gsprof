#!/usr/bin/env python3
"""Validate and analyze the Local-GS pre/optimized/post bracket."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def geometric_mean_pair(left: pd.Series, right: pd.Series) -> pd.Series:
    return np.sqrt(left.astype(np.float64) * right.astype(np.float64))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = sorted(path for path in args.result_root.iterdir() if path.is_dir())
    if len(run_dirs) != 12:
        raise AssertionError(f"Expected 12 runs, found {len(run_dirs)}")

    summaries = []
    raw_timings = []
    metadata = []
    for run_dir in run_dirs:
        summary = pd.read_csv(run_dir / "view_summary.csv")
        timing = pd.read_csv(run_dir / "timing_raw.csv")
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        if len(summary) != 16 or len(timing) != 480:
            raise AssertionError(
                f"{run_dir.name}: expected 16 summary and 480 timing rows, got {len(summary)} and {len(timing)}"
            )
        if meta["selected_test_indices"] != list(range(16)):
            raise AssertionError(f"{run_dir.name}: unexpected view selection")
        if not summary["n_active"].isna().all():
            raise AssertionError(f"{run_dir.name}: n_active should be unavailable")
        summaries.append(summary)
        raw_timings.append(timing)
        metadata.append(meta)

    summary = pd.concat(summaries, ignore_index=True)
    timing = pd.concat(raw_timings, ignore_index=True)
    if len(summary) != 192 or len(timing) != 5760:
        raise AssertionError("Unexpected combined row count")
    if set(meta["source_commit"] for meta in metadata) != {
        "cc141d1ab32c3aafe436b0ae312a4819d0e3601b"
    }:
        raise AssertionError("Source commit mismatch")
    if len(set(meta["gpu"] for meta in metadata)) != 1:
        raise AssertionError("GPU mismatch")
    if len(set(meta["torch"] for meta in metadata)) != 1:
        raise AssertionError("PyTorch mismatch")
    if len(set(meta["torch_cuda"] for meta in metadata)) != 1:
        raise AssertionError("CUDA runtime mismatch")

    keys = ["scene", "view_id", "camera_uid", "width", "height"]
    pre = summary.loc[summary["bracket"] == "pre"].copy()
    opt = summary.loc[summary["bracket"] == "optimized"].copy()
    post = summary.loc[summary["bracket"] == "post"].copy()
    if not (len(pre) == len(opt) == len(post) == 64):
        raise AssertionError("Expected 64 views in each bracket")
    merged = pre.merge(opt, on=keys, suffixes=("_pre", "_opt"), validate="one_to_one")
    merged = merged.merge(post, on=keys, validate="one_to_one")
    merged = merged.rename(
        columns={
            name: f"{name}_post"
            for name in summary.columns
            if name not in keys and name in merged.columns
        }
    )

    measures = ("kernel_ms_median", "external_gpu_ms_median", "wall_ms_median")
    for measure in measures:
        pre_name = f"{measure}_pre"
        opt_name = f"{measure}_opt"
        post_name = f"{measure}_post"
        merged[f"{measure}_baseline_bracket"] = geometric_mean_pair(
            merged[pre_name], merged[post_name]
        )
        merged[f"{measure}_speedup"] = (
            merged[f"{measure}_baseline_bracket"] / merged[opt_name]
        )
        merged[f"{measure}_drift_post_over_pre"] = merged[post_name] / merged[pre_name]

    merged["delta_psnr_db"] = merged["psnr_opt"] - merged["psnr_pre"]
    merged["delta_ssim"] = merged["ssim_opt"] - merged["ssim_pre"]
    merged["allocated_vram_ratio"] = (
        merged["peak_vram_allocated_bytes_opt"]
        / merged["peak_vram_allocated_bytes_pre"]
    )

    pair_dirs = sorted(path for path in args.pair_root.iterdir() if path.is_dir())
    if len(pair_dirs) != 8:
        raise AssertionError(f"Expected 8 pair-count runs, found {len(pair_dirs)}")
    pair_counts = pd.concat(
        [pd.read_csv(path / "pair_counts.csv") for path in pair_dirs],
        ignore_index=True,
    )
    if len(pair_counts) != 128:
        raise AssertionError(f"Expected 128 pair-count rows, found {len(pair_counts)}")
    pair_base = pair_counts.loc[pair_counts["variant"] == "baseline"].copy()
    pair_opt = pair_counts.loc[pair_counts["variant"] == "localgs"].copy()
    pair_join = pair_base.merge(
        pair_opt,
        on=["scene", "view_id", "camera_uid", "width", "height"],
        suffixes=("_base", "_opt"),
        validate="one_to_one",
    )
    if len(pair_join) != 64:
        raise AssertionError("Expected 64 paired pair-count rows")
    formal_hash = merged[
        ["scene", "view_id", "image_sha256_pre", "image_sha256_opt"]
    ]
    pair_hash = pair_join.merge(
        formal_hash, on=["scene", "view_id"], validate="one_to_one"
    )
    if not (
        pair_hash["image_sha256_base"] == pair_hash["image_sha256_pre"]
    ).all():
        raise AssertionError("Baseline count-pass images do not match timed images")
    if not (
        pair_hash["image_sha256_opt_x"] == pair_hash["image_sha256_opt_y"]
    ).all():
        raise AssertionError("Local-GS count-pass images do not match timed images")
    pair_join = pair_join.rename(
        columns={
            "n_pair_base": "n_pair_baseline",
            "n_pair_opt": "n_pair_localgs",
        }
    )
    pair_join["n_pair_ratio"] = (
        pair_join["n_pair_localgs"] / pair_join["n_pair_baseline"]
    )
    merged = merged.merge(
        pair_join[
            ["scene", "view_id", "n_pair_baseline", "n_pair_localgs", "n_pair_ratio"]
        ],
        on=["scene", "view_id"],
        validate="one_to_one",
    )

    output_rows = []
    for scene in sorted(merged["scene"].unique()):
        pre_dir = next(
            path for path in run_dirs if f"baseline_pre_{scene}" in path.name
        )
        opt_dir = next(
            path for path in run_dirs if f"localgs_optimized_{scene}" in path.name
        )
        for view_id in (0, 1):
            pre_path = pre_dir / "raw_outputs" / f"view_{view_id:03d}.npz"
            opt_path = opt_dir / "raw_outputs" / f"view_{view_id:03d}.npz"
            with np.load(pre_path) as left, np.load(opt_path) as right:
                delta = np.abs(
                    left["image"].astype(np.float64)
                    - right["image"].astype(np.float64)
                )
                output_rows.append(
                    {
                        "scene": scene,
                        "view_id": view_id,
                        "baseline_file_sha256": sha256_file(pre_path),
                        "optimized_file_sha256": sha256_file(opt_path),
                        "image_max_abs_diff": float(delta.max()),
                        "image_mean_abs_diff": float(delta.mean()),
                        "image_rmse": float(np.sqrt(np.mean(delta**2))),
                        "radii_equal": bool(
                            np.array_equal(left["radii"], right["radii"])
                        ),
                    }
                )
    output_comparison = pd.DataFrame(output_rows)
    output_comparison.to_csv(args.out_dir / "raw_output_comparison.csv", index=False)

    retained = [
        *keys,
        *(f"{measure}_pre" for measure in measures),
        *(f"{measure}_opt" for measure in measures),
        *(f"{measure}_post" for measure in measures),
        *(f"{measure}_baseline_bracket" for measure in measures),
        *(f"{measure}_speedup" for measure in measures),
        *(f"{measure}_drift_post_over_pre" for measure in measures),
        "delta_psnr_db",
        "delta_ssim",
        "allocated_vram_ratio",
        "n_pair_baseline",
        "n_pair_localgs",
        "n_pair_ratio",
    ]
    paired = merged[retained].sort_values(["scene", "view_id"])
    paired.to_csv(args.out_dir / "localgs_paired_view_metrics.csv", index=False)
    timing.to_csv(args.out_dir / "localgs_timing_raw_combined.csv", index=False)

    aggregate_rows = []
    for scene, group in list(paired.groupby("scene")) + [("all", paired)]:
        row = {"scene": scene, "n_views": len(group)}
        for column in [
            *(f"{measure}_speedup" for measure in measures),
            *(f"{measure}_drift_post_over_pre" for measure in measures),
            "delta_psnr_db",
            "delta_ssim",
            "allocated_vram_ratio",
            "n_pair_ratio",
        ]:
            values = group[column].to_numpy(dtype=np.float64)
            row[f"{column}_median"] = float(np.median(values))
            row[f"{column}_q25"] = float(np.quantile(values, 0.25))
            row[f"{column}_q75"] = float(np.quantile(values, 0.75))
            row[f"{column}_min"] = float(values.min())
            row[f"{column}_max"] = float(values.max())
        aggregate_rows.append(row)
    aggregate = pd.DataFrame(aggregate_rows)
    aggregate.to_csv(args.out_dir / "localgs_aggregate_metrics.csv", index=False)

    overall = aggregate.loc[aggregate["scene"] == "all"].iloc[0]
    report = [
        "# Local-GS matched-forward R1 validation",
        "",
        "- Planned runs: 12/12 completed (baseline pre, Local-GS optimized, baseline post; four scenes each).",
        "- Fixed test views: 64 per bracket; 192 summary rows and 5,760 raw timing rows.",
        "- Environment: one RTX 3090, Python 3.10, PyTorch 2.1.1+cu118, CUDA 11.8.",
        "- Source: official Local-GS commit `cc141d1ab32c3aafe436b0ae312a4819d0e3601b`.",
        "- Baseline construction: same source tree with exactly two call sites switched to the retained original `preprocessCUDA` and `renderCUDA` kernels.",
        "- Repository caveat: both paths leave the radii write disabled, so `n_active` is intentionally unavailable.",
        "",
        "## Overall paired results",
        "",
        f"- Complete-forward internal-event speedup: median {overall['kernel_ms_median_speedup_median']:.3f}x (IQR {overall['kernel_ms_median_speedup_q25']:.3f}-{overall['kernel_ms_median_speedup_q75']:.3f}x).",
        f"- Gaussian--tile association ratio (Local-GS/baseline): median {overall['n_pair_ratio_median']:.6f} (range {overall['n_pair_ratio_min']:.6f}-{overall['n_pair_ratio_max']:.6f}).",
        f"- External CUDA-event speedup: median {overall['external_gpu_ms_median_speedup_median']:.3f}x.",
        f"- Baseline post/pre drift: median {overall['kernel_ms_median_drift_post_over_pre_median']:.3f}x.",
        f"- Quality delta (optimized minus baseline): median {overall['delta_psnr_db_median']:.5f} dB PSNR and {overall['delta_ssim_median']:.6f} SSIM.",
        f"- Saved-output checks (8 scene/view pairs): max absolute difference <= {output_comparison['image_max_abs_diff'].max():.6f}, median mean absolute difference {output_comparison['image_mean_abs_diff'].median():.8f}.",
        "",
        "Scene-level and per-view values are preserved in the CSV files beside this report.",
    ]
    (args.out_dir / "LOCALGS_VALIDATION_REPORT.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
