#!/usr/bin/env python3
"""Validate, aggregate, and plot the explanatory 3DGS paper matrix.

The script treats every configured view as a paired observation. It refuses to
produce paper figures when provenance, row-count, counter, timing, or pairing
checks fail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STAGES = [
    "preprocess_ms_median",
    "pair_scan_ms_median",
    "pair_materialize_ms_median",
    "sort_ms_median",
    "range_ms_median",
    "raster_ms_median",
]
STAGE_LABELS = ["Preprocess", "Scan", "Materialize", "Sort", "Range", "Raster"]
WORKLOAD_METRICS = [
    "n_resident",
    "n_nearpass",
    "n_active",
    "n_pair",
    "n_candidate",
    "n_eval",
    "n_blend",
    "n_pixel",
]
QUALITY_METRICS = ["psnr", "ssim", "lpips"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--profiles-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_transferred_checksums(run_dir: Path, errors: list[str]) -> int:
    checksum_file = run_dir / "SHA256SUMS"
    if not checksum_file.is_file():
        errors.append(f"{run_dir.name}: missing SHA256SUMS")
        return 0
    checked = 0
    marker = f"/{run_dir.name}/"
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, remote_path = line.split(maxsplit=1)
        remote_path = remote_path.lstrip("*")
        if marker not in remote_path:
            errors.append(f"{run_dir.name}: unrecognized checksum path {remote_path}")
            continue
        relative = remote_path.split(marker, 1)[1]
        local_path = run_dir / Path(*relative.split("/"))
        if not local_path.is_file():
            errors.append(f"{run_dir.name}: missing checksummed file {relative}")
            continue
        actual = sha256(local_path)
        if actual != expected:
            errors.append(f"{run_dir.name}: checksum mismatch {relative}")
            continue
        checked += 1
    return checked


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().map({"true": True, "false": False})


def finite_positive(frame: pd.DataFrame, columns: list[str]) -> bool:
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return bool(np.isfinite(values).all() and (values > 0).all())


def paired_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    keys = ["view_id", "camera_uid", "image_name"]
    lhs = left[keys].sort_values("view_id").reset_index(drop=True).astype(str)
    rhs = right[keys].sort_values("view_id").reset_index(drop=True).astype(str)
    return lhs.equals(rhs)


def load_and_validate(
    matrix: pd.DataFrame, profiles_root: Path
) -> tuple[pd.DataFrame, list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []
    frames: list[pd.DataFrame] = []
    manifests: dict[str, dict] = {}

    expected_ids = matrix["run_id"].tolist()
    if len(expected_ids) != len(set(expected_ids)):
        errors.append("RUN_MATRIX contains duplicate run_id values")

    for cfg in matrix.itertuples(index=False):
        run_dir = profiles_root / cfg.run_id
        if not run_dir.is_dir():
            errors.append(f"{cfg.run_id}: missing run directory")
            continue

        exit_file = run_dir / "exit_code"
        if not exit_file.is_file() or exit_file.read_text(encoding="utf-8").strip() != "0":
            errors.append(f"{cfg.run_id}: missing or nonzero exit_code")

        checked = verify_transferred_checksums(run_dir, errors)
        notes.append(f"{cfg.run_id}: verified {checked} transferred file hashes")

        summary_path = run_dir / "profile_summary.csv"
        timing_path = run_dir / "timing_raw.csv"
        manifest_path = run_dir / "manifest.json"
        if not summary_path.is_file() or not timing_path.is_file() or not manifest_path.is_file():
            errors.append(f"{cfg.run_id}: missing summary, timing, or manifest")
            continue

        summary = pd.read_csv(summary_path)
        timing = pd.read_csv(timing_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifests[cfg.run_id] = manifest

        if len(summary) != int(cfg.views):
            errors.append(f"{cfg.run_id}: {len(summary)} summary rows, expected {cfg.views}")
        expected_timing = int(cfg.views) * int(cfg.repeats)
        if len(timing) != expected_timing:
            errors.append(f"{cfg.run_id}: {len(timing)} timing rows, expected {expected_timing}")

        expected_view_ids = set(range(int(cfg.start_view), int(cfg.start_view) + int(cfg.views)))
        actual_view_ids = set(pd.to_numeric(summary["view_id"]).astype(int).tolist())
        if actual_view_ids != expected_view_ids:
            errors.append(f"{cfg.run_id}: unexpected or duplicate selected view IDs")
        repeat_counts = timing.groupby("view_id")["repeat"].nunique()
        if len(repeat_counts) != int(cfg.views) or not (repeat_counts == int(cfg.repeats)).all():
            errors.append(f"{cfg.run_id}: incomplete repeat coverage")

        expected_fields = {
            "run_id": cfg.run_id,
            "scene": cfg.scene,
            "iteration": int(cfg.iteration),
            "width": int(cfg.width),
            "height": int(cfg.height),
            "tile_size": int(cfg.tile),
            "warmup": int(cfg.warmup),
            "repeats": int(cfg.repeats),
        }
        for key, expected in expected_fields.items():
            if manifest.get(key) != expected:
                errors.append(
                    f"{cfg.run_id}: manifest {key}={manifest.get(key)!r}, expected {expected!r}"
                )
        if manifest.get("torch_cuda") != "11.8":
            errors.append(f"{cfg.run_id}: torch CUDA is not 11.8")
        if manifest.get("gpu") != "NVIDIA GeForce RTX 3090":
            errors.append(f"{cfg.run_id}: unexpected GPU {manifest.get('gpu')!r}")

        constant_checks = {
            "run_id": cfg.run_id,
            "scene": cfg.scene,
            "iteration": int(cfg.iteration),
            "width": int(cfg.width),
            "height": int(cfg.height),
            "tile_x": int(cfg.tile),
            "tile_y": int(cfg.tile),
            "warmup_count": int(cfg.warmup),
            "repeat_count": int(cfg.repeats),
        }
        for column, expected in constant_checks.items():
            if column not in summary.columns or not (summary[column] == expected).all():
                errors.append(f"{cfg.run_id}: summary column {column} does not match matrix")

        numeric_columns = WORKLOAD_METRICS + QUALITY_METRICS + STAGES + [
            "e2e_gpu_ms_median",
            "e2e_gpu_ms_p95",
            "e2e_wall_ms_median",
            "e2e_wall_ms_p95",
            "peak_vram_allocated_bytes",
            "peak_vram_reserved_bytes",
            "output_max_abs_diff",
            "tile_count",
            "nonempty_tile_count",
            "tile_list_p50",
            "tile_list_p95",
            "tile_list_max",
        ]
        missing_columns = [column for column in numeric_columns if column not in summary.columns]
        if missing_columns:
            errors.append(f"{cfg.run_id}: missing columns {missing_columns}")
            continue
        for column in numeric_columns:
            summary[column] = pd.to_numeric(summary[column], errors="coerce")

        if not np.isfinite(summary[numeric_columns].to_numpy(float)).all():
            errors.append(f"{cfg.run_id}: non-finite numeric result")
        if not (summary["output_max_abs_diff"] == 0).all():
            errors.append(f"{cfg.run_id}: count path changed rendered output")
        if not as_bool(summary["radii_equal"]).fillna(False).all():
            errors.append(f"{cfg.run_id}: count path changed radii")
        if not (
            (summary["n_resident"] >= summary["n_nearpass"])
            & (summary["n_nearpass"] >= summary["n_active"])
        ).all():
            errors.append(f"{cfg.run_id}: resident/near-pass/active hierarchy violated")
        if not (
            (summary["n_candidate"] >= summary["n_eval"])
            & (summary["n_eval"] >= summary["n_blend"])
        ).all():
            errors.append(f"{cfg.run_id}: candidate/evaluation/blend hierarchy violated")
        if not (
            (summary["nonempty_tile_count"] <= summary["tile_count"])
            & (summary["tile_list_max"] >= summary["tile_list_p95"])
            & (summary["tile_list_p95"] >= summary["tile_list_p50"])
        ).all():
            errors.append(f"{cfg.run_id}: tile-list summary hierarchy violated")
        if not finite_positive(summary, STAGES + ["e2e_gpu_ms_median", "e2e_wall_ms_median"]):
            errors.append(f"{cfg.run_id}: non-positive or non-finite summary timing")
        timing_columns = [
            "preprocess_ms",
            "pair_scan_ms",
            "pair_materialize_ms",
            "sort_ms",
            "range_ms",
            "raster_ms",
            "stage_sum_ms",
            "e2e_gpu_ms",
            "e2e_wall_ms",
        ]
        if not finite_positive(timing, timing_columns):
            errors.append(f"{cfg.run_id}: non-positive or non-finite raw timing")

        summary.insert(1, "group", cfg.group)
        summary["pair_pipeline_ms_median"] = summary[
            [
                "pair_scan_ms_median",
                "pair_materialize_ms_median",
                "sort_ms_median",
                "range_ms_median",
            ]
        ].sum(axis=1)
        summary["stage_sum_ms_median"] = summary[STAGES].sum(axis=1)
        summary["nearpass_fraction"] = summary["n_nearpass"] / summary["n_resident"]
        summary["active_fraction"] = summary["n_active"] / summary["n_nearpass"]
        summary["blend_fraction"] = summary["n_blend"] / summary["n_candidate"]
        frames.append(summary)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
    else:
        combined = pd.DataFrame()

    if len(manifests) == len(matrix):
        stable_fields = ["gpu", "driver", "torch", "torch_cuda", "code_commit"]
        for field in stable_fields:
            values = {manifest.get(field) for manifest in manifests.values()}
            if len(values) != 1:
                errors.append(f"provenance field {field} varies across runs: {values}")
        for tile in (8, 16, 32):
            values = {
                manifest.get("extension_sha256")
                for manifest in manifests.values()
                if manifest.get("tile_size") == tile
            }
            if len(values) != 1:
                errors.append(f"tile-{tile} extension hash varies across runs: {values}")

    if not combined.empty:
        baseline = combined[combined["group"] == "baseline"]
        for cfg in matrix.itertuples(index=False):
            if cfg.group == "baseline":
                continue
            left = combined[combined["run_id"] == cfg.run_id]
            right = baseline[baseline["scene"] == cfg.scene]
            if left.empty or right.empty or not paired_equal(left, right):
                errors.append(f"{cfg.run_id}: view pairing with baseline failed")

    return combined, errors, notes


def aggregate_runs(combined: pd.DataFrame) -> pd.DataFrame:
    metrics = WORKLOAD_METRICS + QUALITY_METRICS + STAGES + [
        "pair_pipeline_ms_median",
        "stage_sum_ms_median",
        "e2e_gpu_ms_median",
        "e2e_gpu_ms_p95",
        "e2e_wall_ms_median",
        "peak_vram_allocated_bytes",
        "peak_vram_reserved_bytes",
        "nearpass_fraction",
        "active_fraction",
        "blend_fraction",
    ]
    identifiers = ["run_id", "group", "scene", "iteration", "width", "height", "tile_x"]
    aggregated = combined.groupby(identifiers, as_index=False)[metrics].median()
    aggregated["n_pixel_config"] = aggregated["width"] * aggregated["height"]
    return aggregated


def comparison_rows(combined: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    baseline = combined[combined["group"] == "baseline"]
    variants = [
        ("size", "checkpoint_7k_vs_30k"),
        ("resolution", "high_resolution_vs_800px"),
        ("tile", "tile_vs_16"),
    ]
    ratio_metrics = [
        "n_resident",
        "n_nearpass",
        "n_active",
        "n_pair",
        "n_candidate",
        "n_blend",
        "n_pixel",
        "pair_pipeline_ms_median",
        "raster_ms_median",
        "e2e_gpu_ms_median",
        "peak_vram_allocated_bytes",
    ]
    for group, comparison in variants:
        for run_id, variant in combined[combined["group"] == group].groupby("run_id"):
            scene = variant["scene"].iloc[0]
            reference = baseline[baseline["scene"] == scene]
            merged = variant.merge(reference, on=["view_id", "camera_uid", "image_name"], suffixes=("_v", "_b"))
            row = {
                "comparison": comparison,
                "run_id": run_id,
                "scene": scene,
                "iteration": int(variant["iteration"].iloc[0]),
                "width": int(variant["width"].iloc[0]),
                "height": int(variant["height"].iloc[0]),
                "tile": int(variant["tile_x"].iloc[0]),
                "paired_views": len(merged),
            }
            for metric in ratio_metrics:
                row[f"{metric}_ratio"] = float(np.median(merged[f"{metric}_v"] / merged[f"{metric}_b"]))
            for metric in QUALITY_METRICS:
                row[f"{metric}_delta"] = float(np.median(merged[f"{metric}_v"] - merged[f"{metric}_b"]))
            rows.append(row)
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_stage_breakdown(runs: pd.DataFrame, out_dir: Path) -> None:
    data = runs[runs["group"] == "baseline"].set_index("scene").loc[
        ["bicycle", "bonsai", "truck", "drjohnson"]
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bottom = np.zeros(len(data))
    colors = plt.cm.Blues(np.linspace(0.25, 0.9, len(STAGES)))
    for column, label, color in zip(STAGES, STAGE_LABELS, colors):
        values = data[column].to_numpy(float)
        ax.bar(data.index, values, bottom=bottom, label=label, color=color)
        bottom += values
    ax.set_ylabel("Median GPU stage time per view (ms)")
    ax.set_xlabel("Scene (30K checkpoint, tile 16)")
    ax.legend(ncol=3, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save_figure(fig, out_dir, "fig_stage_breakdown")


def plot_filter_funnel(runs: pd.DataFrame, out_dir: Path) -> None:
    data = runs[runs["group"] == "baseline"].set_index("scene").loc[
        ["bicycle", "bonsai", "truck", "drjohnson"]
    ]
    labels = ["Near-pass / resident", "Active / near-pass", "Blended / candidate"]
    columns = ["nearpass_fraction", "active_fraction", "blend_fraction"]
    x = np.arange(len(data))
    width = 0.23
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for index, (label, column) in enumerate(zip(labels, columns)):
        ax.bar(x + (index - 1) * width, 100 * data[column], width, label=label)
    ax.set_xticks(x, data.index)
    ax.set_ylabel("Median retained work (%)")
    ax.set_xlabel("Scene (30K checkpoint, tile 16)")
    ax.set_yscale("log")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", which="both", alpha=0.25)
    save_figure(fig, out_dir, "fig_filter_funnel")


def plot_tile_tradeoff(comparisons: pd.DataFrame, out_dir: Path) -> None:
    data = comparisons[comparisons["comparison"] == "tile_vs_16"].copy()
    baseline_rows = []
    for scene in sorted(data["scene"].unique()):
        baseline_rows.append(
            {
                "scene": scene,
                "tile": 16,
                "n_pair_ratio": 1.0,
                "n_candidate_ratio": 1.0,
                "pair_pipeline_ms_median_ratio": 1.0,
                "raster_ms_median_ratio": 1.0,
                "e2e_gpu_ms_median_ratio": 1.0,
                "psnr_delta": 0.0,
                "ssim_delta": 0.0,
                "lpips_delta": 0.0,
            }
        )
    data = pd.concat([data, pd.DataFrame(baseline_rows)], ignore_index=True)
    grouped = data.groupby("tile", as_index=False).median(numeric_only=True).sort_values("tile")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    left_metrics = [
        ("n_pair_ratio", "Gaussian-tile pairs"),
        ("n_candidate_ratio", "Pixel candidates"),
        ("pair_pipeline_ms_median_ratio", "Pair pipeline time"),
        ("raster_ms_median_ratio", "Raster time"),
        ("e2e_gpu_ms_median_ratio", "End-to-end time"),
    ]
    for column, label in left_metrics:
        axes[0].plot(grouped["tile"], grouped[column], marker="o", label=label)
    axes[0].axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_xticks([8, 16, 32])
    axes[0].set_xlabel("Tile edge length")
    axes[0].set_ylabel("Median ratio to tile 16")
    axes[0].set_yscale("log", base=2)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, frameon=False)

    axes[1].plot(grouped["tile"], grouped["psnr_delta"], marker="o", label="PSNR (dB)")
    axes[1].plot(grouped["tile"], 100 * grouped["ssim_delta"], marker="o", label="SSIM (x100)")
    axes[1].plot(grouped["tile"], 100 * grouped["lpips_delta"], marker="o", label="LPIPS (x100)")
    axes[1].axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_xticks([8, 16, 32])
    axes[1].set_xlabel("Tile edge length")
    axes[1].set_ylabel("Median quality delta to tile 16")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8, frameon=False)
    save_figure(fig, out_dir, "fig_tile_tradeoff")


def plot_paired_ratios(
    comparisons: pd.DataFrame,
    comparison: str,
    metrics: list[tuple[str, str]],
    stem: str,
    xlabel: str,
    out_dir: Path,
) -> None:
    data = comparisons[comparisons["comparison"] == comparison].set_index("scene").loc[
        ["bicycle", "bonsai", "truck", "drjohnson"]
    ]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    for scene, row in data.iterrows():
        values = [row[column] for column, _ in metrics]
        ax.plot(x, values, marker="o", label=scene)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, [label for _, label in metrics], rotation=18, ha="right")
    ax.set_ylabel("Median paired ratio to baseline")
    ax.set_title(xlabel, fontsize=10)
    ax.set_yscale("log", base=2)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    save_figure(fig, out_dir, stem)


def plot_workload_latency(combined: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    scene_colors = {"bicycle": "C0", "bonsai": "C1", "truck": "C2", "drjohnson": "C3"}
    for scene, data in combined.groupby("scene"):
        axes[0].scatter(
            data["n_pair"], data["pair_pipeline_ms_median"], s=11, alpha=0.55,
            color=scene_colors[scene], label=scene,
        )
        axes[1].scatter(
            data["n_candidate"], data["raster_ms_median"], s=11, alpha=0.55,
            color=scene_colors[scene], label=scene,
        )
    axes[0].set_xlabel("Gaussian-tile pair count")
    axes[0].set_ylabel("Pair pipeline time (ms)")
    axes[1].set_xlabel("Pixel candidate visits")
    axes[1].set_ylabel("Raster time (ms)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=8, frameon=False)
    save_figure(fig, out_dir, "fig_workload_latency")


def range_text(values: pd.Series, digits: int = 3) -> str:
    return f"{values.min():.{digits}f}--{values.max():.{digits}f}"


def write_report(
    out_dir: Path,
    matrix: pd.DataFrame,
    combined: pd.DataFrame,
    runs: pd.DataFrame,
    comparisons: pd.DataFrame,
    notes: list[str],
) -> None:
    baseline = runs[runs["group"] == "baseline"]
    tile = comparisons[comparisons["comparison"] == "tile_vs_16"]
    checkpoint = comparisons[comparisons["comparison"] == "checkpoint_7k_vs_30k"]
    resolution = comparisons[comparisons["comparison"] == "high_resolution_vs_800px"]

    lines = [
        "# Paper-matrix validation report",
        "",
        "## Gate result",
        "",
        f"PASS: {len(matrix)} configurations, {len(combined)} paired view records, and "
        f"{int(matrix['views'].mul(matrix['repeats']).sum())} raw timing records passed all checks.",
        "",
        "All configurations used the same RTX 3090, driver, PyTorch build, CUDA 11.8 runtime family, "
        "code commit, and one fixed extension binary per tile size. The count-enabled render matched "
        "the normal render exactly for every recorded output and radius tensor.",
        "",
        "## Descriptive observations",
        "",
        f"- At the 30K/tile-16 baseline, rasterization accounts for "
        f"{range_text(100 * baseline['raster_ms_median'] / baseline['stage_sum_ms_median'], 1)}% "
        "of the median summed stage time across the four scenes.",
        f"- For tile 8 relative to tile 16, the scene-level median Gaussian-tile pair ratio spans "
        f"{range_text(tile[tile['tile'] == 8]['n_pair_ratio'])}, while the pixel-candidate ratio spans "
        f"{range_text(tile[tile['tile'] == 8]['n_candidate_ratio'])}.",
        f"- For tile 32 relative to tile 16, the corresponding pair ratio spans "
        f"{range_text(tile[tile['tile'] == 32]['n_pair_ratio'])}, while the candidate ratio spans "
        f"{range_text(tile[tile['tile'] == 32]['n_candidate_ratio'])}.",
        f"- The 7K-versus-30K checkpoint comparison yields resident-count ratios of "
        f"{range_text(checkpoint['n_resident_ratio'])} and end-to-end time ratios of "
        f"{range_text(checkpoint['e2e_gpu_ms_median_ratio'])} across scenes.",
        f"- The high-versus-800-pixel comparison yields pixel-count ratios of "
        f"{range_text(resolution['n_pixel_ratio'])} and end-to-end time ratios of "
        f"{range_text(resolution['e2e_gpu_ms_median_ratio'])} across scenes.",
        "",
        "These are explanatory measurements on four available scenes and fixed checkpoints, not a "
        "benchmark ranking or a causal isolation of training iteration. In particular, the checkpoint "
        "comparison jointly changes the stored Gaussian set and its learned attributes.",
        "",
        "## Counter interpretation",
        "",
        "- `n_nearpass` is the reference implementation's `p_view.z > 0.2` test; it is not a full-frustum count.",
        "- `n_active` reaches a nonempty screen-tile rectangle in preprocessing.",
        "- `n_pair` is the exact materialized Gaussian-tile association count.",
        "- `n_candidate`, `n_eval`, and `n_blend` are successive per-pixel raster work counts.",
        "- A tile-size change transfers work between association/sort and per-pixel raster paths; it does "
        "  not remove the rendering work as a whole.",
        "",
        "## Transferred-file hash notes",
        "",
    ]
    lines.extend(f"- {note}" for note in notes)
    (out_dir / "VALIDATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    matrix = pd.read_csv(args.matrix)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    combined, errors, notes = load_and_validate(matrix, args.profiles_root)
    if errors:
        (args.out_dir / "VALIDATION_ERRORS.txt").write_text("\n".join(errors) + "\n", encoding="utf-8")
        raise SystemExit(f"validation failed with {len(errors)} error(s); see VALIDATION_ERRORS.txt")

    runs = aggregate_runs(combined)
    comparisons = comparison_rows(combined)
    combined.to_csv(args.out_dir / "VIEW_LEVEL_COMBINED.csv", index=False)
    runs.to_csv(args.out_dir / "RUN_LEVEL_AGGREGATES.csv", index=False)
    comparisons.to_csv(args.out_dir / "PAIRED_COMPARISONS.csv", index=False)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    plot_stage_breakdown(runs, args.out_dir)
    plot_filter_funnel(runs, args.out_dir)
    plot_tile_tradeoff(comparisons, args.out_dir)
    plot_paired_ratios(
        comparisons,
        "checkpoint_7k_vs_30k",
        [
            ("n_resident_ratio", "Resident"),
            ("n_active_ratio", "Active"),
            ("n_pair_ratio", "Pairs"),
            ("n_candidate_ratio", "Candidates"),
            ("e2e_gpu_ms_median_ratio", "End-to-end"),
            ("peak_vram_allocated_bytes_ratio", "Peak VRAM"),
        ],
        "fig_checkpoint_comparison",
        "7K checkpoint relative to 30K",
        args.out_dir,
    )
    plot_paired_ratios(
        comparisons,
        "high_resolution_vs_800px",
        [
            ("n_pixel_ratio", "Pixels"),
            ("n_active_ratio", "Active"),
            ("n_pair_ratio", "Pairs"),
            ("n_candidate_ratio", "Candidates"),
            ("e2e_gpu_ms_median_ratio", "End-to-end"),
            ("peak_vram_allocated_bytes_ratio", "Peak VRAM"),
        ],
        "fig_resolution_scaling",
        "Higher resolution relative to the 800-pixel baseline",
        args.out_dir,
    )
    plot_workload_latency(combined, args.out_dir)
    write_report(args.out_dir, matrix, combined, runs, comparisons, notes)
    print(f"PASS: {len(matrix)} runs, {len(combined)} view rows")


if __name__ == "__main__":
    main()
