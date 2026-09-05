#!/usr/bin/env python3
"""Build the matched-baseline GPU runtime synthesis data and figure.

The script reads only frozen project inputs for FlashGS, Local-GS, and gsplat.
HiGS and CLM values are transcribed from the cited primary tables/figure and
are kept here as explicit condition-level records so the aggregate is fully
reproducible.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_theme import DARK, GRID, METHOD_COLORS, MID_GRAY, apply_style


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parent.parent
DATA = ROOT / "data"
OUT = ROOT
DEFAULT_OUT = OUT


def _record(
    work: str,
    ref_id: str,
    evidence_type: str,
    workload_type: str,
    workload_counter: str,
    condition_id: str,
    dataset: str,
    scene: str,
    resolution: str,
    baseline: str,
    optimized: str,
    w_base: float,
    w_opt: float,
    t_base: float,
    t_opt: float,
    timing_unit: str,
    platform: str,
    source_locator: str,
    matched_boundary: str,
    delta_psnr_db: float | None = None,
    delta_ssim: float | None = None,
    delta_lpips: float | None = None,
) -> dict[str, object]:
    return {
        "work": work,
        "ref_id": ref_id,
        "evidence_type": evidence_type,
        "workload_type": workload_type,
        "workload_counter": workload_counter,
        "condition_id": condition_id,
        "dataset": dataset,
        "scene": scene,
        "resolution": resolution,
        "baseline": baseline,
        "optimized": optimized,
        "w_base": w_base,
        "w_opt": w_opt,
        "workload_reduction_factor": w_base / w_opt,
        "t_base": t_base,
        "t_opt": t_opt,
        "timing_unit": timing_unit,
        "execution_speedup": t_base / t_opt,
        "platform": platform,
        "source_locator": source_locator,
        "matched_boundary": matched_boundary,
        "delta_psnr_db_opt_minus_base": delta_psnr_db,
        "delta_ssim_opt_minus_base": delta_ssim,
        "delta_lpips_opt_minus_base": delta_lpips,
    }


def load_flashgs() -> list[dict[str, object]]:
    path = DATA / "runtime_synthesis_flashgs_association_speed.csv"
    df = pd.read_csv(path)
    df = df[df["implementation"] == "FlashGS-Full"].copy()
    rows = []
    for r in df.itertuples(index=False):
        rows.append(
            _record(
                "FlashGS",
                "38",
                "paper-reported",
                "association/list/sorting",
                "maximum Gaussian--tile associations (N_pair)",
                r.condition_id,
                r.dataset,
                r.scene,
                r.resolution,
                "3DGS",
                "FlashGS-Full",
                float(r.baseline_pair_count),
                float(r.configuration_pair_count),
                1.0 / float(r.baseline_avg_fps),
                1.0 / float(r.avg_fps),
                "s/frame (derived from average FPS)",
                "paper platform; matched within Tables 1 and 3",
                f"FlashGS primary PDF pp.7--8, Tables 1 and 3; {r.condition_id}",
                "same pretrained model and scene--resolution condition; Table 1 average FPS paired with Table 3 maximum association count",
            )
        )
    return rows


def load_higs() -> list[dict[str, object]]:
    scenes = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]
    pairs = {
        "1080p": [(12.0, 2.15), (6.6, 0.74), (10.6, 1.05), (11.9, 2.60), (12.0, 1.81), (9.1, 0.77), (8.4, 1.45)],
        "4K": [(31.9, 2.95), (21.2, 1.21), (34.3, 1.80), (29.5, 3.41), (34.8, 2.69), (30.5, 1.39), (22.9, 2.03)],
    }
    times = {
        "1080p": [(3.51, 0.76), (1.41, 0.29), (2.22, 0.36), (3.46, 0.83), (2.66, 0.49), (1.94, 0.34), (2.24, 0.55)],
        "4K": [(8.13, 1.05), (4.94, 0.57), (7.36, 0.68), (7.54, 1.10), (7.90, 0.82), (6.75, 0.66), (5.84, 0.87)],
    }
    rows = []
    for resolution in ("1080p", "4K"):
        for i, scene in enumerate(scenes):
            wb, wo = pairs[resolution][i]
            tb, to = times[resolution][i]
            rows.append(
                _record(
                    "HiGS",
                    "55",
                    "paper-reported",
                    "association/list/sorting",
                    "list/sort entries (gsplat render-tile pairs versus HiGS macro-tile pairs)",
                    f"HiGS-{resolution}-{scene}",
                    "Mip-NeRF 360",
                    scene,
                    resolution,
                    "gsplat 8x8",
                    "HiGS 8x8",
                    wb * 1e6,
                    wo * 1e6,
                    tb,
                    to,
                    "ms/frame (median)",
                    "RTX PRO 6000 Blackwell; gsplat commit ed2557f",
                    f"HiGS primary PDF, Tables 1--2; {scene}, {resolution}, 8x8",
                    "same model, full test-camera split, resolution and 8x8 configuration; pair spatial units differ across implementations",
                )
            )
    return rows


def load_localgs() -> list[dict[str, object]]:
    path = DATA / "runtime_synthesis_localgs_paired_view_metrics.csv"
    df = pd.read_csv(path)
    rows = []
    for i, r in df.iterrows():
        rows.append(
            _record(
                "Local-GS",
                "66",
                "survey-reproduced",
                "association/list/sorting",
                "materialized Gaussian--tile associations (N_pair)",
                f"LocalGS-{r['scene']}-view{int(r['view_id']):02d}",
                "Mip-NeRF 360 / Tanks and Temples / Deep Blending",
                str(r["scene"]),
                f"{int(r['width'])}x{int(r['height'])}",
                "same-tree 3DGS call sites (bracketed)",
                "Local-GS call sites",
                float(r["n_pair_baseline"]),
                float(r["n_pair_localgs"]),
                float(r["external_gpu_ms_median_baseline_bracket"]),
                float(r["external_gpu_ms_median_opt"]),
                "ms/complete-forward call (CUDA events)",
                "RTX 3090; official commit cc141d1ab32c3aafe436b0ae312a4819d0e3601b",
                f"localgs_paired_view_metrics.csv row {i + 2}",
                "same source tree, checkpoint, view and complete-forward boundary; baseline-pre/post geometric bracket",
                delta_psnr_db=float(r["delta_psnr_db"]),
                delta_ssim=float(r["delta_ssim"]),
            )
        )
    return rows


def load_gsplat() -> list[dict[str, object]]:
    path = DATA / "same_input_backend_per_view.csv"
    df = pd.read_csv(path)
    base = df[df["backend"] == "Graphdeco"].set_index("view")
    opt = df[df["backend"] == "gsplat"].set_index("view")
    rows = []
    for view in sorted(set(base.index) & set(opt.index)):
        b, o = base.loc[view], opt.loc[view]
        rows.append(
            _record(
                "gsplat",
                "37",
                "survey-reproduced",
                "association/list/sorting",
                "materialized Gaussian--tile associations (N_pair)",
                f"gsplat-Truck-view{int(view)}",
                "Tanks and Temples",
                "Truck",
                "800x446",
                "Graphdeco official",
                "gsplat",
                float(b["n_pair"]),
                float(o["n_pair"]),
                float(b["forward_ms"]),
                float(o["forward_ms"]),
                "ms/complete-forward call",
                "RTX 3090 GPU 0; fixed 30K Truck PLY and views 0--3",
                f"fig8_same_input_backends/derived/unified_per_view.csv; view {int(view)}",
                "same unified collection file, PLY, view, resolution, tile size and complete-forward boundary; not mixed with R4 bracket timings",
                delta_psnr_db=float(o["psnr"] - b["psnr"]),
                delta_ssim=float(o["ssim"] - b["ssim"]),
                delta_lpips=float(o["lpips"] - b["lpips"]),
            )
        )
    return rows


def load_clm() -> list[dict[str, object]]:
    # Figure 14 bars: Random Order and TSP Order communication volume (GB/batch).
    # Table 5(a): matched Random Order and TSP Order throughput (images/s).
    values = [
        ("Bicycle", 2.8, 2.6, 3.95, 4.03),
        ("Rubble", 4.1, 3.3, 6.23, 6.64),
        ("Alameda", 5.0, 4.0, 7.52, 8.24),
        ("Ithaca", 4.0, 3.0, 12.36, 12.77),
        ("BigCity", 2.0, 1.8, 40.89, 40.74),
    ]
    rows = []
    for scene, bytes_b, bytes_o, ips_b, ips_o in values:
        rows.append(
            _record(
                "CLM",
                "61",
                "paper-reported",
                "state/data movement",
                "CPU-to-GPU communication volume per batch",
                f"CLM-{scene}",
                "CLM five-scene benchmark",
                scene,
                "paper configuration",
                "Random Order",
                "TSP Order",
                bytes_b,
                bytes_o,
                1.0 / ips_b,
                1.0 / ips_o,
                "s/image (derived from images/s)",
                "RTX 4090; per-scene maximum model size from Fig. 8(b)",
                f"CLM primary PDF pp.11--12, Figure 14 and Table 5(a); {scene}",
                "same ordering ablation, GPU, per-scene maximum model and training-throughput boundary",
            )
        )
    return rows


def geomean(values: pd.Series) -> float:
    a = np.asarray(values, dtype=float)
    return float(np.exp(np.mean(np.log(a))))


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for work, g in df.groupby("work", sort=False):
        x = g["workload_reduction_factor"].astype(float)
        y = g["execution_speedup"].astype(float)
        quality_ranges = {}
        for metric in ("delta_psnr_db_opt_minus_base", "delta_ssim_opt_minus_base", "delta_lpips_opt_minus_base"):
            observed = g[metric].dropna().astype(float)
            quality_ranges[f"{metric}_min"] = observed.min() if len(observed) else np.nan
            quality_ranges[f"{metric}_max"] = observed.max() if len(observed) else np.nan
        rows.append(
            {
                "work": work,
                "ref_id": g["ref_id"].iloc[0],
                "evidence_type": g["evidence_type"].iloc[0],
                "workload_type": g["workload_type"].iloc[0],
                "workload_counter": g["workload_counter"].iloc[0],
                "baseline": g["baseline"].iloc[0],
                "optimized": g["optimized"].iloc[0],
                "platform": g["platform"].iloc[0],
                "n_conditions": len(g),
                "x_geomean": geomean(x),
                "x_q1": x.quantile(0.25),
                "x_q3": x.quantile(0.75),
                "x_min": x.min(),
                "x_max": x.max(),
                "y_geomean": geomean(y),
                "y_q1": y.quantile(0.25),
                "y_q3": y.quantile(0.75),
                "y_min": y.min(),
                "y_max": y.max(),
                "residual_geomean": geomean(y / x),
                "source_locator": " | ".join(dict.fromkeys(g["source_locator"])),
                "matched_boundary": g["matched_boundary"].iloc[0],
                **quality_ranges,
            }
        )
    return pd.DataFrame(rows)


def draw(master: pd.DataFrame, figure_dir: Path) -> None:
    apply_style()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Calibri", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 8,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.hashsalt": "3dgs-runtime-synthesis-v1",
        }
    )
    colors = {name: METHOD_COLORS[name] for name in ("FlashGS", "HiGS", "Local-GS", "gsplat", "CLM")}
    shapes = {"association/list/sorting": "o", "state/data movement": "D", "backward/synchronization": "^"}
    offsets = {
        "FlashGS": (5, -11),
        "HiGS": (-31, 7),
        "Local-GS": (5, 6),
        "gsplat": (5, 6),
        "CLM": (5, 5),
    }

    fig, ax = plt.subplots(figsize=(3.45, 2.72), constrained_layout=True)
    lo, hi = 0.9, 18.0
    ax.plot([lo, hi], [lo, hi], "--", color=MID_GRAY, lw=0.9, zorder=1, label=r"$y=x$")
    ax.axhline(1.0, color="#B8B8B8", lw=0.55, zorder=0)
    ax.axvline(1.0, color="#B8B8B8", lw=0.55, zorder=0)

    for r in master.itertuples(index=False):
        xerr = np.array([[r.x_geomean - r.x_q1], [r.x_q3 - r.x_geomean]])
        yerr = np.array([[r.y_geomean - r.y_q1], [r.y_q3 - r.y_geomean]])
        filled = r.evidence_type == "paper-reported"
        ax.errorbar(
            r.x_geomean,
            r.y_geomean,
            xerr=xerr,
            yerr=yerr,
            fmt=shapes[r.workload_type],
            ms=6.2,
            mfc=colors[r.work] if filled else "white",
            mec=colors[r.work],
            mew=1.15,
            ecolor=colors[r.work],
            elinewidth=0.8,
            capsize=2.1,
            zorder=3,
        )
        ax.annotate(
            r.work,
            (r.x_geomean, r.y_geomean),
            xytext=offsets[r.work],
            textcoords="offset points",
            color=colors[r.work],
            fontsize=7.0,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [1, 2, 4, 8, 16]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.grid(True, which="major", color=GRID, lw=0.55)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"Physical workload reduction  $W_{base}/W_{opt}$")
    ax.set_ylabel(r"Matched execution speedup  $T_{base}/T_{opt}$")

    from matplotlib.lines import Line2D

    legend = [
        Line2D([0], [0], marker="o", color="none", markeredgecolor=DARK, markerfacecolor=MID_GRAY, markersize=5.5, label="Paper-reported"),
        Line2D([0], [0], marker="o", color="none", markeredgecolor=DARK, markerfacecolor="white", markersize=5.5, label="Survey-reproduced"),
        Line2D([0], [0], marker="o", color="none", markeredgecolor=DARK, markerfacecolor="white", markersize=5.5, label="Association/list/sort"),
        Line2D([0], [0], marker="D", color="none", markeredgecolor=DARK, markerfacecolor="white", markersize=5.0, label="State/data movement"),
    ]
    ax.legend(handles=legend, loc="upper left", frameon=True, framealpha=0.96, borderpad=0.45, handletextpad=0.5, labelspacing=0.35)
    metadata = {
        "pdf": {"Creator": "build_runtime_synthesis.py", "CreationDate": None, "ModDate": None},
        "svg": {"Creator": "build_runtime_synthesis.py", "Date": None},
        "png": {"Software": "build_runtime_synthesis.py"},
    }
    for suffix in ("pdf", "svg", "png"):
        kwargs = {"metadata": metadata[suffix]}
        if suffix == "png":
            kwargs["dpi"] = 600
        output_path = figure_dir / f"fig_runtime_matched_synthesis.{suffix}"
        fig.savefig(output_path, bbox_inches="tight", **kwargs)
        if suffix == "svg":
            lines = output_path.read_text(encoding="utf-8").splitlines()
            with output_path.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write("\n".join(line.rstrip(" \t") for line in lines) + "\n")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the matched-baseline GPU runtime synthesis CSVs and figure."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="Output root containing data/ and figures/ (default: %(default)s).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    data_dir = output_dir / "data"
    figure_dir = output_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    rows = load_flashgs() + load_higs() + load_localgs() + load_gsplat() + load_clm()
    condition = pd.DataFrame(rows)
    condition.to_csv(data_dir / "runtime_synthesis_condition_level.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    master = aggregate(condition)
    master.to_csv(data_dir / "runtime_synthesis_master.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    draw(master, figure_dir)
    print(master[["work", "n_conditions", "x_geomean", "y_geomean", "residual_geomean"]].to_string(index=False))


if __name__ == "__main__":
    main()
