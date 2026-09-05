#!/usr/bin/env python3
"""Create the publication figure for tile granularity and task skew."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "association": "#376795",
    "raster": "#D47A2C",
    "e2e": "#3D8B65",
    "pair": "#376795",
    "candidate": "#D47A2C",
    "skew": "#7A5AA6",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-view-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stem", default="fig_runtime_tile_granularity")
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Calibri", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.65,
            "grid.linewidth": 0.45,
            "lines.linewidth": 1.25,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def median_iqr(data: pd.DataFrame, metric: str) -> tuple[np.ndarray, ...]:
    grouped = data.groupby("tile_x")[metric]
    tiles = np.asarray(sorted(grouped.groups), dtype=float)
    median = grouped.median().reindex(tiles).to_numpy()
    q25 = grouped.quantile(0.25).reindex(tiles).to_numpy()
    q75 = grouped.quantile(0.75).reindex(tiles).to_numpy()
    return tiles, median, q25, q75


def plot_series(ax, data, metric, label, color, marker) -> None:
    tiles, median, q25, q75 = median_iqr(data, metric)
    ax.fill_between(tiles, q25, q75, color=color, alpha=0.14, linewidth=0)
    ax.plot(tiles, median, color=color, marker=marker, markersize=3.8, label=label)


def finish_axis(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontweight="bold", pad=4)
    ax.set_xlabel("Tile size (pixels)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([8, 16, 32])
    ax.grid(axis="y", color="#D9D9D9", alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.paired_view_csv)
    if len(data) != 192:
        raise AssertionError(f"Expected 192 paired view rows, found {len(data)}")
    if set(data["tile_x"]) != {8, 16, 32}:
        raise AssertionError("Expected tile sizes 8, 16, and 32")

    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.12))

    plot_series(
        axes[0], data, "n_pair_ratio_to_t16", r"Associations $N_{pair}$", COLORS["pair"], "o"
    )
    plot_series(
        axes[0], data, "n_candidate_ratio_to_t16", r"Pixel candidates $N_{cand}$", COLORS["candidate"], "s"
    )
    axes[0].axhline(1.0, color="#777777", linewidth=0.65, linestyle="--")
    finish_axis(axes[0], "(a) Granularity redistributes work", "Paired ratio to 16x16")
    axes[0].legend(frameon=False, loc="upper right", handlelength=1.6)

    plot_series(
        axes[1], data, "pair_pipeline_ms_median_ratio_to_t16", "Association path", COLORS["association"], "o"
    )
    plot_series(
        axes[1], data, "raster_ms_median_ratio_to_t16", "Rasterization", COLORS["raster"], "s"
    )
    plot_series(
        axes[1], data, "e2e_gpu_ms_median_ratio_to_t16", "End-to-end", COLORS["e2e"], "^"
    )
    axes[1].axhline(1.0, color="#777777", linewidth=0.65, linestyle="--")
    finish_axis(axes[1], "(b) Stage optima disagree", "Paired latency ratio to 16x16")
    axes[1].legend(frameon=False, loc="upper right", handlelength=1.55)

    plot_series(
        axes[2], data, "p99_over_mean", "P99 / mean", COLORS["skew"], "D"
    )
    finish_axis(axes[2], "(c) Tile tasks retain a long tail", "List-length tail ratio")
    axes[2].set_ylim(bottom=0)
    for tile, median in data.groupby("tile_x")["p99_over_mean"].median().items():
        axes[2].annotate(
            f"{median:.2f}x",
            (tile, median),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=6.4,
            color=COLORS["skew"],
        )

    fig.text(
        0.5,
        0.01,
        "RTX 3090; 4 scenes x 16 matched test views; lines show medians and bands show IQR across 64 views per tile size.",
        ha="center",
        va="bottom",
        fontsize=6.25,
        color="#444444",
    )
    fig.subplots_adjust(left=0.065, right=0.995, top=0.90, bottom=0.25, wspace=0.36)

    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            args.out_dir / f"{args.stem}.{suffix}",
            bbox_inches="tight",
            pad_inches=0.025,
            dpi=320,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
