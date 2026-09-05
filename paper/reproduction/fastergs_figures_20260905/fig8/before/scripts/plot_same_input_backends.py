#!/usr/bin/env python3
"""Create the publication figure for same-input backend realization."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from figure_theme import DARK, GRID, METHOD_COLORS, add_panel_caption


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
ORDER = ("Graphdeco", "gsplat", "FlashGS", "StopThePop", "Speedy-Splat")
COLORS = {name: METHOD_COLORS[name] for name in ORDER}
STAGES = (
    ("preprocess_binning_ms", "Preprocess/binning", "#405B73"),
    ("sorting_ms", "Sorting", "#71879A"),
    ("rasterization_ms", "Rasterization", "#A3B2BE"),
    ("other_ms", "Other kernels", "#D7DDE2"),
)
PANEL_CAPTION_Y = -0.31


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def range_panel(ax, summary, metric, scale, title, xlabel, xmax=None):
    for y, backend in enumerate(ORDER):
        row = summary[backend]
        low = float(row[f"{metric}_min"]) / scale
        med = float(row[f"{metric}_median"]) / scale
        high = float(row[f"{metric}_max"]) / scale
        ax.plot([low, high], [y, y], color=COLORS[backend], lw=2.1, solid_capstyle="round")
        ax.scatter(med, y, s=28, color=COLORS[backend], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xlabel(xlabel)
    add_panel_caption(ax, title, y=PANEL_CAPTION_Y)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    if xmax is not None:
        ax.set_xlim(0, xmax)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Calibri", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.4,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_backend_axes(axes) -> None:
    y = np.arange(len(ORDER))
    for index, ax in enumerate(axes):
        ax.set_ylim(len(ORDER) - 0.5, -0.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if index == 0:
            ax.set_yticks(y, ORDER)
        else:
            ax.set_yticks(y, [])


def draw_workload_panel(ax, summary) -> None:
    for row_index, backend in enumerate(ORDER):
        row = summary[backend]
        for metric, marker, offset in (
            ("n_active", "o", -0.12),
            ("n_pair", "s", 0.12),
        ):
            low = float(row[f"{metric}_min"]) / 1e6
            med = float(row[f"{metric}_median"]) / 1e6
            high = float(row[f"{metric}_max"]) / 1e6
            yy = row_index + offset
            ax.plot([low, high], [yy, yy], color=COLORS[backend], lw=1.6, solid_capstyle="round")
            ax.scatter(med, yy, marker=marker, s=24, color=COLORS[backend], edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.45, 5.0)
    ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.set_xlabel("count (million, log scale)")
    add_panel_caption(ax, "(a) Materialized workload", y=PANEL_CAPTION_Y)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color=DARK, markerfacecolor="white",
                   markeredgecolor=DARK, markeredgewidth=1.0, lw=0,
                   label="Active set", markersize=4.5),
            Line2D([0], [0], marker="s", color=DARK, markerfacecolor="white",
                   markeredgecolor=DARK, markeredgewidth=1.0, lw=0,
                   label="Pairs", markersize=4.5),
        ],
        loc="center right", bbox_to_anchor=(1.10, 0.50), frameon=False,
        fontsize=6.1, handletextpad=0.25,
    )


def draw_composition_panel(ax, summary) -> None:
    y = np.arange(len(ORDER))
    left = np.zeros(len(ORDER))
    for metric, label, color in STAGES:
        values = np.array([float(summary[b][f"{metric}_median"]) for b in ORDER])
        totals = np.array([float(summary[b]["ncu_kernel_sum_ms_median"]) for b in ORDER])
        shares = 100.0 * values / totals
        ax.barh(y, shares, left=left, height=0.58, color=color, label=label, edgecolor="white", linewidth=0.35)
        left += shares
    ax.set_xlim(0, 100)
    ax.set_xlabel("NCU kernel-time share (%)")
    add_panel_caption(ax, "(b) Kernel composition", y=PANEL_CAPTION_Y)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def build_main_figure(summary) -> None:
    fig = plt.figure(figsize=(7.16, 2.72), constrained_layout=False)
    grid = fig.add_gridspec(1, 4, width_ratios=[1.18, 1.28, 1.03, 1.08], wspace=0.43)
    axes = [fig.add_subplot(grid[0, index]) for index in range(4)]
    draw_workload_panel(axes[0], summary)
    draw_composition_panel(axes[1], summary)
    range_panel(axes[2], summary, "forward_ms", 1.0, "(c) Unprofiled forward", "ms")
    range_panel(axes[3], summary, "dram_total_bytes", 1e9, "(d) NCU DRAM traffic", "GB/frame")
    style_backend_axes(axes)
    handles = [Line2D([0], [0], color=color, lw=6, label=label) for _, label, color in STAGES]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.54, 0.90), fontsize=6.6)
    fig.subplots_adjust(left=0.145, right=0.995, top=0.79, bottom=0.29)
    stem = FIGURES / "fig_same_input_backend_realization"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = {row["backend"]: row for row in read(DATA / "same_input_backend_summary.csv")}
    configure_style()
    build_main_figure(summary)

    print(FIGURES / "fig_same_input_backend_realization")


if __name__ == "__main__":
    main()
