#!/usr/bin/env python3
"""Plot Local-GS matched-baseline timing and pair-count evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCENES = ("bicycle", "bonsai", "truck", "drjohnson")
LABELS = {
    "bicycle": "Bicycle",
    "bonsai": "Bonsai",
    "truck": "Truck",
    "drjohnson": "Dr. Johnson",
}
COLORS = {
    "bicycle": "#376795",
    "bonsai": "#D47A2C",
    "truck": "#3D8B65",
    "drjohnson": "#7A5AA6",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-view-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stem", default="fig_runtime_localgs_matched")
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
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.paired_view_csv)
    if len(data) != 64:
        raise AssertionError(f"Expected 64 paired views, found {len(data)}")
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.18))

    rng = np.random.default_rng(7)
    for index, scene in enumerate(SCENES):
        values = data.loc[
            data["scene"] == scene, "kernel_ms_median_speedup"
        ].to_numpy()
        x = index + rng.uniform(-0.105, 0.105, size=values.size)
        axes[0].scatter(
            x,
            values,
            s=9,
            alpha=0.35,
            color=COLORS[scene],
            linewidth=0,
        )
        q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
        axes[0].vlines(index, q25, q75, color=COLORS[scene], linewidth=3.2)
        axes[0].scatter(
            [index], [median], s=31, marker="D", color=COLORS[scene], edgecolor="white", linewidth=0.5, zorder=4
        )
        axes[0].annotate(
            f"{median:.2f}x",
            (index, median),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=6.5,
            color=COLORS[scene],
        )
    axes[0].axhline(1.0, color="#777777", linewidth=0.65, linestyle="--")
    axes[0].set_xticks(range(len(SCENES)), [LABELS[s] for s in SCENES])
    axes[0].set_ylabel("Complete-forward speedup")
    axes[0].set_title("(a) Warp-coherent execution reduces latency", loc="left", fontweight="bold")
    axes[0].grid(axis="y", color="#D9D9D9", alpha=0.8)
    axes[0].spines[["top", "right"]].set_visible(False)

    data = data.copy()
    data["forward_time_ratio"] = 1.0 / data["kernel_ms_median_speedup"]
    for scene in SCENES:
        scene_data = data.loc[data["scene"] == scene]
        axes[1].scatter(
            scene_data["n_pair_ratio"],
            scene_data["forward_time_ratio"],
            s=16,
            alpha=0.58,
            color=COLORS[scene],
            label=LABELS[scene],
            edgecolor="white",
            linewidth=0.3,
        )
    pair_median = float(data["n_pair_ratio"].median())
    time_median = float(data["forward_time_ratio"].median())
    axes[1].axvline(1.0, color="#777777", linewidth=0.65, linestyle="--")
    axes[1].axhline(1.0, color="#777777", linewidth=0.65, linestyle="--")
    axes[1].scatter(
        [pair_median], [time_median], marker="*", s=70, color="#202020", zorder=5
    )
    axes[1].text(
        0.03,
        0.93,
        f"median: pairs {pair_median:.4f}x, time {time_median:.3f}x",
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
    )
    axes[1].set_xlabel(r"Association ratio $N_{pair}^{LocalGS}/N_{pair}^{base}$")
    axes[1].set_ylabel("Forward-time ratio (Local-GS / baseline)")
    axes[1].set_title("(b) Pair count stays nearly unchanged", loc="left", fontweight="bold")
    axes[1].grid(color="#D9D9D9", alpha=0.8)
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.84), handletextpad=0.25, columnspacing=0.7)

    overall_speedup = float(data["kernel_ms_median_speedup"].median())
    psnr_delta = float(data["delta_psnr_db"].median())
    drift = float(data["kernel_ms_median_drift_post_over_pre"].median())
    fig.text(
        0.5,
        0.01,
        f"RTX 3090; 64 matched views; overall median speedup {overall_speedup:.3f}x; median delta-PSNR {psnr_delta:+.5f} dB; baseline post/pre drift {drift:.3f}x.",
        ha="center",
        va="bottom",
        fontsize=6.25,
        color="#444444",
    )
    fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.27, wspace=0.30)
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
