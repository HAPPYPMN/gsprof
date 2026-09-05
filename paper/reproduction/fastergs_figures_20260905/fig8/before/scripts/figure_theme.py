"""Shared visual theme for the manuscript's quantitative figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


# Color-blind-conscious, print-friendly semantic palette.  Keep these roles
# stable across figures: preprocessing/association=blue, rasterization=orange,
# end-to-end=teal, state/order=purple, and the fifth categorical series=red.
BLUE = "#3366A6"
ORANGE = "#D9772A"
TEAL = "#2A8C82"
PURPLE = "#7A5AA6"
RED = "#C55252"
DARK = "#303840"
MID_GRAY = "#777777"
LIGHT_GRAY = "#D9DEE5"
PALE_GRAY = "#F2F3F5"
GRID = "#E4E8ED"
EDGE = DARK
PANEL_CAPTION_SIZE = 9.0

PALETTE = [BLUE, TEAL, ORANGE, PURPLE, RED]
SOFT = ["#9DB8D6", "#83B8B2", "#E5AE7A", "#AB98C4", "#D78D8D"]
BLUE_SCALE = ["#A7BED8", "#7FA1C8", "#587FAF", BLUE]

METHOD_COLORS = {
    "Graphdeco": MID_GRAY,
    "FlashGS": BLUE,
    "HiGS": ORANGE,
    "Local-GS": TEAL,
    "gsplat": PURPLE,
    "CLM": RED,
    "StopThePop": ORANGE,
    "Speedy-Splat": RED,
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Calibri", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "axes.linewidth": 0.75,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.3,
            "grid.alpha": 0.28,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "figure.dpi": 200,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def finish_axes(ax) -> None:
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_panel_caption(ax, text: str, *, y: float = -0.25, fontsize: float = PANEL_CAPTION_SIZE) -> None:
    """Place a consistent subfigure caption below its x-axis label."""
    ax.text(
        0.5,
        y,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=fontsize,
        fontweight="semibold",
        clip_on=False,
    )


def save_figure(fig, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=320)
    plt.close(fig)
