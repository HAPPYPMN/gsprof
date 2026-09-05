"""Plot the four-panel runtime workload--execution synthesis from frozen CSVs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figure_theme import BLUE, DARK, GRID, METHOD_COLORS, ORANGE, TEAL, add_panel_caption, apply_style


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
AUDIT_DIR = ROOT / "audit"
STEM = "fig_runtime_workload_execution_synthesis"
SEED = 20260901

INPUTS = {
    "runtime_tile_paired_view_metrics.csv": (
        "7a2f8a4e1390327d0c6fb99912ec7fcea8499104f21f29e09a83a58b2aa48ade",
        192,
    ),
    "runtime_synthesis_condition_level.csv": (
        "4f0329334819abbe1c5bebb0226b5690a118e0d5f2a38bbbae5aa8ab8113a4fc",
        98,
    ),
    "runtime_synthesis_master.csv": (
        "b34976f8e4278718df33ff51b89214c4d504d9f757a918034610e43c548f4b8d",
        5,
    ),
}
EXTENDED_TILE_INPUT = (
    "runtime_tile_paired_view_metrics_5tiles.csv",
    "4afc53655f33c7c8d7bd530c63d495b5558ff9a17c0a113fa610442f5545e1ea",
    320,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen(tile_input: str = "3tiles") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = []
    specs = dict(INPUTS)
    if tile_input == "5tiles":
        name, digest, rows = EXTENDED_TILE_INPUT
        specs.pop("runtime_tile_paired_view_metrics.csv")
        specs = {name: (digest, rows), **specs}
    for name, (expected_hash, expected_rows) in specs.items():
        path = DATA / name
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"frozen input hash mismatch: {name}: {actual_hash}")
        frame = pd.read_csv(path)
        if len(frame) != expected_rows:
            raise RuntimeError(f"frozen input row mismatch: {name}: {len(frame)}")
        frames.append(frame)
    tile, condition, master = frames
    expected_tiles = [8, 12, 16, 24, 32] if tile_input == "5tiles" else [8, 16, 32]
    if sorted(tile["tile_x"].unique().tolist()) != expected_tiles:
        raise RuntimeError(f"tile input must contain only {expected_tiles}")
    if tile.groupby("tile_x").size().to_dict() != {x: 64 for x in expected_tiles}:
        raise RuntimeError("tile input must contain 64 paired views per tile size")
    if (condition[["workload_reduction_factor", "execution_speedup"]] <= 0).any().any():
        raise RuntimeError("panel (d) log axes require strictly positive condition values")
    if (master[["x_q1", "x_geomean", "x_q3", "y_q1", "y_geomean", "y_q3"]] <= 0).any().any():
        raise RuntimeError("panel (d) log axes require strictly positive master values")
    if condition["work"].value_counts().to_dict() != master.set_index("work")["n_conditions"].astype(int).to_dict():
        raise RuntimeError("condition/master n_conditions mismatch")
    return tile, condition, master


def median_iqr(frame: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tiles = sorted(frame["tile_x"].unique())
    grouped = frame.groupby("tile_x")[column]
    med = grouped.median().reindex(tiles).to_numpy()
    q1 = grouped.quantile(0.25).reindex(tiles).to_numpy()
    q3 = grouped.quantile(0.75).reindex(tiles).to_numpy()
    return med, q1, q3


def ratio_panel(ax, tile: pd.DataFrame, series, ylabel: str, panel: str, *, compact: bool = False, short: bool = False) -> None:
    tiles = sorted(tile["tile_x"].unique())
    x = np.arange(len(tiles))
    for label, column, color, marker in series:
        med, q1, q3 = median_iqr(tile, column)
        ax.errorbar(
            x,
            med,
            yerr=np.vstack((med - q1, q3 - med)),
            color=color,
            marker=marker,
            markersize=4.7,
            linewidth=1.25,
            elinewidth=0.9,
            capsize=1.6 if short else 2.2,
            label=label,
            zorder=3,
        )
    ax.axhline(1.0, color="#9AA1A8", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_xticks(x, [str(t) for t in tiles])
    ax.set_xlabel("Tile (px)" if compact else "Tile size (pixels)", labelpad=1.2 if short else None)
    ax.set_ylabel(ylabel, labelpad=1.2 if short else None)
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        handlelength=1.15 if compact else 1.4,
        handletextpad=0.35 if compact else 0.5,
        columnspacing=0.68 if compact else 0.9,
        fontsize=6.0 if short else (5.6 if compact else None),
    )


def panel_c(ax, tile: pd.DataFrame, *, compact: bool = False, short: bool = False) -> None:
    rng = np.random.default_rng(SEED)
    tiles = sorted(tile["tile_x"].unique())
    groups = [tile.loc[tile["tile_x"] == t, "p99_over_mean"].to_numpy() for t in tiles]
    colors = ["#A7BED8", "#B8C9A6", "#83B8B2", "#D7B68A", "#E5AE7A"] if len(tiles) == 5 else ["#A7BED8", "#83B8B2", "#E5AE7A"]
    boxes = ax.boxplot(groups, positions=np.arange(len(tiles)), widths=0.48, patch_artist=True, showfliers=False)
    for patch, color in zip(boxes["boxes"], colors):
        patch.set(facecolor=color, edgecolor=DARK, linewidth=0.75, alpha=0.62)
    for item in boxes["whiskers"] + boxes["caps"] + boxes["medians"]:
        item.set(color=DARK, linewidth=0.8)
    for i, (values, color) in enumerate(zip(groups, colors)):
        jitter = rng.uniform(-0.18, 0.18, size=len(values))
        ax.scatter(i + jitter, values, s=8, facecolor=color, edgecolor=DARK, linewidth=0.25, alpha=0.48, zorder=2)
    ax.set_xticks(np.arange(len(tiles)), [str(t) for t in tiles])
    ax.set_xlabel("Tile (px)" if compact else "Tile size (pixels)", labelpad=1.2 if short else None)
    ax.set_ylabel("List imbalance" if compact else "Tile list imbalance", labelpad=1.2 if short else None)
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def panel_d(ax, condition: pd.DataFrame, master: pd.DataFrame, *, compact: bool = False, short: bool = False, clm_right: bool = False) -> None:
    shapes = {"association/list/sorting": "o", "state/data movement": "D"}
    for row in condition.itertuples(index=False):
        color = METHOD_COLORS[row.work]
        filled = row.evidence_type == "paper-reported"
        ax.scatter(
            row.workload_reduction_factor,
            row.execution_speedup,
            s=11,
            marker=shapes[row.workload_type],
            facecolor=color if filled else "white",
            edgecolor=color,
            linewidth=0.55,
            alpha=0.28,
            zorder=2,
        )
    offsets = {"FlashGS": (-37, -12), "HiGS": (6, 8), "Local-GS": (5, 7), "gsplat": (6, 9), "CLM": (7, 3)}
    if clm_right:
        offsets["CLM"] = (7, 3)
    for row in master.itertuples(index=False):
        color = METHOD_COLORS[row.work]
        filled = row.evidence_type == "paper-reported"
        ax.errorbar(
            row.x_geomean,
            row.y_geomean,
            xerr=np.array([[row.x_geomean - row.x_q1], [row.x_q3 - row.x_geomean]]),
            yerr=np.array([[row.y_geomean - row.y_q1], [row.y_q3 - row.y_geomean]]),
            fmt=shapes[row.workload_type],
            markersize=6.0,
            markerfacecolor=color if filled else "white",
            markeredgecolor=color,
            markeredgewidth=1.05,
            ecolor=color,
            elinewidth=0.85,
            capsize=1.4 if short else 2.0,
            zorder=4,
        )
        ax.annotate(
            row.work,
            (row.x_geomean, row.y_geomean),
            xytext=offsets[row.work],
            textcoords="offset points",
            color=color,
            fontsize=6.5 if short else 6.8,
            fontweight="semibold",
            ha="left",
            va="top" if row.work == "FlashGS" else "bottom",
        )
    lo, hi = 0.9, 24.0
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#9AA1A8", linewidth=0.8, zorder=1)
    ax.axhline(1.0, color="#C2C7CC", linewidth=0.55)
    ax.axvline(1.0, color="#C2C7CC", linewidth=0.55)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [1, 2, 4, 8, 16]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(r"Work reduction  $W_b/W_o$" if compact else r"Physical workload reduction  $W_{base}/W_{opt}$", labelpad=1.2 if short else None)
    ax.set_ylabel(r"Execution speedup  $T_b/T_o$" if compact else r"Matched execution speedup  $T_{base}/T_{opt}$", labelpad=1.2 if short else None)
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    legend = [
        Line2D([0], [0], marker=".", color="none", markeredgecolor=DARK, markersize=5, label="Conditions (n=98)"),
        Line2D([0], [0], marker="o", color=DARK, markerfacecolor="white", markersize=5.3, label="Geomean ± IQR (n=5)"),
        Line2D([0], [0], marker="o", color="none", markeredgecolor=DARK, markerfacecolor=DARK, markersize=4.8, label="Reported"),
        Line2D([0], [0], marker="o", color="none", markeredgecolor=DARK, markerfacecolor="white", markersize=4.8, label="Reproduced"),
        Line2D([0], [0], marker="o", color="none", markeredgecolor=DARK, markerfacecolor="white", markersize=4.8, label="Association/list/sort"),
        Line2D([0], [0], marker="D", color="none", markeredgecolor=DARK, markerfacecolor="white", markersize=4.4, label="State/data movement"),
    ]
    if not compact:
        ax.legend(
            handles=legend,
            loc="lower right",
            frameon=True,
            framealpha=0.94,
            ncol=2,
            borderpad=0.24,
            handlelength=0.9,
            handletextpad=0.25,
            columnspacing=0.48,
            labelspacing=0.16,
            fontsize=5.55,
        )


def save(fig, stem: str, *, paper_preview: bool = False) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    metadata = {
        "pdf": {"Title": "Runtime workload--execution synthesis", "Creator": "plot_runtime_workload_execution.py", "CreationDate": None, "ModDate": None},
        "svg": {"Title": "Runtime workload--execution synthesis", "Creator": "plot_runtime_workload_execution.py", "Date": None},
        "png": {"Title": "Runtime workload--execution synthesis", "Software": "plot_runtime_workload_execution.py"},
    }
    for suffix in ("svg", "pdf", "png"):
        path = FIGURES / f"{stem}.{suffix}"
        kwargs = {"bbox_inches": "tight", "metadata": metadata[suffix]}
        if suffix == "png":
            kwargs["dpi"] = 400
        fig.savefig(path, **kwargs)
        if suffix == "svg":
            text = path.read_text(encoding="utf-8")
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write("\n".join(line.rstrip() for line in text.splitlines()) + "\n")
    if paper_preview:
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            AUDIT_DIR / f"{stem}_paper_scale_preview.png",
            bbox_inches="tight",
            dpi=200,
            metadata={"Title": "Runtime workload--execution synthesis 4x1 paper-scale preview", "Software": "plot_runtime_workload_execution.py"},
        )


def write_audit(tile: pd.DataFrame, condition: pd.DataFrame, master: pd.DataFrame, *, variant: str, stem: str, tile_input: str) -> None:
    def triplet(column: str) -> str:
        med, q1, q3 = median_iqr(tile, column)
        return "; ".join(
            f"t{tile_size}: {m:.4f} [{lo:.4f}, {hi:.4f}]"
            for tile_size, m, lo, hi in zip(sorted(tile["tile_x"].unique()), med, q1, q3)
        )

    input_specs = dict(INPUTS)
    if tile_input == "5tiles":
        name, digest, rows = EXTENDED_TILE_INPUT
        input_specs.pop("runtime_tile_paired_view_metrics.csv")
        input_specs = {name: (digest, rows), **input_specs}
    input_lines = [
        f"- `{name}`: SHA-256 `{digest.upper()}`; rows={rows}."
        for name, (digest, rows) in input_specs.items()
    ]
    master_lines = [
        (
            f"- {r.work}: n={int(r.n_conditions)}, x={r.x_geomean:.4f} "
            f"[{r.x_q1:.4f}, {r.x_q3:.4f}], y={r.y_geomean:.4f} "
            f"[{r.y_q1:.4f}, {r.y_q3:.4f}], {r.evidence_type}, {r.workload_type}."
        )
        for r in master.itertuples(index=False)
    ]
    text = "\n".join(
        [
            "# Runtime workload--execution synthesis provenance",
            "",
            "Generated deterministically by `python scripts/plot_runtime_workload_execution.py` from the three frozen CSVs below. The script does not read raw NPZ files or Section 6 same-input/`VIEW_LEVEL_COMBINED` data and does not write any CSV.",
            f"Layout variant: `{variant}`. The 4x1 compact panel preserves the six encodings in its marks and direct method labels while recording their full definitions here: condition points, geomean markers with IQRs, reported/reproduced fill, association--list--sorting/state--data-movement shape, and work color.",
            "",
            "## Frozen inputs",
            "",
            *input_lines,
            "",
            "## Column mapping and filtering",
            "",
            "- Panel (a): `tile_x`; `n_pair_ratio_to_t16`, `n_eval_ratio_to_t16`, and `n_blend_ratio_to_t16`.",
            "- Panel (b): `tile_x`; `pair_pipeline_ms_median_ratio_to_t16`, `raster_ms_median_ratio_to_t16`, and `e2e_gpu_ms_median_ratio_to_t16`.",
            "- Panel (c): `tile_x` and `p99_over_mean` (nonempty tile lists).",
            "- Panel (d), conditions: `workload_reduction_factor` and `execution_speedup`, styled by `work`, `evidence_type`, and `workload_type`.",
            "- Panel (d), master: `x_geomean`, `x_q1`, `x_q3`, `y_geomean`, `y_q1`, and `y_q3`; `n_conditions` is checked against condition counts.",
            "- Zero/nonpositive filtering: 0 rows removed. All 98 condition x/y pairs and all five master x/y summaries are strictly positive; the script fails instead of silently filtering invalid log-axis values.",
            "",
            "## Panel counts and plotted statistics",
            "",
            f"- Panels (a)--(c): {len(tile)} paired-view rows = {tile['tile_x'].nunique()} tile sizes × 64 views; no aggregation across other datasets.",
            f"- (a) `N_pair` median [Q1, Q3]: {triplet('n_pair_ratio_to_t16')}.",
            f"- (a) `N_eval` median [Q1, Q3]: {triplet('n_eval_ratio_to_t16')}.",
            f"- (a) `N_blend` median [Q1, Q3]: {triplet('n_blend_ratio_to_t16')}.",
            f"- (b) association time median [Q1, Q3]: {triplet('pair_pipeline_ms_median_ratio_to_t16')}.",
            f"- (b) raster time median [Q1, Q3]: {triplet('raster_ms_median_ratio_to_t16')}.",
            f"- (b) end-to-end GPU time median [Q1, Q3]: {triplet('e2e_gpu_ms_median_ratio_to_t16')}.",
            f"- (c) P99/mean median [Q1, Q3]: {triplet('p99_over_mean')}.",
            "- (d): 98 low-alpha condition points plus five geomean markers with independent x/y IQR bars. The dashed diagonal is `y=x`; it is a visual reference, not a fitted claim.",
            *master_lines,
            "",
            "## Determinism and outputs",
            "",
            f"- Fixed jitter seed: `{SEED}`; fixed Matplotlib SVG hashsalt and output metadata; editable SVG text (`svg.fonttype=none`).",
            f"- Outputs: `figures/{stem}.svg`, `.pdf`, and `.png`.",
            "",
        ]
    )
    if tile_input == "5tiles":
        audit_name = "RUNTIME_WORKLOAD_EXECUTION_SYNTHESIS_5TILES_4X1_R1P3A.md" if stem.endswith("_r1p3a") else ("RUNTIME_WORKLOAD_EXECUTION_SYNTHESIS_5TILES_4X1_R1P3.md" if stem.endswith("_r1p3") else "RUNTIME_WORKLOAD_EXECUTION_SYNTHESIS_5TILES_4X1.md")
    else:
        audit_name = "RUNTIME_WORKLOAD_EXECUTION_SYNTHESIS_4X1.md" if variant == "4x1" else "RUNTIME_WORKLOAD_EXECUTION_SYNTHESIS.md"
    audit_path = AUDIT_DIR / audit_name
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("2x2", "4x1"), default="2x2")
    parser.add_argument("--tile-input", choices=("3tiles", "5tiles"), default="3tiles")
    parser.add_argument("--layout-revision", choices=("r1.2", "r1.3", "r1.3a"), default="r1.2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tile, condition, master = load_frozen(args.tile_input)
    apply_style()
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "runtime-four-panel-20260901", "font.size": 7.4, "axes.labelsize": 7.8, "axes.titlesize": 8.2, "legend.fontsize": 6.7})
    compact = args.variant == "4x1"
    short = compact and args.layout_revision in ("r1.3", "r1.3a")
    if compact:
        fig, axes = plt.subplots(1, 4, figsize=(7.15, 1.67 if short else 2.70), constrained_layout=True)
        if short:
            fig.set_constrained_layout_pads(w_pad=0.018, h_pad=0.008, wspace=0.025, hspace=0.0)
        axes = np.asarray(axes).reshape(2, 2)
        suffix = "_r1p3a" if args.layout_revision == "r1.3a" else ("_r1p3" if short else "")
        stem = f"{STEM}_{'5tiles_' if args.tile_input == '5tiles' else ''}4x1{suffix}"
    else:
        fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.75), constrained_layout=True)
        stem = STEM
    ratio_panel(
        axes[0, 0],
        tile,
        [(r"$N_{pair}$", "n_pair_ratio_to_t16", BLUE, "o"), (r"$N_{eval}$", "n_eval_ratio_to_t16", ORANGE, "s"), (r"$N_{blend}$", "n_blend_ratio_to_t16", TEAL, "^")],
        "Work / tile 16" if compact else "Work ratio to tile 16",
        "(a)",
        compact=compact,
        short=short,
    )
    ratio_panel(
        axes[0, 1],
        tile,
        [("Assoc." if compact else "Association", "pair_pipeline_ms_median_ratio_to_t16", BLUE, "o"), ("Raster", "raster_ms_median_ratio_to_t16", ORANGE, "s"), ("E2E" if compact else "End-to-end", "e2e_gpu_ms_median_ratio_to_t16", TEAL, "^")],
        "Time / tile 16" if compact else "Time ratio to tile 16",
        "(b)",
        compact=compact,
        short=short,
    )
    panel_c(axes[1, 0], tile, compact=compact, short=short)
    panel_d(axes[1, 1], condition, master, compact=compact, short=short, clm_right=args.layout_revision == "r1.3a")
    if short:
        for ax in axes.flat:
            ax.tick_params(axis="both", which="major", pad=1.4, length=2.2)
    panel_titles = (
        "(a) Workload",
        "(b) Timing",
        "(c) Imbalance",
        "(d) Reduction impact",
    )
    for ax, panel in zip(axes.flat, panel_titles):
        add_panel_caption(ax, panel, y=-0.25 if short else -0.23, fontsize=8.4)
    save(fig, stem, paper_preview=compact)
    write_audit(tile, condition, master, variant=args.variant, stem=stem, tile_input=args.tile_input)
    plt.close(fig)
    print(f"panel_a={len(tile)} rows (64/tile); panel_b={len(tile)} rows (64/tile); panel_c={len(tile)} rows (64/tile); panel_d=98 conditions + 5 master summaries")


if __name__ == "__main__":
    main()
