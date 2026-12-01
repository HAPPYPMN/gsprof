#!/usr/bin/env python3
"""Rebuild the five quantitative survey figures from audited, frozen inputs.

The entry point performs presentation-only transformations. It does not add
literature records, impute unavailable cells, or recompute the RTX 3090
protocol or its frozen statistics.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator
import numpy as np

from figure_theme import (
    BLUE,
    DARK,
    EDGE,
    GRID,
    LIGHT_GRAY,
    MID_GRAY,
    ORANGE,
    PALETTE,
    PALE_GRAY,
    PURPLE,
    SOFT,
    TEAL,
    add_panel_caption,
    apply_style,
    finish_axes,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "figures"
SCENE_COLORS = {
    "bicycle": PALETTE[0],
    "bonsai": PALETTE[1],
    "truck": PALETTE[2],
    "drjohnson": PALETTE[3],
}
STATUS_COLORS = {
    "Reported": BLUE,
    "Reproduced": TEAL,
    "Unavailable": LIGHT_GRAY,
    "N/A": PALE_GRAY,
}


def read_rows(name: str) -> list[dict[str, str]]:
    with (DATA / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def strip_svg_trailing_whitespace(path: Path) -> None:
    """Remove generator-only line-end whitespace without changing SVG content."""
    source = path.read_text(encoding="utf-8")
    terminal_newline = source.endswith(("\n", "\r"))
    normalized = "\n".join(line.rstrip() for line in source.splitlines())
    if terminal_newline:
        normalized += "\n"
    if normalized != source:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(normalized)


def save(fig: plt.Figure, stem: str, *, png: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    extensions = ("pdf", "svg", "png") if png else ("pdf", "svg")
    for ext in extensions:
        target = OUT / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.035}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(target, **kwargs)
        if ext == "svg":
            strip_svg_trailing_whitespace(target)
    plt.close(fig)


def plot_fig6() -> None:
    rows = read_rows("fig6_compression_pairs.csv")
    if len(rows) != 10:
        raise ValueError("Fig. 6 requires the frozen ten paired points")
    flash = read_rows("fig6_flashgs_association_speed.csv")
    configs = ["gsplat", "AdRGS-AABB", "FlashGS-Pre", "FlashGS-Full"]
    if len(flash) != 44 or len({row["condition_id"] for row in flash}) != 11:
        raise ValueError("Fig. 6 association--speed panel requires 44 rows over 11 conditions")
    if {row["implementation"] for row in flash} != set(configs):
        raise ValueError("Fig. 6 association--speed configuration set drifted")
    if any(row["implementation"] == "AdRGS-Full" for row in flash):
        raise ValueError("AdRGS-Full must remain excluded from Fig. 6")
    if any(row["model_identity"] != "same pre-trained model used across rasterizers" for row in flash):
        raise ValueError("Fig. 6 association--speed panel mixed model identity")
    methods = list(dict.fromkeys(row["method"] for row in rows))
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(methods)}
    short = {
        "Reducing Memory Footprint": "Reduced-3DGS",
        "PUP 3D-GS + Vectree": "PUP+Vectree",
        "Compressed 3DGS": "Compressed3DGS",
    }
    offsets = {
        ("storage", "PUP 3D-GS + Vectree"): (-47, 5),
        ("storage", "Compressed 3DGS"): (4, -11),
        ("gaussian", "PUP 3D-GS"): (-35, -12),
        ("gaussian", "Speedy-Splat"): (-43, 6),
    }
    fig, axes = plt.subplots(1, 3, figsize=(9.45, 2.92))
    specs = [
        ("storage", "Storage compression ratio (x)", "(a) Stored bytes"),
        ("gaussian", "Gaussian-count reduction (%)", "(b) Gaussian count"),
    ]
    for ax, (panel, xlabel, title) in zip(axes, specs):
        for row in (item for item in rows if item["panel"] == panel):
            x, y = float(row["x_value"]), float(row["y_speedup"])
            ax.scatter(x, y, s=42, color=colors[row["method"]], edgecolor="white", linewidth=0.6, zorder=3)
            dx, dy = offsets.get((panel, row["method"]), (4, 5))
            ax.annotate(short.get(row["method"], row["method"]), (x, y), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6.4)
        ax.axhline(1.0, color="#8B939B", linewidth=0.7, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Within-paper rendering speedup (x)")
        ax.set_title(title, loc="left")
        finish_axes(ax)
    axes[0].set_xscale("log")
    axes[0].set_xlim(12, 65)
    axes[0].set_xticks([15, 20, 30, 50], labels=["15", "20", "30", "50"])
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylim(0.82, 3.55)
    axes[1].set_xlim(47, 94)
    axes[1].set_ylim(0.72, 7.2)

    association_ax = axes[2]
    config_style = {
        "gsplat": ("o", "#7A838B"),
        "AdRGS-AABB": ("s", SOFT[1]),
        "FlashGS-Pre": ("^", SOFT[2]),
        "FlashGS-Full": ("D", SOFT[0]),
    }
    for implementation in configs:
        subset = [row for row in flash if row["implementation"] == implementation]
        marker, color = config_style[implementation]
        association_ax.scatter(
            [float(row["pair_reduction_percent"]) for row in subset],
            [float(row["avg_speedup_vs_3dgs"]) for row in subset],
            s=31, marker=marker, color=color, edgecolor=EDGE, linewidth=0.4,
            label=implementation, zorder=3,
        )
    association_ax.axhline(1.0, color="#8B939B", linewidth=0.7, linestyle="--")
    association_ax.axvline(0.0, color="#8B939B", linewidth=0.7, linestyle=":")
    association_ax.set_xlim(-6, 97)
    association_ax.set_yscale("log", base=2)
    association_ax.set_ylim(0.68, 16)
    association_ax.set_yticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
    association_ax.set_xlabel("Max. association-count reduction (%)")
    association_ax.set_ylabel("Same-condition rendering speedup (x, log scale)")
    association_ax.set_title("(c) Maximum association count", loc="left")
    finish_axes(association_ax)
    config_handles, config_labels = association_ax.get_legend_handles_labels()
    fig.legend(
        config_handles,
        config_labels,
        loc="lower center",
        frameon=False,
        ncol=4,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.subplots_adjust(bottom=0.25, wspace=0.36)
    save(fig, "fig_ch3_compression_and_work_speedup")


def plot_fig6_four_stage() -> None:
    rows = read_rows("fig6_four_stage_aggregate.csv")
    if {p: sum(r["panel"] == p for r in rows) for p in "abcd"} != {"a": 9, "b": 9, "c": 4, "d": 4}:
        raise ValueError("Fig. 6 four-stage panel identity drift")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.08))
    titles = {"a": "(a) Stored bytes", "b": "(b) Gaussian count", "c": "(c) Active Gaussians", "d": "(d) Screen-space pairs"}
    xlabels = {
        "a": r"Compression ratio ($\times$)",
        "b": "Gaussian reduction (%)",
        "c": "Active-Gaussian reduction (%)",
        "d": "Association reduction (%)",
    }
    colors = {"a": BLUE, "b": TEAL, "c": PURPLE, "d": ORANGE}
    short = {"Compact3DGS":"C3DGS","LightGaussian":"Light","PUP+Vectree":"PUP+V","HAC++-low":"HAC-L","HAC++-high":"HAC-H","Flux-vs-no-densify":"Flux-D","Flux-vs-no-prune":"Flux-P","Mobile-neural-quant":"Mobile-NQ","Compact-Playroom":"C3DGS-P","Compact-Bonsai":"C3DGS-B","Speedy-Splat":"Speedy","Flux-prune":"Flux","Mobile-tau0.2":"Mobile-tau.2","Hier-tau2":"Hier-tau2","Hier-tau3":"Hier-tau3","AdRGS-AABB":"AdRGS","FlashGS-Pre":"FGS-Pre","FlashGS-Full":"FGS-Full"}
    offsets = {
        ("a", "RMF"): (5, 12), ("a", "Compact3DGS"): (-28, 19), ("a", "LightGaussian"): (-14, 17),
        ("a", "PUP+Vectree"): (4, 7), ("a", "HAC++-low"): (8, -13), ("a", "HAC++-high"): (-25, -10),
        ("a", "Flux-vs-no-densify"): (4, -15), ("a", "Flux-vs-no-prune"): (5, 10), ("a", "Mobile-neural-quant"): (7, 11),
        ("b", "RMF"): (5, 11), ("b", "Compact-Playroom"): (7, 8), ("b", "Compact-Bonsai"): (-20, 30),
        ("b", "PUP"): (4, 10), ("b", "Speedy-Splat"): (4, -14), ("b", "HAC++-low"): (5, -12),
        ("b", "HAC++-high"): (-8, -10), ("b", "Flux-prune"): (-14, 17), ("b", "Mobile-tau0.2"): (5, 7),
        ("c", "FLoD-543"): (-3, -14), ("c", "FLoD-432"): (8, 7), ("c", "Hier-tau2"): (4, 7), ("c", "Hier-tau3"): (4, -14),
        ("d", "gsplat"): (4, 6), ("d", "AdRGS-AABB"): (7, -15), ("d", "FlashGS-Pre"): (9, -10), ("d", "FlashGS-Full"): (7, 8),
    }
    for ax, panel in zip(axes, "abcd"):
        for row in (r for r in rows if r["panel"] == panel):
            x, y = float(row["x"]), float(row["y"])
            xmin, xmax, ymin, ymax = (float(row[k]) for k in ("x_min", "x_max", "y_min", "y_max"))
            hollow = "hollow" in row["status"]
            ax.errorbar(x, y, xerr=[[x-xmin], [xmax-x]], yerr=[[y-ymin], [ymax-y]], fmt="none", ecolor=colors[panel], alpha=.45, lw=.8, capsize=2)
            marker = "D" if row["point_id"].startswith("FLoD") else "o"
            ax.scatter(x, y, s=35, marker=marker, facecolor="white" if hollow else colors[panel], edgecolor=colors[panel], linewidth=.9, zorder=3)
            label=short.get(row["point_id"],row["point_id"])
            ax.annotate(label, (x, y), xytext=offsets[(panel,row["point_id"])], textcoords="offset points", fontsize=5.9, arrowprops=dict(arrowstyle="-", lw=.35, color="#777"))
        ax.axhline(1, color="#999", lw=.7, ls="--")
        ax.set_xlabel(xlabels[panel], fontsize=6.7)
        ax.set_ylabel("Matched rendering speedup (x)", fontsize=6.7)
        ax.tick_params(labelsize=6.2)
        finish_axes(ax)
        add_panel_caption(ax, titles[panel], y=-0.32, fontsize=9.4)
    axes[0].set_xscale("log"); axes[3].set_yscale("log", base=2)
    axes[0].set_ylim(.22, 6.25); axes[1].set_ylim(.18, 7.35)
    axes[2].set_ylim(.67, 4.4)
    axes[3].set_yticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
    axes[3].set_ylim(.70, 18)
    fig.subplots_adjust(left=.058, right=.995, top=.98, bottom=.29, wspace=.48)
    save(fig, "fig_ch3_four_stage_workload")
    svg = OUT / "fig_ch3_four_stage_workload.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")


def plot_fig8() -> None:
    rows = sorted(read_rows("fig8_valid_pairs.csv"), key=lambda row: float(row["local_speedup"]))
    if [row["method"] for row in rows] != ["DISTWAR", "DHR", "REACT3D-GPU", "GauRast"]:
        raise ValueError("Fig. 8 must contain exactly the four audited paired comparisons")
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 2.55))
    y = np.arange(len(rows))
    for idx, row in enumerate(rows):
        local, broad = float(row["local_speedup"]), float(row["broader_speedup"])
        ax.plot([broad, local], [idx, idx], color="#AEB7C0", linewidth=1.8, zorder=1)
        ax.scatter(local, idx, s=50, color=SOFT[2], edgecolor=EDGE, linewidth=0.45, zorder=3)
        ax.scatter(broad, idx, s=48, marker="s", color=SOFT[0], edgecolor=EDGE, linewidth=0.45, zorder=3)
        ax.annotate(f"{local:g}x", (local, idx), xytext=(4, 4), textcoords="offset points", fontsize=6.8)
        ax.annotate(f"{broad:g}x", (broad, idx), xytext=(-3, -11), textcoords="offset points", ha="right", fontsize=6.8)
    ax.axvline(1.0, color="#8B939B", linewidth=0.7, linestyle="--")
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.92, 28)
    ax.set_xticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
    ax.set_yticks(y, [row["method"] for row in rows])
    ax.set_xlabel("Speedup over the matched within-paper baseline (x, log scale)")
    ax.set_title("Primary-audited local-to-broader pairs", loc="left")
    finish_axes(ax)
    ax.tick_params(axis="y", length=0)
    scope_handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=SOFT[2], markeredgecolor=EDGE, label="Local / stage"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor=SOFT[0], markeredgecolor=EDGE, label="Broader scope"),
    ]

    fig.legend(
        scope_handles,
        ["Local / stage", "Broader scope"],
        loc="lower center",
        frameon=False,
        ncol=2,
    )
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.28, top=0.88)
    save(fig, "fig_ch4_scope_propagation")


def config_name(row: dict[str, str]) -> str:
    group = row["group"]
    if group == "baseline":
        return "30K / 800 px / tile 16"
    if group == "size":
        return "7K / 800 px / tile 16"
    if group == "resolution":
        return "30K / higher res. / tile 16"
    return f'30K / 800 px / tile {int(float(row["tile_x"]))}'


def plot_fig11() -> None:
    from scipy.stats import spearmanr

    rows = read_rows("VIEW_LEVEL_COMBINED.csv")
    if len(rows) != 320:
        raise ValueError("Fig. 11 requires the frozen 320-view population")
    stats = {row["relationship"]: row for row in read_rows("fig11_correlations.csv")}
    configs = list(dict.fromkeys(config_name(row) for row in rows))
    marker_map = {name: ["o", "D", "s", "^", "v"][idx] for idx, name in enumerate(configs)}
    specs = [
        ("n_active", "n_pair", r"$N_{\mathrm{active}}$", r"$N_{\mathrm{pair}}$", "N_active vs N_pair", "(a) Active Gaussians to pairs"),
        ("n_pair", "sort_ms_median", r"$N_{\mathrm{pair}}$", "Sorting time (ms)", "N_pair vs sorting time", "(b) Pairs to sorting time"),
        ("n_eval", "raster_ms_median", r"$N_{\mathrm{eval}}$", "Raster time (ms)", "N_eval vs raster time", "(c) Evaluations to raster time"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.90))

    def dense_log_label(value, _position):
        exponent = int(np.floor(np.log10(value)))
        coefficient = value / (10 ** exponent)
        if np.isclose(coefficient, 1.0):
            return rf"$10^{{{exponent}}}$"
        if np.isclose(coefficient, 2.0):
            return rf"$2\!\times\!10^{{{exponent}}}$"
        return ""

    for panel_idx, (ax, (xkey, ykey, xlabel, ylabel, stat_key, panel_title)) in enumerate(zip(axes, specs)):
        for scene in SCENE_COLORS:
            for cfg in configs:
                subset = [row for row in rows if row["scene"] == scene and config_name(row) == cfg]
                if not subset:
                    continue
                ax.scatter([float(row[xkey]) for row in subset], [float(row[ykey]) for row in subset],
                           s=10, alpha=0.52, marker=marker_map[cfg], color=SCENE_COLORS[scene],
                           edgecolor="none", rasterized=True)
        stat = stats[stat_key]
        xs = np.asarray([float(row[xkey]) for row in rows])
        ys = np.asarray([float(row[ykey]) for row in rows])
        log_x, log_y = np.log10(xs), np.log10(ys)
        r_squared = np.corrcoef(log_x, log_y)[0, 1] ** 2
        rho = spearmanr(xs, ys)[0]
        if not np.isclose(rho, float(stat["spearman_rho"])):
            raise ValueError(f"Frozen rank correlation disagrees with data for {stat_key}")
        ax.set_title(rf"$R^2={r_squared:.4f},\ \rho={rho:.4f}$", fontsize=7.6, pad=4)
        xx = np.geomspace(xs.min(), xs.max(), 100)
        yy = 10 ** (float(stat["log10_intercept"]) + float(stat["log10_slope"]) * np.log10(xx))
        ax.plot(xx, yy, color=DARK, linewidth=0.9, linestyle="--")
        ax.set_xscale("log"); ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0)))
            axis.set_major_formatter(FuncFormatter(dense_log_label))
        ax.set_xlabel(xlabel, loc="center", labelpad=1)
        ax.set_ylabel(ylabel)
        if panel_idx == 1:
            ax.yaxis.labelpad = 1.5
            ax.tick_params(axis="x", labelsize=6.8)
        finish_axes(ax)
        add_panel_caption(ax, panel_title, y=-0.30)
    scene_handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=scene)
                     for scene, color in SCENE_COLORS.items()]
    config_handles = [Line2D([], [], marker=marker_map[cfg], linestyle="none", color=MID_GRAY, label=cfg)
                      for cfg in configs]
    fig.legend(handles=scene_handles, loc="upper center", bbox_to_anchor=(0.5, 1.005),
               ncol=4, frameon=False, columnspacing=1.15, handletextpad=0.3, fontsize=6.4)
    fig.legend(handles=config_handles, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               ncol=5, frameon=False, columnspacing=0.9, handletextpad=0.3, fontsize=6.4)
    fig.subplots_adjust(bottom=0.26, top=0.76, wspace=0.39)
    save(fig, "fig_ch6_unified_workload_characterization")


def plot_fig12() -> None:
    rows = read_rows("fig12_evidence_matrix.csv")
    expected = ["Graphdeco official matched reference", "gsplat",
                "StopThePop repository—GLOBAL/vanilla", "Speedy-Splat rasterizer"]
    if [row["method"] for row in rows] != expected:
        raise ValueError("Fig. 10 requires the audited four-row reproduction set")
    fig, ax = plt.subplots(figsize=(7.35, 3.15))
    ax.set_xlim(0, 10.6); ax.set_ylim(-0.8, 5.25); ax.axis("off")
    widths = [2.35, 2.65, 1.55, 2.05, 2.00]
    starts = np.cumsum([0] + widths[:-1]).tolist()
    headers = ["Method / configuration", "Work counters, views 0--3",
               "Repository adapter\nforward-call ratio", "Fresh peak VRAM\nallocated / reserved (MiB)",
               "$\\Delta$PSNR (dB)\nfixed uint8 GT"]
    for x, width, header in zip(starts, widths, headers):
        ax.add_patch(Rectangle((x, 4.15), width, 0.72, facecolor="#DCE7EF", edgecolor="white"))
        ax.text(x + width / 2, 4.51, header, ha="center", va="center", fontsize=5.55, fontweight="bold")
    for ridx, row in enumerate(rows):
        y = 3.33 - ridx * 0.86
        pair_text = "pairs unavailable" if not row["pair_min"] else f'{int(row["pair_min"]):,}–{int(row["pair_max"]):,} pairs'
        ratio_text = ("1.000× reference" if ridx == 0 else
                      f'{float(row["forward_ratio_geomean"]):.4f}×\n[{float(row["forward_ratio_min"]):.4f}, {float(row["forward_ratio_max"]):.4f}]')
        psnr_text = ("0 (reference)" if ridx == 0 else
                     f'{float(row["delta_psnr_min_db"]):+.4f} to {float(row["delta_psnr_max_db"]):+.4f}')
        method_display = {"Graphdeco official matched reference": "Graphdeco official\nmatched reference",
                          "StopThePop repository—GLOBAL/vanilla": "StopThePop repository\nGLOBAL/vanilla",
                          "Speedy-Splat rasterizer": "Speedy-Splat rasterizer"}.get(row["method"], row["method"])
        cells = [method_display,
                 f'{int(row["processed_active_min"]):,}–{int(row["processed_active_max"]):,} processed/active\n{pair_text}',
                 ratio_text,
                 f'{float(row["peak_allocated_min_mib"]):.1f}–{float(row["peak_allocated_max_mib"]):.1f}\n{float(row["peak_reserved_min_mib"]):.0f}–{float(row["peak_reserved_max_mib"]):.0f}',
                 psnr_text]
        for cidx, (x, width, value) in enumerate(zip(starts, widths, cells)):
            fill = "#F4F6F8" if ridx == 0 else ("#EAF3F7" if ridx % 2 else "#EEF4EA")
            ax.add_patch(Rectangle((x, y), width, 0.80, facecolor=fill, edgecolor="white"))
            ax.text(x + 0.08 if cidx == 0 else x + width / 2, y + 0.40, value,
                    ha="left" if cidx == 0 else "center", va="center", fontsize=5.55 if cidx == 1 else 5.9)
    ax.text(0, 5.10, "Common input: Tanks & Temples Truck, views 0--3, 800x446, PLY 630,225,580 B, N=2,541,226",
            ha="left", va="center", fontsize=7.0, fontweight="bold")
    ax.text(0, -0.34, "Processed/active is backend-defined: Graphdeco/StopThePop/Speedy count radii>0; gsplat counts packed projected/processed entries. Pairs are materialized intersections/items; Graphdeco does not expose them.", fontsize=5.35, ha="left")
    ax.text(0, -0.62, "Ratios use R4 same-GPU bracket geometric means (gsplat: base26; StopThePop/Speedy: base21), and are neither kernel nor end-to-end speedups. VRAM is R2 fresh-process audit-only absolute data.", fontsize=5.35, ha="left")
    save(fig, "fig_ch6_method_workload_object")


def plot_fig14() -> None:
    from rebuild_evidence_coverage import joint_studies

    ledger = read_rows("ch7_reporting_coverage.csv")
    metrics = read_rows("ch7_reporting_coverage_counts.csv")
    joints = read_rows("ch7_joint_evidence_coverage.csv")
    if len(metrics) != 8 or [row["joint_id"] for row in joints] != ["A", "B", "C", "D"]:
        raise ValueError("Section 7.1 coverage inputs must contain eight metrics and joint conditions A--D")

    fig = plt.figure(figsize=(7.45, 2.75))
    ax = fig.add_axes([0.17, 0.26, 0.25, 0.61])
    joint_ax = fig.add_axes([0.68, 0.26, 0.305, 0.61])

    def stacked_bars(axis, reported, total):
        y = np.arange(len(total))
        axis.barh(y, reported, color=BLUE, height=0.64, label="Paper-reported")
        axis.barh(y, total - reported, left=reported, color=TEAL, height=0.64, label="Survey-reproduced")
        axis.barh(y, 100 - total, left=total, color=LIGHT_GRAY, height=0.64, label="Unavailable")
        axis.set_xlim(0, 100)
        axis.set_xticks([0, 25, 50, 75, 100])
        finish_axes(axis)
        axis.grid(False, axis="y")
        axis.grid(True, axis="x", color=GRID, linewidth=0.55)
        return y

    metric_rows = list(reversed(metrics))
    applicable = np.array([int(row["applicable_n"]) for row in metric_rows])
    reported = 100 * np.array([int(row["reported_n"]) for row in metric_rows]) / applicable
    total = 100 * np.array([int(row["available_n"]) for row in metric_rows]) / applicable
    y = stacked_bars(ax, reported, total)
    for yi, metric, den, value in zip(y, metric_rows, applicable, total):
        ax.text(1.04, yi, f'{metric["available_n"]}/{den} ({value:.1f}%)',
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.1, color=DARK)
    ax.text(1.04, 1.015, "Available", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.1, color=DARK)
    labels = {
        "quality": "Quality",
        "representation": "Representation size /\nGaussian count",
        "workload": "Workload counter",
        "stage": "Stage timing /\nbreakdown",
        "e2e": "End-to-end latency / FPS",
        "memory": "Memory / traffic",
        "power": "Power / energy",
        "training_state": "Training /\nonline updates",
    }
    ax.set_yticks(y, [labels[row["metric"]] for row in metric_rows])
    ax.set_xlabel("Applicable studies (%)")
    add_panel_caption(ax, "(a) Metric-specific coverage", y=-0.30)

    joint_rows = list(reversed(joints))
    joint_counts = []
    for row in joint_rows:
        applicable, available, original = joint_studies(ledger, row)
        if ({r["ref_id"] for r in available} != set(row["available_ref_ids"].split(";"))
                or {r["ref_id"] for r in applicable} != set(row["applicable_ref_ids"].split(";"))):
            raise ValueError(f"Ledger and joint summary disagree for {row['joint_id']}")
        joint_counts.append((len(original), len(available), len(applicable)))
    original, available, denominators = np.array(joint_counts).T
    if len(set(denominators)) != 1:
        raise ValueError("Joint conditions must share a denominator")
    reported = 100 * original / denominators
    total = 100 * available / denominators
    jy = stacked_bars(joint_ax, reported, total)
    for yi, paper, combined in zip(jy, reported, total):
        joint_ax.text(paper - 2, yi, f"{paper:.1f}%", va="center", ha="right",
                      fontsize=8, fontweight="bold", color="white")
        if combined > paper:
            joint_ax.text(combined + 2, yi, f"{combined:.1f}%", va="center", ha="left",
                          fontsize=8, fontweight="bold", color=DARK)
    joint_ax.set_yticks(jy, [f'{row["joint_id"]}. {row["label"]}' for row in joint_rows])
    joint_ax.set_xlabel("Paper-reported and total available (%)")
    add_panel_caption(joint_ax, f"(b) Joint coverage (N = {denominators[0]})", y=-0.30)

    handles, labels_legend = ax.get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc="upper center", bbox_to_anchor=(0.50, 1.02),
               ncol=3, frameon=False, columnspacing=1.8, handlelength=1.7, handletextpad=0.4)
    save(fig, "fig_ch7_reporting_coverage", png=True)


def main() -> None:
    apply_style()
    plot_fig6_four_stage()
    plot_fig11()
    plot_fig14()
    print("Generated the three data-driven figures used by the manuscript as editable SVG and production PDF files.")


if __name__ == "__main__":
    main()
