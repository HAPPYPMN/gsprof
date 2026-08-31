"""Compact optional plotting for matched-baseline synthesis."""

from __future__ import annotations

from pathlib import Path

from .schema import read_csv


def plot_matched(input_path: Path, output_prefix: Path) -> list[Path]:
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("plotting requires `pip install -e .[plot]`") from exc

    _, rows = read_csv(input_path)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.7, "axes.linewidth": 0.7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "gsprof-v1",
    })
    shapes = {
        "association/list/sorting": "o",
        "rasterization": "s",
        "backward/synchronization": "^",
        "state/data movement": "D",
    }
    palette = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2", "#FF9DA6"]
    fig, ax = plt.subplots(figsize=(3.45, 2.72), constrained_layout=True)
    all_values = [1.0]
    for row in rows:
        all_values.extend([float(row["x_min"]), float(row["x_max"]), float(row["y_min"]), float(row["y_max"])])
    lower = max(0.5, min(all_values) * 0.8)
    upper = max(all_values) * 1.25
    ax.plot([lower, upper], [lower, upper], "--", color="#777777", lw=0.9, zorder=1, label="y=x")
    ax.axhline(1.0, color="#BBBBBB", lw=0.55)
    ax.axvline(1.0, color="#BBBBBB", lw=0.55)
    for index, row in enumerate(rows):
        x, y = float(row["x_geomean"]), float(row["y_geomean"])
        xerr = [[x - float(row["x_q1"])], [float(row["x_q3"]) - x]]
        yerr = [[y - float(row["y_q1"])], [float(row["y_q3"]) - y]]
        color = palette[index % len(palette)]
        reported = row["evidence_type"] == "paper-reported"
        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr,
            fmt=shapes.get(row["workload_type"], "o"), ms=6.0,
            mfc=color if reported else "white", mec=color, mew=1.1,
            ecolor=color, elinewidth=0.8, capsize=2.0, zorder=3,
        )
        ax.annotate(row["work"], (x, y), xytext=(5, 5), textcoords="offset points", color=color, fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.grid(True, which="major", color="#E4E4E4", lw=0.55)
    ax.set_axisbelow(True)
    ax.set_xlabel("Physical workload reduction  Wbase/Wopt")
    ax.set_ylabel("Matched execution speedup  Tbase/Topt")
    ax.text(0.98, 0.03, "IQR error bars", transform=ax.transAxes, ha="right", color="#666666", fontsize=6.3)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    metadata = {
        "pdf": {"Creator": "gsprof", "CreationDate": None, "ModDate": None},
        "svg": {"Creator": "gsprof", "Date": None},
        "png": {"Software": "gsprof"},
    }
    for suffix in ("pdf", "svg", "png"):
        output = output_prefix.with_suffix(f".{suffix}")
        kwargs = {"bbox_inches": "tight", "metadata": metadata[suffix]}
        if suffix == "png":
            kwargs["dpi"] = 600
        fig.savefig(output, **kwargs)
        outputs.append(output)
    plt.close(fig)
    return outputs
