"""CPU-only reconstruction of the trajectory, SH3 and codec measurements."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from statistics import median

from .schema import read_csv, write_csv
from .sh_replay import summarize_trace
from .trajectory import earlier_timings, grid, number, parity, trajectory


def codec(folder):
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    timing = read_csv(folder / "timing.csv")[1]
    quality = grid(
        folder / "quality.csv", ("view", "mode"), (range(3), ("once", "per_frame"))
    )
    by_view = defaultdict(dict)
    for row in timing:
        view, mode, rep = int(row["view"]), row["mode"], int(row["rep"])
        group = by_view[view, mode]
        value = number(row, "gpu_ms")
        if rep in group or value <= 0:
            raise ValueError(f"{folder}: invalid or repeated call {view}/{mode}/{rep}")
        group[rep] = value
    if set(by_view) != {(v, m) for v in range(3) for m in ("once", "per_frame")}:
        raise ValueError(f"{folder}: incomplete codec timings")
    for v in range(3):
        once, per_frame = (by_view[v, m] for m in ("once", "per_frame"))
        if (
            len(once) != 20
            or len(per_frame) != 20
            or set(once) | set(per_frame) != set(range(40))
        ):
            raise ValueError(
                f"{folder}: expected 40 interleaved calls per photographed view"
            )
        ref, decoded = (quality[str(v), m] for m in ("once", "per_frame"))
        if (
            ref["photo"] != decoded["photo"]
            or ref["n_pair"] != decoded["n_pair"]
            or number(decoded, "mode_pixel_max") != 0
        ):
            raise ValueError(f"{folder}: decoded output differs")
    return [
        dict(
            checkpoint=folder.name,
            mode=m,
            disk_mb=info["disk_bytes"] / 1e6,
            resident_indexed_mb=info["resident_indexed_bytes"] / 1e6,
            expanded_mb=info["resident_decoded_bytes"] / 1e6,
            forward_ms=median(t for v in range(3) for t in by_view[v, m].values()),
            views=3,
            calls_per_view=20,
        )
        for m in ("once", "per_frame")
    ]


def near_plane(path):
    records = grid(path, ("frame", "near"), (range(0, 97, 12), (0.01, 0.2)))
    return [
        dict(
            scene=path.stem,
            width=800,
            frame=f,
            photo=records[str(f), "0.01"]["photo"],
            rgb_mae_near_001=number(records[str(f), "0.01"], "graph_mae"),
            rgb_mae_near_020=number(records[str(f), "0.2"], "graph_mae"),
        )
        for f in range(0, 97, 12)
    ]


def backend_quality(path):
    data = read_csv(path)[1]
    names = sorted({r["backend"] for r in data})
    views = sorted({r["view"] for r in data})
    records = grid(path, ("backend", "view"), (names, views))
    result = []
    for name in names:
        peaks, deltas = [], defaultdict(list)
        for view in views:
            row, baseline = records[name, view], records["Graphdeco", view]
            if row["image_name"] != baseline["image_name"]:
                raise ValueError(f"{path}: unmatched image for {name}/{view}")
            peaks.append(number(row, "peak_allocated_bytes") / 2**30)
            for metric in ("psnr", "ssim", "lpips"):
                deltas[metric].append(
                    abs(number(row, metric) - number(baseline, metric))
                )
        result.append(
            dict(
                backend=name,
                views=len(views),
                peak_median_gib=median(peaks),
                peak_min_gib=min(peaks),
                peak_max_gib=max(peaks),
                **{k + "_max_abs_delta": max(v) for k, v in deltas.items()},
            )
        )
    return result


def analyze(source, output, hz=120, backends=None, *, only=None):
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("frame rate must be finite and positive")
    tables = defaultdict(list)
    cases = [p for p in (source / "cases").glob("*") if p.is_dir()]
    for case in sorted(
        cases, key=lambda p: (p.name.rsplit("_", 1)[0], int(p.name.rsplit("_", 1)[1]))
    ):
        scene, width = case.name.rsplit("_", 1)
        context = {"scene": scene, "width": int(width)}

        def append(name, records):
            tables[name].extend({**context, **row} for row in records)

        timings = trajectory(case, hz)
        append("trajectory", timings)
        modes = {r["mode"]: r for r in timings}
        append(
            "frame_budgets",
            [
                {
                    **{m + "_misses": r["misses"] for m, r in modes.items()},
                    **{
                        m + "_passing_photos": r["passing_photos"]
                        for m, r in modes.items()
                    },
                }
            ],
        )
        if (case / "geometry.csv").is_file():
            append("parity", [parity(case)])
        if (case / "trace").is_dir():
            stages, calls = summarize_trace(case / "trace")
            append("anchor_sh3", stages)
            append("kernel_replays", calls)
            trace = {r["mode"]: r for r in stages}
            packed, indexed, dense = (modes[m] for m in ("packed", "indexed", "dense"))
            append(
                "sh3_layouts",
                [
                    dict(
                        **{
                            m + "_p95_ms": modes[m]["p95_ms"]
                            for m in ("dense", "packed", "indexed")
                        },
                        **{
                            m + "_peak_gib": modes[m]["total_peak_gib"]
                            for m in ("dense", "packed", "indexed")
                        },
                        **{
                            m + "_" + k: trace[m][k]
                            for k in ("gather_ms", "sh_eval_ms")
                            for m in ("packed", "indexed")
                        },
                        sh_array_share_pct=trace["packed"]["sh_array_share_pct"],
                        indexed_p95_reduction_pct=100
                        * (1 - indexed["p95_ms"] / packed["p95_ms"]),
                        dense_to_indexed_temp_ratio=(
                            dense["temp_peak_mib"] / indexed["temp_peak_mib"]
                            if indexed["temp_peak_mib"]
                            else None
                        ),
                    )
                ],
            )
        if (case / "earlier").is_dir():
            append("archived_trajectory", earlier_timings(case / "earlier", hz))
            append(
                "graphdeco_stage_replay", read_csv(case / "earlier/graph_counts.csv")[1]
            )
    for folder in sorted((source / "compgs").glob("*")):
        if folder.is_dir():
            tables["compgs"].extend(codec(folder))
    for path in sorted((source / "near_plane").glob("*.csv")):
        tables["near_plane"].extend(near_plane(path))
    if (
        backends is None
        and source.name == "records"
        and source.parent.name == "extended"
    ):
        bundled = source.parent.parent / "data" / "same_input_backend_per_view.csv"
        if bundled.exists():
            backends = bundled
    if backends is not None:
        tables["backend_quality"] = backend_quality(backends)
    if not tables:
        raise ValueError(
            f"no measurements under {source}; expected cases/, compgs/ or near_plane/"
        )
    if only is not None:
        tables = {name: data for name, data in tables.items() if name in only}
    for name, rows in tables.items():
        write_csv(output / (name + ".csv"), list(rows[0]), rows)
    return {name: len(rows) for name, rows in tables.items()}
