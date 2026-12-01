"""Rebuild the manuscript tables from the frozen matched-input measurement suites."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .extended import analyze
from .schema import write_csv
from .timing import quantile
from .trajectory import MODES


def load(folder, name):
    path = folder / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def groups(rows, *fields):
    result = defaultdict(list)
    for record in rows:
        result[tuple(record[field] for field in fields)].append(record)
    return result


def keyed(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError(f"duplicate measurement: {key}")
        result[key] = row
    return result


def per_call_medians(rows, keys, repeats):
    calls = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in keys)
        rep = int(row["rep"])
        if rep in calls[key]:
            raise ValueError(f"duplicate timing: {key}, repeat {rep}")
        calls[key][rep] = float(row["gpu_ms"])
    expected = set(range(repeats))
    for key, values in calls.items():
        if values.keys() != expected:
            raise ValueError(f"incomplete repeats: {key}")
        yield dict(zip(keys, key), gpu_ms=median(values.values()))


def trajectory_tables(folder):
    medians = per_call_medians(
        load(folder, "route_calls.csv.gz"),
        ("scene", "width", "path", "mode", "frame"),
        30,
    )
    results = []
    for (scene, width, path, mode), poses in sorted(
        groups(medians, "scene", "width", "path", "mode").items()
    ):
        if {int(p["frame"]) for p in poses} != set(range(97)):
            raise ValueError(f"incomplete poses: {scene}/{width}/{path}/{mode}")
        times = [p["gpu_ms"] for p in poses]
        results.append(
            dict(
                scene=scene,
                width=width,
                path=path,
                mode=mode,
                p50_ms=median(times),
                p95_ms=quantile(times, 0.95),
                p99_ms=quantile(times, 0.99),
                over120=sum(t > 1000 / 120 for t in times),
            )
        )
    budget = []
    for (scene, path), values in sorted(groups(results, "scene", "path").items()):
        v = keyed(values, "width", "mode")
        diff = [
            v[w, "indexed"]["over120"] - v[w, "clip"]["over120"]
            for w in ("800", "1920")
        ]
        budget.append(
            dict(
                scene=scene,
                path=path,
                indexed_minus_clip_800=diff[0],
                indexed_minus_clip_1920=diff[1],
                strict_reversal=diff[0] * diff[1] < 0,
            )
        )
    return results, budget


def quality_table(folder):
    counts = defaultdict(list)
    for (scene, width, _), scores in groups(
        load(folder, "photo_scores.csv.gz"), "scene", "width", "photo"
    ).items():
        by = keyed(scores, "mode")
        ref = by["packed",]
        for mode in MODES:
            row = by[mode,]
            ps = float(ref["psnr"]) - float(row["psnr"])
            ss = float(ref["ssim"]) - float(row["ssim"])
            lp = float(row["lpips"]) - float(ref["lpips"])
            counts[scene, width, mode].append(ps <= 0.2 and ss <= 0.005 and lp <= 0.01)
    return [
        dict(scene=s, width=w, mode=m, n_photos=len(v), passed=sum(v))
        for (s, w, m), v in sorted(counts.items())
    ]


def sh_tables(folder):
    traffic = keyed(
        load(folder, "anchor_traffic.csv"), "scene", "width", "frame", "mode"
    )
    widths = keyed(load(folder, "sh_width.csv"), "scene", "width", "frame")
    anchors = []
    for row in load(folder, "anchor_timing.csv"):
        key = tuple(row[k] for k in ("scene", "width", "frame"))
        p, m, i = (float(row[k]) for k in ("packed", "materialized", "indexed"))
        totals = {}
        for mode in ("packed", "materialized", "indexed"):
            c = traffic[key + (mode,)]
            totals[mode] = int(c["dram_read_bytes"]) + int(c["dram_write_bytes"])
        width_control = widths[key]
        anchors.append(
            dict(
                scene=key[0],
                width=key[1],
                frame=key[2],
                p_minus_i_ms=p - i,
                m_minus_i_ms=m - i,
                share_pct=100 * ((m - i) / (p - i)),
                dram_vs_m_pct=100 * (1 - totals["indexed"] / totals["materialized"]),
                dram_vs_p_pct=100 * (1 - totals["indexed"] / totals["packed"]),
                sh3_minus_sh0_ms=float(width_control["sh3_p_minus_i_ms"])
                - float(width_control["sh0_p_minus_i_ms"]),
            )
        )
    summary = []
    for (scene, width), values in sorted(groups(anchors, "scene", "width").items()):
        row = dict(scene=scene, width=width, anchors=len(values))
        for field in (
            "p_minus_i_ms",
            "m_minus_i_ms",
            "share_pct",
            "dram_vs_m_pct",
            "dram_vs_p_pct",
        ):
            nums = [v[field] for v in values]
            row.update(
                {
                    field + "_min": min(nums),
                    field + "_max": max(nums),
                    field + "_median": median(nums),
                }
            )
        summary.append(row)
    return anchors, summary


def tile_table(folder):
    normalized = defaultdict(lambda: defaultdict(list))
    misses = defaultdict(list)
    for (scene, width, photo), items in groups(
        load(folder, "tile_pairs.csv"), "scene", "width", "photo"
    ).items():
        ms = {int(r["tile"]): float(r["forward_ms"]) for r in items}
        for side in (8, 12, 16, 24, 32):
            normalized[scene, width][side].append(ms[side] / ms[16])
        if min(ms[12], ms[16], ms[24]) >= min(ms[8], ms[32]):
            misses[scene, width].append(photo)
    out = []
    for (scene, width), tiles in sorted(normalized.items()):
        curve = {s: median(v) for s, v in tiles.items()}
        exc = misses[scene, width]
        out.append(
            dict(
                scene=scene,
                width=width,
                views=len(tiles[16]),
                best_tile=min(curve, key=curve.get),
                interior_beats_endpoints=len(tiles[16]) - len(exc),
                exceptions=" ".join(sorted(exc)),
                **{f"tile_{s}": v for s, v in curve.items()},
            )
        )
    return out


def backend_tables(folder):
    data = list(load(folder, "six_backends.csv"))
    by = keyed(data, "scene", "photo", "backend")
    summaries = []
    for (scene, name), rr in sorted(groups(data, "scene", "backend").items()):
        result = dict(scene=scene, backend=name, photos=len(rr))
        for metric in ("forward_ms", "psnr", "ssim", "lpips"):
            result[metric] = median(float(r[metric]) for r in rr)
        refs = [by[scene, r["photo"], "graphdeco"] for r in rr]
        result["paired_psnr_delta_db"] = median(
            float(r["psnr"]) - float(b["psnr"]) for r, b in zip(rr, refs)
        )
        summaries.append(result)
    counters = keyed(load(folder, "native_counters.csv"), "scene", "photo", "backend")
    pairs = []
    for (scene, photo, name), v in sorted(by.items()):
        if name != "gsplat":
            continue
        g = by[scene, photo, "graphdeco"]
        item = dict(
            scene=scene,
            photo=photo,
            pair_ratio=int(v["n_pair"]) / int(g["n_pair"]),
            forward_ratio=float(v["forward_ms"]) / float(g["forward_ms"]),
            dram_ratio=None,
        )
        if (scene, photo, name) in counters:

            def traffic(backend):
                r = counters[scene, photo, backend]
                return int(r["dram__bytes_read.sum"]) + int(r["dram__bytes_write.sum"])

            item["dram_ratio"] = traffic("gsplat") / traffic("graphdeco")
        pairs.append(item)
    return summaries, pairs


def codec_table(folder):
    keys = ("codebook", "width", "view", "mode")
    times = {}
    for settings, calls in groups(
        load(folder, "codec_calls.csv.gz"), "codebook", "width", "view"
    ).items():
        # The shared repeat index records shuffled launch order across both schedules.
        if len(calls) != 40 or {int(r["rep"]) for r in calls} != set(range(40)):
            raise ValueError(f"incomplete or repeated codec calls: {settings}")
        for mode in ("once", "per_frame"):
            values = [float(r["gpu_ms"]) for r in calls if r["mode"] == mode]
            if len(values) != 20:
                raise ValueError(f"incomplete codec schedule: {settings}/{mode}")
            times[settings + (mode,)] = median(values)
    pixels = keyed(load(folder, "codec_pixels.csv.gz"), *keys)
    configs = json.loads((folder / "codebooks.json").read_text(encoding="utf-8"))
    results = []
    for config in configs:
        once, per_frame = [], []
        max_abs = 0
        for view in range(251):
            key = (config["codebook"], config["width"], str(view))
            for mode, out in (("once", once), ("per_frame", per_frame)):
                out.append(times[key + (mode,)])
                max_abs = max(max_abs, float(pixels[key + (mode,)]["mode_pixel_max"]))
        deltas = [p - o for p, o in zip(per_frame, once)]
        results.append(
            dict(
                **config,
                views=len(once),
                increment_p50_ms=median(deltas),
                increment_p95_ms=quantile(deltas, 0.95),
                once_ms=median(once),
                per_frame_ms=median(per_frame),
                scene_median_ratio=median(per_frame) / median(once),
                max_pixel_difference=max_abs,
            )
        )
    return results


def rebuild(paper: Path, output: Path):
    paper, output = paper.resolve(), output.resolve()
    if paper == output or paper in output.parents:
        raise ValueError("choose an output directory outside the paper input bundle")
    folder = paper / "matched/records"
    manifest = json.loads((paper / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        if (
            name.startswith("matched/records/")
            and hashlib.sha256((paper / name).read_bytes()).hexdigest() != expected
        ):
            raise ValueError(f"paper input checksum mismatch: {name}")
    routes, budgets = trajectory_tables(folder)
    anchors, sh = sh_tables(folder)
    backends, pairs = backend_tables(folder)
    near = list(load(folder, "near.csv"))
    near_summary = dict(
        conditions=len(near),
        scenes=len({r["scene"] for r in near}),
        improved=sum(int(r["improved_gt_1e_5"]) > 0 for r in near),
        worsened=sum(int(r["worse_gt_1e_5"]) > 0 for r in near),
    )
    tables = dict(
        five_mode_routes=routes,
        route_order=budgets,
        heldout_quality=quality_table(folder),
        sh_anchors=anchors,
        sh_ranges=sh,
        tile_granularity=tile_table(folder),
        six_backends=backends,
        backend_pairs=pairs,
        compgs_full=codec_table(folder),
        near_plane_conditions=[near_summary],
    )
    comparisons = keyed(routes, "scene", "width", "path", "mode")
    gains = [
        (1 - r["p95_ms"] / comparisons[s, w, p, "packed"]["p95_ms"]) * 100
        for (s, w, p, m), r in comparisons.items()
        if m == "indexed"
    ]
    summary = dict(
        sh_cases=len(anchors),
        sh_share_median_pct=median(r["share_pct"] for r in anchors),
        dram_vs_materialized_median_pct=median(r["dram_vs_m_pct"] for r in anchors),
        indexed_p95_gain_min_pct=min(gains),
        indexed_p95_gain_max_pct=max(gains),
        strict_route_reversals=sum(r["strict_reversal"] for r in budgets),
        fewer_pairs_but_slower=sum(
            r["pair_ratio"] < 1 and r["forward_ratio"] > 1 for r in pairs
        ),
        counter_views=sum(r["dram_ratio"] is not None for r in pairs),
        higher_dram_views=sum(
            r["dram_ratio"] is not None and r["dram_ratio"] > 1 for r in pairs
        ),
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        original = {
            "sh3_layouts",
            "kernel_replays",
            "backend_quality",
            "graphdeco_stage_replay",
        }
        counts = analyze(paper / "extended/records", stage, only=original)
        if counts.keys() != original:
            raise ValueError("missing original layout, replay or backend measurements")
        for name, data in tables.items():
            write_csv(stage / (name + ".csv"), list(data[0]), data)
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        for path in stage.iterdir():
            path.replace(output / path.name)
    return {**counts, **{name: len(data) for name, data in tables.items()}}
