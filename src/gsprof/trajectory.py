"""Reduce matched Forward calls, photo scores and allocator replays by pose."""

from __future__ import annotations

from itertools import product
from math import isfinite
from statistics import median

from .schema import read_csv
from .timing import quantile

MODES = ("packed", "dense", "indexed", "clip", "clip_indexed")
FRAMES = range(97)
REPEATS = range(3)
PHOTO_FRAMES = (0, 24, 48, 72, 96)


def number(row, field):
    value = float(row[field])
    if not isfinite(value):
        raise ValueError(f"non-finite {field}: {row[field]}")
    return value


def grid(path, fields, axes):
    """Require each expected key once, including runs that miss a deadline."""
    rows = {}
    for row in read_csv(path)[1]:
        key = tuple(row[f] for f in fields)
        if key in rows:
            raise ValueError(f"{path}: duplicate {key}")
        rows[key] = row
    expected = set(product(*[map(str, axis) for axis in axes]))
    if rows.keys() != expected:
        raise ValueError(
            f"{path}: missing {len(expected - rows.keys())}, unexpected {len(rows.keys() - expected)} keys"
        )
    return rows


def pose_latencies(timing, mode, hz):
    values = []
    for frame in FRAMES:
        repeats = [
            number(timing[mode, str(frame), str(rep)], "gpu_ms") for rep in REPEATS
        ]
        if min(repeats) <= 0:
            raise ValueError(f"{mode}: non-positive Forward time at frame {frame}")
        values.append(median(repeats))
    return dict(
        p50_ms=median(values),
        p95_ms=quantile(values, 0.95),
        p99_ms=quantile(values, 0.99),
        misses=sum(v > 1000 / hz for v in values),
    )


def trajectory(case, hz):
    timing = grid(
        case / "timing.csv", ("mode", "frame", "rep"), (MODES, FRAMES, REPEATS)
    )
    quality = grid(case / "quality.csv", ("mode", "frame"), (MODES, range(0, 97, 12)))
    memory = grid(case / "memory.csv", ("mode", "frame"), (MODES, FRAMES))
    rows = []
    for mode in MODES:
        peaks, increments, passes = [], [], []
        for frame in FRAMES:
            sample = memory[mode, str(frame)]
            base, peak, temp = (
                int(sample[k]) for k in ("base_bytes", "peak_bytes", "temp_bytes")
            )
            if min(base, temp) < 0 or base + temp != peak:
                raise ValueError(
                    f"invalid allocator record: {case.name}/{mode}/{frame}"
                )
            peaks.append(peak)
            increments.append(temp)
        for frame in PHOTO_FRAMES:
            sample, ref = (quality[m, str(frame)] for m in (mode, "packed"))
            if not sample["photo"] or sample["photo"] != ref["photo"]:
                raise ValueError(f"unmatched photograph: {case.name}/{mode}/{frame}")
            psnr, ssim, lpips = (
                number(sample, k) - number(ref, k) for k in ("psnr", "ssim", "lpips")
            )
            passes.append(psnr >= -0.2 and ssim >= -0.005 and lpips <= 0.01)
        rows.append(
            dict(
                mode=mode,
                **pose_latencies(timing, mode, hz),
                hz=hz,
                poses=len(FRAMES),
                passing_photos=sum(passes),
                photos=len(PHOTO_FRAMES),
                temp_peak_mib=median(increments) / 2**20,
                total_peak_gib=max(peaks) / 2**30,
            )
        )
    return rows


def earlier_timings(case, hz):
    modes = ("graph", "packed", "indexed", "dense", "clip", "dc_pad", "dc_thin")
    t = grid(case / "timing.csv", ("mode", "frame", "rep"), (modes, FRAMES, REPEATS))
    q = grid(case / "quality.csv", ("mode", "frame"), (modes, range(0, 97, 12)))
    return [
        dict(
            mode=m,
            **pose_latencies(t, m, hz),
            nine_pose_temp_mib=median(
                number(q[m, str(i)], "incremental_peak_mib") for i in range(0, 97, 12)
            ),
        )
        for m in modes
    ]


def parity(case):
    geometry = grid(case / "geometry.csv", ("frame",), (FRAMES,))
    clip = grid(case / "parity.csv", ("frame",), (FRAMES,))
    for record in geometry.values():
        if (int(record["active"]), int(record["pairs"])) != (
            int(record["ref_active"]),
            int(record["ref_pairs"]),
        ):
            raise ValueError(
                f"{case.name}: geometry changed at frame {record['frame']}"
            )
    maxima = [
        max(number(row, "max_abs") for row in records.values())
        for records in (geometry, clip)
    ]
    if max(maxima) > 1e-4:
        raise ValueError(f"{case.name}: paired RGB tolerance exceeded")
    return dict(
        poses=len(FRAMES),
        packed_indexed_rgb_max=maxima[0],
        clip_indexed_rgb_max=maxima[1],
    )
