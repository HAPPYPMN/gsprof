"""Explicit operation partitions and repetition-first reference timing."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from pathlib import Path

from .schema import read_csv


REFERENCE_STAGES = {
    "projection": ("preprocess_ms",),
    "sorting": ("pair_scan_ms", "pair_materialize_ms", "sort_ms", "range_ms"),
    "blending": ("raster_ms",),
}


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def reference_timings(path: Path) -> dict[tuple[str, int], dict[str, object]]:
    """Validate and sum each repeat before reducing across repeats.

    stage_sum_ms is a check, never a second operation; e2e_gpu_ms is an
    independent full-render measurement, never reconstructed from stages.
    """
    fields, rows = read_csv(path)
    operations = [op for ops in REFERENCE_STAGES.values() for op in ops]
    if len(operations) != len(set(operations)):
        raise ValueError("duplicate operation in stage partition")
    required = {"run_id", "view_id", "repeat", "e2e_gpu_ms", *operations}
    if not required <= set(fields):
        raise ValueError(f"{path}: missing raw timing columns {sorted(required - set(fields))}")
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        key = (row["run_id"], int(row["view_id"]), int(row["repeat"]))
        if key in seen:
            raise ValueError(f"{path}: duplicate timing repeat {key}")
        seen.add(key)
        values = {op: float(row[op]) for op in operations + ["e2e_gpu_ms"]}
        if any(not math.isfinite(v) or v < 0 for v in values.values()):
            raise ValueError(f"{path}: invalid timing {key}")
        sample = {stage: sum(values[op] for op in ops)
                  for stage, ops in REFERENCE_STAGES.items()}
        if row.get("stage_sum_ms") and not math.isclose(
            sum(sample.values()), float(row["stage_sum_ms"]), rel_tol=1e-9, abs_tol=1e-8
        ):
            raise ValueError(f"{path}: stage partition does not conserve timing {key}")
        sample.update(e2e=values["e2e_gpu_ms"], sort_kernel=values["sort_ms"])
        groups[key[:2]].append((key[2], sample))
    result = {}
    for key, samples in groups.items():
        if sorted(repeat for repeat, _ in samples) != list(range(len(samples))):
            raise ValueError(f"{path}: missing or non-zero-based repeats for {key}")
        out = {"raw_repeat_count": len(samples), "timing_aggregation": "median of per-repeat stage sums"}
        for stage in (*REFERENCE_STAGES, "e2e", "sort_kernel"):
            values = [s[stage] for _, s in samples]
            out[f"{stage}_ms"] = statistics.median(values)
            out[f"{stage}_p95_ms"] = quantile(values, 0.95)
        result[key] = out
    return result


def classify_kernel(backend: str, name: str) -> str:
    """Conservative named-kernel mapping; unknown helpers remain unassigned.

    FlashGS materializes records inside preprocessing, so its joint scope
    cannot be split into Projection and Sorting from this capture.
    gsplat DeviceScan is deliberately unassigned: projection compaction and
    association prefix scans share CUB symbols in the frozen capture.
    """
    if backend == "FlashGS" and "preprocessCUDA" in name:
        return "projection_sorting_joint"
    if any(token in name for token in (
        "RadixSort", "duplicateWithKeys", "identifyTileRanges",
        "intersect_tile", "intersect_offset",
    )):
        return "sorting"
    if "DeviceScan" in name:
        return "unassigned" if backend == "gsplat" else "sorting"
    if any(token in name for token in ("preprocessCUDA", "projection_ewa", "spherical_harmonics")):
        return "projection"
    if any(token in name for token in ("renderCUDA", "rasterize_to_pixels")):
        return "blending"
    return "unassigned"


def kernel_timings(path: Path) -> dict[tuple[str, int], dict[str, object]]:
    """Reclassify each captured launch once; preserve total replay duration."""
    _, rows = read_csv(path)
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["backend"], int(row["view"]), int(row["kernel_index"]))
        if key in seen:
            raise ValueError(f"duplicate NCU launch {key}")
        seen.add(key)
        value = float(row["duration_ns"]) / 1e6
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid NCU duration {key}")
        groups[key[:2]].append((row["kernel_name"], value))
    result = {}
    for key, launches in groups.items():
        sums = {stage: 0.0 for stage in (
            "projection", "sorting", "blending", "projection_sorting_joint", "unassigned"
        )}
        sort = 0.0
        for name, value in launches:
            sums[classify_kernel(key[0], name)] += value
            if "RadixSort" in name:
                sort += value
        total = sum(value for _, value in launches)
        if not math.isclose(sum(sums.values()), total, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"NCU partition does not conserve timing {key}")
        result[key] = {**{f"ncu_{stage}_ms": value for stage, value in sums.items()},
                       "ncu_sort_kernel_ms": sort, "ncu_kernel_sum_ms": total,
                       "kernel_count": len(launches)}
    return result
