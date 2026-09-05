#!/usr/bin/env python3
"""Normalize formal timing/counter runs and independent NCU captures."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "remote_evidence"
OUT = ROOT / "derived"
BACKENDS = ("Graphdeco", "gsplat", "FlashGS", "StopThePop", "Speedy-Splat")


def number(value: str) -> float:
    return float(value.replace(",", ""))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def formal_rows() -> list[dict[str, object]]:
    specifications = {
        "Graphdeco": ("graphdeco_formal_samegpu_r2", "per_view.csv"),
        "gsplat": ("gsplat_formal_samegpu_r3", "per_view.csv"),
        "StopThePop": ("stopthepop_formal_samegpu_r2", "per_view.csv"),
        "Speedy-Splat": ("speedy_formal_samegpu_r2", "per_view.csv"),
    }
    rows: list[dict[str, object]] = []
    for backend, (directory, filename) in specifications.items():
        for source in read_csv(EVIDENCE / "results" / directory / filename):
            rows.append(
                {
                    "backend": backend,
                    "view": int(source["view_index"]),
                    "image_name": source["image_name"],
                    "n_active": int(source["active_count"]),
                    "n_pair": int(source["pair_count"]),
                    "forward_ms": float(source["gpu_ms_median"]),
                    "forward_p95_ms": float(source["gpu_ms_p95"]),
                    "peak_allocated_bytes": float(source["peak_allocated_mib"]) * 2**20,
                    "peak_reserved_bytes": float(source["peak_reserved_mib"]) * 2**20,
                }
            )

    flash = read_csv(EVIDENCE / "results" / "flashgs_formal_samegpu_r2" / "raw.csv")
    groups: dict[int, list[dict[str, str]]] = defaultdict(list)
    for source in flash:
        groups[int(source["view_index"])].append(source)
    for view, group in sorted(groups.items()):
        times = [float(row["total_forward_ms"]) for row in group]
        rows.append(
            {
                "backend": "FlashGS",
                "view": view,
                "image_name": group[0]["image_name"],
                "n_active": int(group[0]["n_active"]),
                "n_pair": int(group[0]["n_pair"]),
                "forward_ms": statistics.median(times),
                "forward_p95_ms": quantile(times, 0.95),
                "peak_allocated_bytes": max(float(row["peak_allocated_bytes"]) for row in group),
                "peak_reserved_bytes": max(float(row["peak_reserved_bytes"]) for row in group),
            }
        )
    return rows


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def ncu_rows(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith('"ID","Process ID"'))
    return [row for row in csv.DictReader(lines[start:]) if row.get("Kernel Name")]


def classify(backend: str, name: str) -> str:
    if "RadixSort" in name:
        return "sorting"
    if any(token in name for token in ("identifyTileRanges", "intersect_offset_kernel", "renderCUDA", "rasterize_to_pixels")):
        return "rasterization"
    if backend == "gsplat":
        if any(token in name for token in ("projection_ewa", "spherical_harmonics", "intersect_tile", "DeviceScan")):
            return "preprocess_binning"
        return "other"
    if any(token in name for token in ("preprocessCUDA", "DeviceScan", "duplicateWithKeys")):
        return "preprocess_binning"
    return "other"


def normalize_ncu() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    files = {
        "Graphdeco": "graphdeco_samegpu_allviews_r2.csv",
        "gsplat": "gsplat_samegpu_allviews_r2.csv",
        "FlashGS": "flashgs_samegpu_allviews_r2.csv",
        "StopThePop": "stopthepop_samegpu_allviews_r2.csv",
        "Speedy-Splat": "speedy_samegpu_allviews_r2.csv",
    }
    kernels: list[dict[str, object]] = []
    stages: list[dict[str, object]] = []
    for backend, filename in files.items():
        source_rows = ncu_rows(EVIDENCE / "ncu" / filename)
        if len(source_rows) % 4:
            raise RuntimeError(f"{backend}: {len(source_rows)} kernels cannot split into four captures")
        per_view = len(source_rows) // 4
        for view in range(4):
            block = source_rows[view * per_view : (view + 1) * per_view]
            accum = defaultdict(float)
            for index, source in enumerate(block):
                stage = classify(backend, source["Kernel Name"])
                duration_ns = number(source["gpu__time_duration.sum"])
                read_bytes = number(source["dram__bytes_read.sum"])
                write_bytes = number(source["dram__bytes_write.sum"])
                l2_bytes = number(source["lts__t_bytes.sum"])
                kernels.append(
                    {
                        "backend": backend,
                        "view": view,
                        "kernel_index": index,
                        "stage": stage,
                        "kernel_name": source["Kernel Name"],
                        "duration_ns": duration_ns,
                        "dram_read_bytes": read_bytes,
                        "dram_write_bytes": write_bytes,
                        "l2_bytes": l2_bytes,
                    }
                )
                accum[f"{stage}_ms"] += duration_ns / 1e6
                accum["dram_read_bytes"] += read_bytes
                accum["dram_write_bytes"] += write_bytes
                accum["l2_bytes"] += l2_bytes
            stages.append(
                {
                    "backend": backend,
                    "view": view,
                    "preprocess_binning_ms": accum["preprocess_binning_ms"],
                    "sorting_ms": accum["sorting_ms"],
                    "rasterization_ms": accum["rasterization_ms"],
                    "other_ms": accum["other_ms"],
                    "ncu_kernel_sum_ms": sum(value for key, value in accum.items() if key.endswith("_ms")),
                    "dram_read_bytes": accum["dram_read_bytes"],
                    "dram_write_bytes": accum["dram_write_bytes"],
                    "dram_total_bytes": accum["dram_read_bytes"] + accum["dram_write_bytes"],
                    "l2_bytes": accum["l2_bytes"],
                    "kernel_count": per_view,
                }
            )
    return kernels, stages


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(formal: list[dict[str, object]], stages: list[dict[str, object]]) -> list[dict[str, object]]:
    stage_lookup = {(row["backend"], row["view"]): row for row in stages}
    quality_path = OUT / "quality_fixed.csv"
    quality = read_csv(quality_path) if quality_path.exists() else []
    quality_lookup = {(row["backend"], int(row["view"])): row for row in quality}
    joined: list[dict[str, object]] = []
    for row in formal:
        merged = dict(row)
        merged.update({key: value for key, value in stage_lookup[(row["backend"], row["view"])].items() if key not in ("backend", "view")})
        if (row["backend"], row["view"]) in quality_lookup:
            q = quality_lookup[(row["backend"], row["view"])]
            merged.update({"psnr": q["psnr"], "ssim": q["ssim"], "lpips": q["lpips"]})
        joined.append(merged)

    summaries: list[dict[str, object]] = []
    metrics = (
        "n_active", "n_pair", "forward_ms", "peak_allocated_bytes", "peak_reserved_bytes",
        "preprocess_binning_ms", "sorting_ms", "rasterization_ms", "other_ms",
        "ncu_kernel_sum_ms", "dram_read_bytes", "dram_write_bytes", "dram_total_bytes", "l2_bytes",
    )
    if quality:
        metrics += ("psnr", "ssim", "lpips")
    for backend in BACKENDS:
        group = [row for row in joined if row["backend"] == backend]
        output: dict[str, object] = {"backend": backend, "views": len(group)}
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            output[f"{metric}_median"] = statistics.median(values)
            output[f"{metric}_min"] = min(values)
            output[f"{metric}_max"] = max(values)
        summaries.append(output)
    write_rows(OUT / "unified_per_view.csv", joined)
    write_rows(OUT / "unified_backend_summary.csv", summaries)
    return summaries


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    formal = formal_rows()
    kernels, stages = normalize_ncu()
    write_rows(OUT / "ncu_kernel_raw_normalized.csv", kernels)
    write_rows(OUT / "ncu_stage_per_view.csv", stages)
    summaries = aggregate(formal, stages)
    for row in summaries:
        print(
            row["backend"],
            f"active={row['n_active_median'] / 1e6:.3f}M",
            f"pairs={row['n_pair_median'] / 1e6:.3f}M",
            f"forward={row['forward_ms_median']:.3f}ms",
            f"NCU={row['ncu_kernel_sum_ms_median']:.3f}ms",
            f"DRAM={row['dram_total_bytes_median'] / 1e9:.3f}GB",
        )


if __name__ == "__main__":
    main()
