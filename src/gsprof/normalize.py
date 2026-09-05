"""Adapters from this survey's frozen native artifacts to GSProf schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .schema import MATCHED_FIELDS, PROFILE_FIELDS, SCHEMA_VERSION, read_csv, write_csv
from .timing import reference_timings, kernel_timings
import math


def _resolution(width: object, height: object) -> str:
    return f"{int(float(str(width)))}x{int(float(str(height)))}"


def _portable_path(path: Path) -> str:
    parts = path.parts
    if "experiments" in parts:
        index = parts.index("experiments")
        return Path(*parts[index:]).as_posix()
    return path.as_posix()


def _value(row: dict[str, str], key: str) -> str:
    value = row.get(key, "")
    return "" if str(value).strip().lower() in {"unavailable", "n/a", "na"} else value


def _sum_available(row: dict[str, str], keys: tuple[str, ...]) -> str:
    values = [_value(row, key) for key in keys]
    if any(value == "" for value in values):
        return ""
    return str(sum(float(value) for value in values))


def workload_3090(path: Path, timings_root: Path | None = None) -> list[dict[str, object]]:
    _, native = read_csv(path)
    rows: list[dict[str, object]] = []
    root = timings_root if timings_root is not None else path.parent.parent / "profiles"
    timing_cache = {}
    seen = set()
    for row in native:
        run_id = row["run_id"]
        view_id = int(float(row["view_id"]))
        key = (run_id, view_id)
        if key in seen:
            raise ValueError(f"duplicate profile {key}")
        seen.add(key)
        if Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError(f"invalid run_id {run_id!r}")
        raw = root / run_id / "timing_raw.csv"
        if run_id not in timing_cache:
            if timings_root is not None and not raw.exists():
                raise FileNotFoundError(raw)
            timing_cache[run_id] = reference_timings(raw) if raw.exists() else None
        timings = timing_cache[run_id]
        sample = timings[key] if timings is not None else None
        if sample and row.get("repeat_count") and sample["raw_repeat_count"] != int(row["repeat_count"]):
            raise ValueError(f"repeat_count mismatch for {key}")
        rows.append({
            "schema_version": SCHEMA_VERSION,
            "record_id": f"workload3090:{run_id}:view{view_id}",
            "method": "Graphdeco instrumented reference",
            "evidence_type": "survey-reproduced",
            "dataset": "Mip-NeRF 360 / Tanks and Temples / Deep Blending",
            "scene": row["scene"],
            "view_id": view_id,
            "condition_id": run_id,
            "resolution": _resolution(row["width"], row["height"]),
            "platform": "RTX 3090; PyTorch 2.6.0+cu118; driver 550.54.14",
            "source_commit": "d795607a0495056046a802e4f89f9f9caba67fe9",
            "checkpoint": _value(row, "iteration"),
            "tile_width": _value(row, "tile_x"),
            "tile_height": _value(row, "tile_y"),
            "timing_scope": "instrumented Forward; CUDA-event stage medians and end-to-end GPU median",
            "stage_timing_scope": (
                "Projection = preprocess; Sorting = pair scan + pair materialization + sort + range; "
                "Blending = raster (traversal, response/alpha, checks, accumulation, termination); "
                "Backward excludes Update; Forward independently timed"
            ),
            "warmup_count": _value(row, "warmup_count"),
            "repeat_count": _value(row, "repeat_count"),
            "model_file_bytes": _value(row, "model_file_bytes"),
            "n_resident": _value(row, "n_resident"),
            "n_frustum": _value(row, "n_frustum"),
            "n_nearpass": _value(row, "n_nearpass"),
            "n_active": _value(row, "n_active"),
            "n_pair": _value(row, "n_pair"),
            "n_candidate": _value(row, "n_candidate"),
            "n_eval": _value(row, "n_eval"),
            "n_blend": _value(row, "n_blend"),
            "tile_count": _value(row, "tile_count"),
            "nonempty_tile_count": _value(row, "nonempty_tile_count"),
            "tile_list_p50": _value(row, "tile_list_p50"),
            "tile_list_p95": _value(row, "tile_list_p95"),
            "tile_list_max": _value(row, "tile_list_max"),
            "projection_ms": _value(row, "preprocess_ms_median"),
            "sorting_ms": "",
            "sorting_component_medians_sum_ms": _sum_available(row, (
                "pair_scan_ms_median", "pair_materialize_ms_median", "sort_ms_median", "range_ms_median",
            )),
            "sort_kernel_ms": _value(row, "sort_ms_median"),
            "sort_kernel_p95_ms": _value(row, "sort_ms_p95"),
            "timing_aggregation": "native component medians only; Sorting median unavailable without repeats",
            "raw_timing_source": "",
            "blending_ms": _value(row, "raster_ms_median"),
            "backward_ms": "",
            "e2e_ms": _value(row, "e2e_gpu_ms_median"),
            "projection_p95_ms": _value(row, "preprocess_ms_p95"),
            "sorting_p95_ms": "",
            "blending_p95_ms": _value(row, "raster_ms_p95"),
            "backward_p95_ms": "",
            "e2e_p95_ms": _value(row, "e2e_gpu_ms_p95"),
            "peak_allocated_bytes": _value(row, "peak_vram_allocated_bytes"),
            "peak_reserved_bytes": _value(row, "peak_vram_reserved_bytes"),
            "psnr": _value(row, "psnr"),
            "ssim": _value(row, "ssim"),
            "lpips": _value(row, "lpips"),
            "source_locator": f"{_portable_path(path)}::{run_id}/view={view_id}",
            "notes": "count-enabled and normal renders produced matching outputs and radii",
        })
        if sample:
            rows[-1].update({k: v for k, v in sample.items() if k != "raw_repeat_count"})
            rows[-1]["raw_timing_source"] = _portable_path(raw)
            if row.get("e2e_gpu_ms_median") and not math.isclose(
                float(row["e2e_gpu_ms_median"]), float(sample["e2e_ms"]), rel_tol=1e-7
            ):
                raise ValueError(f"Forward summary/raw mismatch for {key}")
    return rows


def same_input_backends(path: Path, kernels_path: Path | None = None) -> list[dict[str, object]]:
    _, native = read_csv(path)
    rows: list[dict[str, object]] = []
    kernel_path = kernels_path if kernels_path is not None else path.with_name("ncu_kernel_raw_normalized.csv")
    if kernels_path is not None and not kernel_path.exists():
        raise FileNotFoundError(kernel_path)
    kernels = kernel_timings(kernel_path) if kernel_path.exists() else None
    seen = set()
    for row in native:
        backend = row["backend"]
        view_id = int(float(row["view"]))
        key = (backend, view_id)
        if key in seen:
            raise ValueError(f"duplicate backend profile {key}")
        seen.add(key)
        rows.append({
            "schema_version": SCHEMA_VERSION,
            "record_id": f"sameinput:{backend}:view{view_id}",
            "method": backend,
            "evidence_type": "survey-reproduced",
            "dataset": "Tanks and Temples",
            "scene": "Truck",
            "view_id": view_id,
            "condition_id": f"Truck-30K-800x446-{backend}",
            "resolution": "800x446",
            "platform": "RTX 3090 GPU 0; fixed same-input renderer protocol",
            "source_commit": "see backend manifest",
            "timing_scope": "complete Forward CUDA event; NCU kernel replay reported separately",
            "stage_timing_scope": (
                "Complete stage timers unavailable; ncu_* fields are separate replay kernel buckets; "
                "FlashGS preprocess is joint Projection+Sorting; unassigned helpers remain explicit"
            ),
            "warmup_count": 5,
            "repeat_count": 30,
            "n_active": _value(row, "n_active"),
            "n_pair": _value(row, "n_pair"),
            "projection_ms": "",
            "sorting_ms": "",
            "blending_ms": "",
            "backward_ms": "",
            "e2e_ms": _value(row, "forward_ms"),
            "e2e_p95_ms": _value(row, "forward_p95_ms"),
            "ncu_kernel_sum_ms": _value(row, "ncu_kernel_sum_ms"),
            "kernel_count": _value(row, "kernel_count"),
            "dram_read_bytes": _value(row, "dram_read_bytes"),
            "dram_write_bytes": _value(row, "dram_write_bytes"),
            "dram_total_bytes": _value(row, "dram_total_bytes"),
            "l2_bytes": _value(row, "l2_bytes"),
            "peak_allocated_bytes": _value(row, "peak_allocated_bytes"),
            "peak_reserved_bytes": _value(row, "peak_reserved_bytes"),
            "psnr": _value(row, "psnr"),
            "ssim": _value(row, "ssim"),
            "lpips": _value(row, "lpips"),
            "source_locator": f"{_portable_path(path)}::{backend}/view={view_id}",
            "notes": "fixed PLY, camera workload, resolution, and backend-native execution",
            "timing_aggregation": "independent Forward median; NCU per-capture launch sums",
        })
        if kernels is not None:
            sample = kernels[key]
            if row.get("ncu_kernel_sum_ms") and not math.isclose(
                float(row["ncu_kernel_sum_ms"]), float(sample["ncu_kernel_sum_ms"]), rel_tol=1e-9
            ):
                raise ValueError(f"NCU summary/launch mismatch for {key}")
            rows[-1].update(sample)
            rows[-1]["raw_timing_source"] = _portable_path(kernel_path)
        else:
            rows[-1]["stage_timing_scope"] += "; launch records unavailable, no stage reconstruction"
    return rows


def localgs_matched(path: Path) -> list[dict[str, object]]:
    _, native = read_csv(path)
    rows: list[dict[str, object]] = []
    for index, row in enumerate(native, start=2):
        view_id = int(float(row["view_id"]))
        rows.append({
            "schema_version": SCHEMA_VERSION,
            "record_id": f"localgs:{row['scene']}:view{view_id}",
            "work": "Local-GS",
            "evidence_type": "survey-reproduced",
            "workload_type": "Sorting association generation and list work",
            "workload_counter": "materialized Gaussian--tile associations (N_pair)",
            "condition_id": f"LocalGS-{row['scene']}-view{view_id:02d}",
            "dataset": "Mip-NeRF 360 / Tanks and Temples / Deep Blending",
            "scene": row["scene"],
            "resolution": _resolution(row["width"], row["height"]),
            "baseline": "same-tree 3DGS call sites (bracketed)",
            "optimized": "Local-GS call sites",
            "w_base": row["n_pair_baseline"],
            "w_opt": row["n_pair_localgs"],
            "t_base": row["external_gpu_ms_median_baseline_bracket"],
            "t_opt": row["external_gpu_ms_median_opt"],
            "timing_unit": "ms/complete-forward call (CUDA events)",
            "platform": "RTX 3090; official commit cc141d1ab32c3aafe436b0ae312a4819d0e3601b",
            "source_locator": f"{_portable_path(path)}::row={index}",
            "matched_boundary": "same source tree, checkpoint, view and complete-forward boundary; baseline-pre/post geometric bracket",
            "delta_psnr_db_opt_minus_base": row["delta_psnr_db"],
            "delta_ssim_opt_minus_base": row["delta_ssim"],
        })
    return rows


def runtime_synthesis(path: Path) -> list[dict[str, object]]:
    _, native = read_csv(path)
    rows: list[dict[str, object]] = []
    for index, row in enumerate(native, start=2):
        evidence = row["evidence_type"]
        if evidence == "survey-reproduced":
            normalized_evidence = evidence
        elif evidence == "paper-reported":
            normalized_evidence = evidence
        else:
            normalized_evidence = "imported"
        rows.append({
            "schema_version": SCHEMA_VERSION,
            "record_id": f"runtime:{row['work']}:{row['condition_id']}",
            "work": row["work"],
            "evidence_type": normalized_evidence,
            "workload_type": row["workload_type"],
            "workload_counter": row["workload_counter"],
            "condition_id": row["condition_id"],
            "dataset": row["dataset"],
            "scene": row["scene"],
            "resolution": row["resolution"],
            "baseline": row["baseline"],
            "optimized": row["optimized"],
            "w_base": row["w_base"],
            "w_opt": row["w_opt"],
            "t_base": row["t_base"],
            "t_opt": row["t_opt"],
            "timing_unit": row["timing_unit"],
            "platform": row["platform"],
            "source_locator": row["source_locator"],
            "matched_boundary": row["matched_boundary"],
            "delta_psnr_db_opt_minus_base": row.get("delta_psnr_db_opt_minus_base", ""),
            "delta_ssim_opt_minus_base": row.get("delta_ssim_opt_minus_base", ""),
            "delta_lpips_opt_minus_base": row.get("delta_lpips_opt_minus_base", ""),
        })
    return rows


NORMALIZERS: dict[str, tuple[str, Callable[[Path], list[dict[str, object]]]]] = {
    "workload-3090": ("profile", workload_3090),
    "same-input-backends": ("profile", same_input_backends),
    "localgs-matched": ("matched", localgs_matched),
    "runtime-synthesis": ("matched", runtime_synthesis),
}


def normalize_file(kind: str, input_path: Path, output_path: Path,
                   timings_root: Path | None = None, kernels_path: Path | None = None) -> tuple[str, int]:
    schema, function = NORMALIZERS[kind]
    if timings_root is not None and kind != "workload-3090":
        raise ValueError("--timings-root applies only to workload-3090")
    if kernels_path is not None and kind != "same-input-backends":
        raise ValueError("--kernels applies only to same-input-backends")
    if kind == "workload-3090":
        rows = workload_3090(input_path, timings_root)
    elif kind == "same-input-backends":
        rows = same_input_backends(input_path, kernels_path)
    else:
        rows = function(input_path)
    write_csv(output_path, PROFILE_FIELDS if schema == "profile" else MATCHED_FIELDS, rows)
    return schema, len(rows)
