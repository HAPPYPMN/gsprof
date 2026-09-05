"""Canonical CSV schemas and deterministic validation."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


SCHEMA_VERSION = "3.0"
MISSING_TOKENS = {"", "unavailable", "n/a", "na", "none", "null", "-"}
EVIDENCE_TYPES = {"survey-reproduced", "paper-reported", "imported"}

PROFILE_FIELDS = [
    "schema_version", "record_id", "method", "evidence_type", "dataset",
    "scene", "view_id", "condition_id", "resolution", "platform",
    "source_commit", "checkpoint", "tile_width", "tile_height",
    "timing_scope", "stage_timing_scope", "warmup_count", "repeat_count",
    "model_file_bytes", "n_resident", "n_frustum", "n_nearpass",
    "n_active", "n_pair", "n_candidate", "n_eval", "n_blend",
    "tile_count", "nonempty_tile_count", "tile_list_p50", "tile_list_p95",
    "tile_list_max", "projection_ms", "sorting_ms", "blending_ms",
    "backward_ms", "e2e_ms", "projection_p95_ms", "sorting_p95_ms",
    "blending_p95_ms", "backward_p95_ms", "e2e_p95_ms", "ncu_kernel_sum_ms",
    "kernel_count", "dram_read_bytes", "dram_write_bytes", "dram_total_bytes",
    "l2_bytes", "peak_allocated_bytes", "peak_reserved_bytes", "psnr",
    "ssim", "lpips", "source_locator", "notes",
    "update_ms", "update_p95_ms", "sort_kernel_ms", "sort_kernel_p95_ms",
    "sorting_component_medians_sum_ms", "timing_aggregation", "raw_timing_source",
    "ncu_projection_ms", "ncu_sorting_ms", "ncu_blending_ms",
    "ncu_projection_sorting_joint_ms", "ncu_unassigned_ms", "ncu_sort_kernel_ms",
]

MATCHED_FIELDS = [
    "schema_version", "record_id", "work", "evidence_type", "workload_type",
    "workload_counter", "condition_id", "dataset", "scene", "resolution",
    "baseline", "optimized", "w_base", "w_opt", "t_base", "t_opt",
    "timing_unit", "platform", "source_locator", "matched_boundary",
    "delta_psnr_db_opt_minus_base", "delta_ssim_opt_minus_base",
    "delta_lpips_opt_minus_base",
]

PROFILE_NUMERIC_FIELDS = {
    "checkpoint", "tile_width", "tile_height", "warmup_count", "repeat_count",
    "model_file_bytes", "n_resident", "n_frustum", "n_nearpass", "n_active",
    "n_pair", "n_candidate", "n_eval", "n_blend", "tile_count",
    "nonempty_tile_count", "tile_list_p50", "tile_list_p95", "tile_list_max",
    "projection_ms", "sorting_ms", "blending_ms", "backward_ms", "e2e_ms",
    "projection_p95_ms", "sorting_p95_ms", "blending_p95_ms",
    "backward_p95_ms", "e2e_p95_ms", "ncu_kernel_sum_ms", "kernel_count",
    "dram_read_bytes", "dram_write_bytes", "dram_total_bytes", "l2_bytes",
    "peak_allocated_bytes", "peak_reserved_bytes", "psnr", "ssim", "lpips",
    "update_ms", "update_p95_ms", "sort_kernel_ms", "sort_kernel_p95_ms",
    "sorting_component_medians_sum_ms", "ncu_projection_ms", "ncu_sorting_ms",
    "ncu_blending_ms", "ncu_projection_sorting_joint_ms", "ncu_unassigned_ms",
    "ncu_sort_kernel_ms",
}
PROFILE_MEASUREMENT_FIELDS = PROFILE_NUMERIC_FIELDS - {
    "checkpoint", "tile_width", "tile_height", "warmup_count", "repeat_count",
}
MATCHED_POSITIVE_FIELDS = {"w_base", "w_opt", "t_base", "t_opt"}
MATCHED_NUMERIC_FIELDS = MATCHED_POSITIVE_FIELDS | {
    "delta_psnr_db_opt_minus_base", "delta_ssim_opt_minus_base",
    "delta_lpips_opt_minus_base",
}


@dataclass(frozen=True)
class ValidationReport:
    schema: str
    rows: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _is_missing(value: object) -> bool:
    return value is None or str(value).strip().lower() in MISSING_TOKENS


def _number(value: object) -> float:
    number = float(str(value).strip())
    if not math.isfinite(number):
        raise ValueError("not finite")
    return number


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            return [], []
        return list(reader.fieldnames), list(reader)


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def detect_schema(fieldnames: Iterable[str]) -> str:
    fields = set(fieldnames)
    if {"record_id", "method", "timing_scope", "source_locator"} <= fields:
        return "profile"
    if {"record_id", "work", "w_base", "w_opt", "t_base", "t_opt"} <= fields:
        return "matched"
    raise ValueError("unable to detect schema; normalize the native file first")


def validate_rows(rows: list[dict[str, str]], fieldnames: list[str], schema: str) -> ValidationReport:
    if schema == "auto":
        try:
            schema = detect_schema(fieldnames)
        except ValueError as exc:
            return ValidationReport("unknown", len(rows), (str(exc),), ())
    expected = PROFILE_FIELDS if schema == "profile" else MATCHED_FIELDS
    missing_columns = [field for field in expected if field not in fieldnames]
    errors = [f"missing column: {field}" for field in missing_columns]
    warnings: list[str] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=2):
        record_id = row.get("record_id", "").strip()
        if not record_id:
            errors.append(f"row {index}: empty record_id")
        elif record_id in seen:
            errors.append(f"row {index}: duplicate record_id {record_id!r}")
        seen.add(record_id)
        if row.get("schema_version", "") != SCHEMA_VERSION:
            errors.append(f"row {index}: schema_version must be {SCHEMA_VERSION}")
        evidence_type = row.get("evidence_type", "").strip()
        if evidence_type not in EVIDENCE_TYPES:
            errors.append(f"row {index}: unsupported evidence_type {evidence_type!r}")
        if not row.get("source_locator", "").strip():
            errors.append(f"row {index}: source_locator is required")

        numeric_fields = PROFILE_NUMERIC_FIELDS if schema == "profile" else MATCHED_NUMERIC_FIELDS
        for field in numeric_fields:
            value = row.get(field, "")
            if _is_missing(value):
                continue
            try:
                number = _number(value)
            except ValueError:
                errors.append(f"row {index}: {field} is not a finite number")
                continue
            if schema == "profile" and field not in {"psnr", "ssim", "lpips"} and number < 0:
                errors.append(f"row {index}: {field} must be non-negative")
            if schema == "matched" and field in MATCHED_POSITIVE_FIELDS and number <= 0:
                errors.append(f"row {index}: {field} must be positive")

        if schema == "profile":
            for field in ("method", "dataset", "scene", "condition_id"):
                if not row.get(field, "").strip():
                    errors.append(f"row {index}: {field} is required")
            measurements = [row.get(field, "") for field in PROFILE_MEASUREMENT_FIELDS]
            if all(_is_missing(value) for value in measurements):
                errors.append(f"row {index}: no profiling measurement is available")
            if not row.get("timing_scope", "").strip():
                warnings.append(f"row {index}: timing_scope is empty")
        else:
            required_text = (
                "work", "workload_type", "workload_counter", "condition_id",
                "baseline", "optimized", "matched_boundary",
            )
            for field in required_text:
                if not row.get(field, "").strip():
                    errors.append(f"row {index}: {field} is required")
            for field in MATCHED_POSITIVE_FIELDS:
                if _is_missing(row.get(field, "")):
                    errors.append(f"row {index}: {field} is required")

    return ValidationReport(schema, len(rows), tuple(errors), tuple(warnings))


def validate_file(path: Path, schema: str = "auto") -> ValidationReport:
    fieldnames, rows = read_csv(path)
    if not fieldnames:
        return ValidationReport(schema, 0, ("CSV has no header",), ())
    return validate_rows(rows, fieldnames, schema)
