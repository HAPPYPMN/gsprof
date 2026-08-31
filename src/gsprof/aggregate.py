"""Matched-baseline aggregation with geometric means and quantile ranges."""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

from .schema import read_csv, write_csv


AGGREGATE_FIELDS = [
    "work", "evidence_type", "workload_type", "workload_counter", "baseline",
    "optimized", "platform", "n_conditions", "x_geomean", "x_q1", "x_q3",
    "x_min", "x_max", "y_geomean", "y_q1", "y_q3", "y_min", "y_max",
    "residual_geomean", "source_locator", "matched_boundary",
]


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def aggregate_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
    for row in rows:
        groups.setdefault(row["work"], []).append(row)
    output: list[dict[str, object]] = []
    for work, group in groups.items():
        x = [float(row["w_base"]) / float(row["w_opt"]) for row in group]
        y = [float(row["t_base"]) / float(row["t_opt"]) for row in group]
        residual = [speed / reduction for speed, reduction in zip(y, x)]
        first = group[0]
        output.append({
            "work": work,
            "evidence_type": first["evidence_type"],
            "workload_type": first["workload_type"],
            "workload_counter": first["workload_counter"],
            "baseline": first["baseline"],
            "optimized": first["optimized"],
            "platform": first["platform"],
            "n_conditions": len(group),
            "x_geomean": geomean(x), "x_q1": quantile(x, 0.25), "x_q3": quantile(x, 0.75),
            "x_min": min(x), "x_max": max(x),
            "y_geomean": geomean(y), "y_q1": quantile(y, 0.25), "y_q3": quantile(y, 0.75),
            "y_min": min(y), "y_max": max(y),
            "residual_geomean": geomean(residual),
            "source_locator": " | ".join(dict.fromkeys(row["source_locator"] for row in group)),
            "matched_boundary": first["matched_boundary"],
        })
    return output


def aggregate_file(input_path: Path, output_path: Path) -> int:
    _, rows = read_csv(input_path)
    output = aggregate_rows(rows)
    write_csv(output_path, AGGREGATE_FIELDS, output)
    return len(output)

