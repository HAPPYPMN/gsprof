"""Inventory validation for profiling pipelines and frozen artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def _paths(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def inspect_catalog(catalog_path: Path, repo_root: Path) -> dict[str, object]:
    with catalog_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    results = []
    for row in rows:
        checked = []
        for field in ("primary_artifact", "entrypoint"):
            for relative in _paths(row.get(field, "")):
                path = repo_root / relative
                checked.append({"field": field, "path": relative, "exists": path.exists()})
        results.append({
            "pipeline_id": row["pipeline_id"],
            "stage": row["stage"],
            "evidence_type": row["evidence_type"],
            "status": row["status"],
            "all_paths_exist": all(item["exists"] for item in checked),
            "paths": checked,
        })
    return {
        "catalog": str(catalog_path),
        "repo_root": str(repo_root),
        "pipelines": len(results),
        "ready": sum(item["status"] == "ready" for item in results),
        "all_paths_exist": all(item["all_paths_exist"] for item in results),
        "items": results,
    }


def write_catalog_report(report: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")

