"""Small writer used by backend-specific capture adapters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

from .schema import PROFILE_FIELDS, SCHEMA_VERSION, validate_file, write_csv


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_profile_bundle(
    output_dir: Path,
    manifest: Mapping[str, object],
    records: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Write a minimal immutable adapter bundle and validate its records."""
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in records:
        normalized = dict(row)
        normalized.setdefault("schema_version", SCHEMA_VERSION)
        rows.append(normalized)
    records_path = output_dir / "profile_records.csv"
    write_csv(records_path, PROFILE_FIELDS, rows)
    report = validate_file(records_path, "profile")
    if not report.ok:
        raise ValueError("invalid profile bundle: " + "; ".join(report.errors))
    frozen_manifest = dict(manifest)
    frozen_manifest.update({
        "schema_version": SCHEMA_VERSION,
        "profile_records": records_path.name,
        "profile_records_sha256": sha256_file(records_path),
        "record_count": report.rows,
    })
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(frozen_manifest, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    return frozen_manifest

