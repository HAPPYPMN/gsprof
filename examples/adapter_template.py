"""Minimal example: write already-measured values as a GSProf bundle.

Replace the example values with measurements collected by the backend itself.
This template deliberately contains no CUDA or repository imports.
"""

from pathlib import Path

from gsprof.adapter import write_profile_bundle


manifest = {
    "backend": "example-backend",
    "repository": "https://example.invalid/replace-me",
    "commit": "replace-with-full-commit",
    "command": "replace-with-exact-command",
    "counter_semantics": {"n_pair": "materialized Gaussian--tile records"},
    "unavailable": ["n_eval", "dram_total_bytes"],
}

records = [{
    "record_id": "example-backend:scene:view0",
    "method": "example-backend",
    "evidence_type": "survey-reproduced",
    "dataset": "replace-me",
    "scene": "replace-me",
    "view_id": 0,
    "condition_id": "replace-me",
    "resolution": "800x600",
    "platform": "replace-with-device-and-software-stack",
    "source_commit": "replace-with-full-commit",
    "timing_scope": "complete forward CUDA event; resident tensors",
    "warmup_count": 5,
    "repeat_count": 30,
    "n_pair": 1,
    "e2e_ms": 1.0,
    "source_locator": "manifest.json + native raw log",
    "notes": "Template values are placeholders and are not research data.",
}]

write_profile_bundle(Path("example-output"), manifest, records)

