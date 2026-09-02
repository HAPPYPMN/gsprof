from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gsprof.aggregate import aggregate_file
from gsprof.schema import MATCHED_FIELDS, PROFILE_FIELDS, SCHEMA_VERSION, validate_file, write_csv


class SchemaTests(unittest.TestCase):
    def test_profile_schema_uses_four_canonical_stages(self) -> None:
        for field in (
            "projection_ms", "sorting_ms", "blending_ms", "backward_ms",
            "projection_p95_ms", "sorting_p95_ms", "blending_p95_ms",
            "backward_p95_ms",
        ):
            self.assertIn(field, PROFILE_FIELDS)
        for field in ("preprocess_ms", "association_ms", "sort_ms", "raster_ms"):
            self.assertNotIn(field, PROFILE_FIELDS)

    def test_profile_accepts_missing_optional_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.csv"
            write_csv(path, PROFILE_FIELDS, [{
                "schema_version": SCHEMA_VERSION,
                "record_id": "m:s:v0",
                "method": "method",
                "evidence_type": "survey-reproduced",
                "dataset": "dataset",
                "scene": "scene",
                "view_id": 0,
                "condition_id": "condition",
                "resolution": "800x600",
                "platform": "test platform",
                "source_commit": "abc",
                "timing_scope": "complete forward",
                "e2e_ms": 2.0,
                "source_locator": "test fixture",
            }])
            report = validate_file(path, "profile")
            self.assertTrue(report.ok, report.errors)
            self.assertEqual(report.rows, 1)

    def test_matched_rejects_zero_work(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matched.csv"
            write_csv(path, MATCHED_FIELDS, [{
                "schema_version": SCHEMA_VERSION,
                "record_id": "work:c0",
                "work": "work",
                "evidence_type": "paper-reported",
                "workload_type": "Projection association generation and Sorting list work",
                "workload_counter": "N_pair",
                "condition_id": "c0",
                "dataset": "dataset",
                "scene": "scene",
                "resolution": "800x600",
                "baseline": "base",
                "optimized": "opt",
                "w_base": 0,
                "w_opt": 1,
                "t_base": 2,
                "t_opt": 1,
                "timing_unit": "ms",
                "platform": "platform",
                "source_locator": "fixture",
                "matched_boundary": "same input and timing scope",
            }])
            report = validate_file(path, "matched")
            self.assertFalse(report.ok)
            self.assertTrue(any("w_base must be positive" in error for error in report.errors))

    def test_aggregate_uses_geometric_mean(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "matched.csv"
            output_path = Path(directory) / "aggregate.csv"
            rows = []
            for index, (w_base, t_base) in enumerate(((2, 8), (8, 2))):
                rows.append({
                    "schema_version": SCHEMA_VERSION,
                    "record_id": f"work:c{index}", "work": "work",
                    "evidence_type": "survey-reproduced",
                    "workload_type": "Projection association generation and Sorting list work", "workload_counter": "N_pair",
                    "condition_id": f"c{index}", "dataset": "dataset", "scene": "scene",
                    "resolution": "800x600", "baseline": "base", "optimized": "opt",
                    "w_base": w_base, "w_opt": 1, "t_base": t_base, "t_opt": 1,
                    "timing_unit": "ms", "platform": "platform", "source_locator": "fixture",
                    "matched_boundary": "same input and timing scope",
                })
            write_csv(input_path, MATCHED_FIELDS, rows)
            self.assertEqual(aggregate_file(input_path, output_path), 1)
            import csv
            with output_path.open("r", encoding="utf-8", newline="") as stream:
                result = next(csv.DictReader(stream))
            self.assertAlmostEqual(float(result["x_geomean"]), 4.0)
            self.assertAlmostEqual(float(result["y_geomean"]), 4.0)
            self.assertAlmostEqual(float(result["residual_geomean"]), 1.0)


if __name__ == "__main__":
    unittest.main()
