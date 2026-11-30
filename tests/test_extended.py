"""Regression checks for paper measurements and per-pose aggregation boundaries."""

import csv
import tempfile
import unittest
from pathlib import Path

from gsprof.extended import analyze
from gsprof.schema import read_csv
from gsprof.trajectory import grid

ROOT = Path(__file__).resolve().parents[1]


class ExtendedAnalysisTest(unittest.TestCase):
    def test_release_records(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            counts = analyze(ROOT / "paper/extended/records", output)
            self.assertEqual(counts["trajectory"], 40)
            self.assertEqual(counts["kernel_replays"], 120)
            self.assertEqual(counts["backend_quality"], 6)
            rows = read_csv(output / "trajectory.csv")[1]
            row = next(
                r
                for r in rows
                if (r["scene"], r["width"], r["mode"])
                == ("drjohnson", "800", "indexed")
            )
            self.assertEqual(round(float(row["p95_ms"]), 3), 8.034)
            self.assertEqual((row["misses"], row["passing_photos"]), ("4", "5"))
            layouts = read_csv(output / "sh3_layouts.csv")[1]
            shares = [float(r["sh_array_share_pct"]) for r in layouts]
            self.assertEqual(
                (round(min(shares), 1), round(max(shares), 1)), (48.4, 77.3)
            )
            self.assertEqual(counts["compgs"], 4)
            self.assertEqual(counts["near_plane"], 36)
            self.assertEqual(counts["archived_trajectory"], 56)

    def test_incomplete_and_duplicate_grids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "timing.csv"
            for rows in [[("0",)], [("0",), ("1",), ("1",)]]:
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["rep"])
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    grid(path, ("rep",), (range(2),))

    def test_invalid_budgets(self):
        for hz in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                analyze(Path("unused"), Path("unused"), hz)
