"""Regression checks for the manuscript's matched route and decoding protocols."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from gsprof.paper import rebuild


class PaperMeasurements(unittest.TestCase):
    def test_rebuild_from_published_records(self):
        bundle = Path(__file__).resolve().parents[1] / "paper"
        with tempfile.TemporaryDirectory() as target:
            out = Path(target)
            counts = rebuild(bundle, out)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(counts["five_mode_routes"], 120)
            self.assertEqual(counts["sh_anchors"], 40)
            self.assertEqual(summary["strict_route_reversals"], 1)
            self.assertEqual(summary["fewer_pairs_but_slower"], 28)
            self.assertAlmostEqual(
                summary["dram_vs_materialized_median_pct"], 17.92858446
            )
            with (out / "heldout_quality.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            passing = [
                sum(
                    int(r["passed"])
                    for r in rows
                    if r["mode"] == "clip" and r["width"] == w
                )
                for w in ("800", "1920")
            ]
            self.assertEqual(passing, [93, 107])
            with (out / "compgs_full.csv").open(newline="") as stream:
                codec = {(r["codebook"], r["width"]): r for r in csv.DictReader(stream)}
            self.assertEqual(len(codec), 4)
            self.assertEqual(int(codec["4k", "800"]["views"]), 251)
            self.assertAlmostEqual(
                float(codec["4k", "1920"]["increment_p50_ms"]), 3.40633583, places=6
            )
            self.assertTrue(
                all(float(r["max_pixel_difference"]) == 0 for r in codec.values())
            )
