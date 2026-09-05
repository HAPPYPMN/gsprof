from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from gsprof.normalize import same_input_backends, workload_3090


class NormalizerTests(unittest.TestCase):
    def test_same_input_keeps_unavailable_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.csv"
            fields = [
                "backend", "view", "n_active", "n_pair", "forward_ms",
                "preprocess_binning_ms", "sorting_ms", "rasterization_ms",
                "dram_read_bytes", "dram_write_bytes", "dram_total_bytes",
                "l2_bytes", "peak_allocated_bytes", "peak_reserved_bytes",
                "psnr", "ssim", "lpips",
            ]
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "backend": "backend", "view": 0, "n_active": 10,
                    "n_pair": "unavailable", "forward_ms": 1.5,
                    "preprocess_binning_ms": 0.2, "sorting_ms": 0.1,
                    "rasterization_ms": 1.0, "dram_read_bytes": 100,
                    "dram_write_bytes": 50, "dram_total_bytes": 150,
                    "l2_bytes": 200, "peak_allocated_bytes": 300,
                    "peak_reserved_bytes": 400, "psnr": 30, "ssim": 0.9,
                    "lpips": 0.1,
                })
            rows = same_input_backends(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["n_pair"], "")
            self.assertEqual(rows[0]["dram_total_bytes"], "150")
            self.assertEqual(rows[0]["projection_ms"], "")
            self.assertEqual(rows[0]["sorting_ms"], "")
            self.assertEqual(rows[0]["blending_ms"], "")
            self.assertEqual(rows[0]["backward_ms"], "")

    def test_workload_maps_native_operations_to_canonical_stages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.csv"
            row = {
                "run_id": "run", "view_id": 0, "scene": "scene",
                "width": 800, "height": 600, "preprocess_ms_median": 1.0,
                "pair_scan_ms_median": 2.0, "pair_materialize_ms_median": 3.0,
                "sort_ms_median": 4.0, "range_ms_median": 5.0,
                "raster_ms_median": 6.0, "e2e_gpu_ms_median": 21.0,
            }
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            rows = workload_3090(path)
            self.assertEqual(rows[0]["projection_ms"], "1.0")
            self.assertEqual(rows[0]["sorting_ms"], "")
            self.assertEqual(rows[0]["sorting_component_medians_sum_ms"], "14.0")
            self.assertEqual(rows[0]["sort_kernel_ms"], "4.0")
            self.assertEqual(rows[0]["blending_ms"], "6.0")
            self.assertEqual(rows[0]["backward_ms"], "")


if __name__ == "__main__":
    unittest.main()
