from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from gsprof.normalize import same_input_backends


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


if __name__ == "__main__":
    unittest.main()

