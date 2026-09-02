from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from gsprof.adapter import write_profile_bundle


class AdapterTests(unittest.TestCase):
    def test_bundle_records_hash_and_canonical_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            manifest = write_profile_bundle(output, {"backend": "fixture"}, [{
                "record_id": "fixture:scene:view0",
                "method": "fixture",
                "evidence_type": "survey-reproduced",
                "dataset": "fixture",
                "scene": "scene",
                "condition_id": "condition",
                "timing_scope": "Forward",
                "projection_ms": 0.2,
                "source_locator": "fixture",
            }])
            saved = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)
            self.assertEqual(saved["record_count"], 1)
            self.assertEqual(len(saved["profile_records_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
