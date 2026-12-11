import csv
import json
import random
import unittest
from pathlib import Path

import numpy as np

from src.render_augmentations import _sample_parameters
from src.validate_synthetic_dataset import validate_dataset


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data/synthetic/stage4d-benchmark-clean"


class ValidationTestDeterminismTests(unittest.TestCase):
    def test_validation_and_test_parameters_ignore_order_and_global_rng(self):
        with (ROOT / "metadata/manifests/sudoku-2000-selection.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))
        val_id = next(row["puzzle_id"] for row in rows if row["split"] == "validation")
        test_id = next(row["puzzle_id"] for row in rows if row["split"] == "test")
        keys = [
            (val_id, "v01_rotation", 0), (test_id, "v02_perspective", 4),
            (val_id, "v05_composite", 2), (test_id, "v04_quality", 1),
        ]
        encode = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"))
        expected = {key: encode(_sample_parameters(*key)) for key in keys}

        random.seed(987654)
        np.random.seed(123456)
        for _ in range(500):
            random.random()
        np.random.standard_normal(1000)
        actual = {key: encode(_sample_parameters(*key)) for key in reversed(keys)}
        self.assertEqual(actual, expected)

    def test_benchmark_smoke_checks_all_saved_pairs(self):
        self.assertTrue(BENCHMARK.is_dir(), "Run the documented 18-image benchmark first")
        result = validate_dataset(BENCHMARK, smoke=True, report_dir=BENCHMARK / "qa-test")
        self.assertEqual(result["status"], "PASS", result["errors"][:10])
        self.assertEqual(result["counts"]["images_verified"], 18)
        self.assertEqual(result["counts"]["annotations_verified"], 18)
        self.assertEqual(result["counts"]["duplicate_image_hash_groups"], 0)
        self.assertTrue((BENCHMARK / "qa-test/contact-sheet.png").is_file())


if __name__ == "__main__":
    unittest.main()
