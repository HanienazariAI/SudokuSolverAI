import tempfile
import unittest
from pathlib import Path

from src.generate_synthetic_dataset import (
    atomic_write,
    choose_benchmark_rows,
    contains_expected,
    load_inputs,
)


class FullGenerationReadinessTests(unittest.TestCase):
    def test_approved_sources_and_full_schedule_are_pinned(self):
        rows, assignments, parameters, config = load_inputs()
        self.assertEqual(len(rows), 2000)
        self.assertEqual(len(assignments), 2000)
        self.assertEqual(len(parameters), 40000)
        self.assertEqual(config["crop_policy_version"], "inner-cell-crop-v2")
        self.assertEqual(config["crop_inset_px"], 4)

    def test_benchmark_selection_covers_each_font_once(self):
        rows, assignments, _, _ = load_inputs()
        chosen = choose_benchmark_rows(rows, assignments)
        self.assertEqual(len(chosen), 3)
        self.assertEqual({assignments[r["puzzle_id"]].font_id for r in chosen},
                         {"roboto", "liberation_serif", "dejavu_sans_mono"})
        self.assertTrue(all(r["split"] == "train" for r in chosen))

    def test_immutable_fields_allow_renderer_metadata_additions(self):
        expected = {"sample": {"angle": 1.25}, "seed": "0123456789abcdef"}
        actual = {"sample": {"angle": 1.25, "operation_order": ["rotation"]},
                  "seed": "0123456789abcdef"}
        self.assertTrue(contains_expected(actual, expected))
        self.assertFalse(contains_expected(actual, {"sample": {"angle": 1.5}}))

    def test_atomic_write_replaces_complete_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            atomic_write(path, b"first")
            atomic_write(path, b"second")
            self.assertEqual(path.read_bytes(), b"second")
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
