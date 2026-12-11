import hashlib
import tempfile
import unittest
from pathlib import Path

from src.font_assignment import (
    EXPECTED_COUNTS,
    FONT_ORDER,
    assign_fonts,
    canonical_json_bytes,
    font_assignment_digest,
    load_selection_manifest,
    validate_assignments,
    write_assignment_manifest,
)


ROOT = Path(__file__).resolve().parents[1]


class FontAssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_selection_manifest(ROOT / "metadata" / "manifests" / "sudoku-2000-selection.csv")

    def test_canonical_record_bytes_and_known_hash(self):
        record = {
            "font_assignment_seed": 20261111,
            "font_assignment_version": "font-assignment-v2",
            "namespace": "font-assignment-v1",
            "puzzle_id": "0" * 64,
            "schema_name": "sudoku-font-assignment",
            "schema_version": 1,
        }
        encoded = canonical_json_bytes(record)
        self.assertEqual(encoded.decode("utf-8"),
                         '{"font_assignment_seed":20261111,"font_assignment_version":"font-assignment-v2","namespace":"font-assignment-v1","puzzle_id":"' + "0" * 64 + '","schema_name":"sudoku-font-assignment","schema_version":1}')
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), font_assignment_digest("0" * 64))
        self.assertEqual(font_assignment_digest("0" * 64),
                         "32c59309a04e19178a8ee0d6b81b786e64fdfc2a7b68e324a9b258e6693f3cd1")

    def test_full_assignment_quotas_unique_ids_and_stable_replay(self):
        first = assign_fonts(self.rows)
        second = assign_fonts(self.rows)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2000)
        self.assertEqual(len({item.puzzle_id for item in first}), 2000)
        counts = validate_assignments(first)
        self.assertEqual(counts, EXPECTED_COUNTS)
        by_split = {split: [item for item in first if item.split == split] for split in EXPECTED_COUNTS}
        for split, assignments in by_split.items():
            ordered = sorted(assignments, key=lambda item: item.rank)
            self.assertEqual([item.font_id for item in ordered],
                             [FONT_ORDER[index % 3] for index in range(len(ordered))])

    def test_duplicate_and_unknown_split_fail_closed(self):
        two = [dict(self.rows[0]), dict(self.rows[1])]
        two[1]["puzzle_id"] = two[0]["puzzle_id"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            assign_fonts(two)
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            assign_fonts([{**self.rows[0], "split": "holdout"}])

    def test_assignment_manifest_is_byte_reproducible(self):
        assignments = assign_fonts(self.rows)
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first.csv", Path(tmp) / "second.csv"
            write_assignment_manifest(assignments, first)
            write_assignment_manifest(assignments, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with first.open(encoding="utf-8") as stream:
                self.assertEqual(sum(1 for _ in stream) - 1, 2000)


if __name__ == "__main__":
    unittest.main()
