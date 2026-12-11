import unittest
from dataclasses import replace

import numpy as np

from src.font_assignment import assign_fonts, load_selection_manifest
from src.prepare_stage4c_parameters import (
    PARAMETER_VARIANTS,
    RETRY_LIMIT,
    SOURCE_MANIFEST,
    base_geometry,
    build_records,
    geometry_preflight,
)
from src.render_augmentations import _sample_parameters, _validate_geometry


class Stage4CPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_selection_manifest(SOURCE_MANIFEST)
        cls.assignments = assign_fonts(cls.rows)
        cls.assignment_by_id = {item.puzzle_id: item for item in cls.assignments}
        cls.train_row = next(row for row in cls.rows if row["split"] == "train")

    def test_parameter_attempts_are_deterministic_and_train_only(self):
        first = build_records([self.train_row], self.assignment_by_id)
        second = build_records([self.train_row], self.assignment_by_id)
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(PARAMETER_VARIANTS) * RETRY_LIMIT)
        self.assertTrue(all(row["split"] == "train" for row in first))
        self.assertTrue(all(not row["rendered_or_pixel_qc"] for row in first))
        self.assertTrue(all(row["geometry_preflight"]["status"] == "pass" for row in first))
        self.assertEqual(
            {(row["variant_id"], row["attempt_index"]) for row in first},
            {(variant, attempt) for variant in PARAMETER_VARIANTS for attempt in range(RETRY_LIMIT)},
        )

    def test_validation_split_is_not_included(self):
        validation_row = next(row for row in self.rows if row["split"] == "validation")
        self.assertEqual(build_records([validation_row], self.assignment_by_id), [])

    def test_parameter_values_do_not_depend_on_font_assignment(self):
        original = build_records([self.train_row], self.assignment_by_id)
        changed = dict(self.assignment_by_id)
        assignment = changed[self.train_row["puzzle_id"]]
        alternate_font = next(font for font in ("roboto", "liberation_serif", "dejavu_sans_mono") if font != assignment.font_id)
        changed[assignment.puzzle_id] = replace(assignment, font_id=alternate_font)
        reassigned = build_records([self.train_row], changed)
        self.assertEqual([r["parameters"] for r in original], [r["parameters"] for r in reassigned])
        self.assertEqual([r["parameter_seeds_u64_hex"] for r in original], [r["parameter_seeds_u64_hex"] for r in reassigned])

    def test_base_geometry_preflight_passes(self):
        reason = geometry_preflight(np.eye(3), base_geometry(), None)
        self.assertIsNone(reason)

    def test_vectorized_preflight_matches_renderer_validator_for_all_attempts(self):
        geometry = base_geometry()
        puzzle_id = self.train_row["puzzle_id"]
        for variant in PARAMETER_VARIANTS:
            for attempt in range(RETRY_LIMIT):
                parameters, _ = _sample_parameters(puzzle_id, variant, attempt)
                matrix = np.asarray(parameters["source_to_final_edge_matrix"], dtype=np.float64)
                perspective = parameters.get("perspective")
                self.assertEqual(
                    geometry_preflight(matrix, geometry, perspective),
                    _validate_geometry(matrix, geometry, perspective),
                    (variant, attempt),
                )


if __name__ == "__main__":
    unittest.main()
