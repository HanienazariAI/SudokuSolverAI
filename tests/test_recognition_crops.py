import copy
import unittest

import cv2
import numpy as np

from src.recognition_crops import annotation_crops, quotas, rectify_gray42, select_subset


class RecognitionCropTests(unittest.TestCase):
    def test_identity_crop_preserves_exact_pixels_and_half_open_edges(self):
        source = np.arange(10000, dtype=np.uint8).reshape(100, 100)
        result = rectify_gray42(source, [[13, 17], [55, 17], [55, 59], [13, 59]])
        np.testing.assert_array_equal(result, source[17:59, 13:55])
        self.assertEqual(result.shape, (42, 42))

    def test_fractional_half_pixel_translation_matches_analytic_ramp(self):
        source = np.tile(np.arange(100, dtype=np.uint8), (100, 1))
        result = rectify_gray42(source, [[13.5, 17], [55.5, 17], [55.5, 59], [13.5, 59]])
        expected = np.tile(np.arange(14, 56, dtype=np.uint8), (42, 1))
        np.testing.assert_array_equal(result, expected)

    def test_projective_mapping_tracks_known_pixel_center_landmark(self):
        source = np.full((150, 150), 255, dtype=np.uint8)
        quad = np.array([[20, 30], [100, 25], [110, 115], [25, 110]], dtype=np.float32)
        # Independent destination-center to source-center mapping for a known target pixel.
        edge_map = cv2.getPerspectiveTransform(np.array([[0, 0], [42, 0], [42, 42], [0, 42]], np.float32), quad)
        target = np.array([20.5, 22.5, 1.])
        p = edge_map @ target
        p = p[:2] / p[2] - .5
        cv2.circle(source, tuple(np.rint(p).astype(int)), 3, 0, -1)
        result = rectify_gray42(source, quad)
        self.assertLess(int(result[22, 20]), 50)
        with self.assertRaises(ValueError):
            rectify_gray42(source, quad[::-1])

    def test_row_order_labels_and_annotation_only_metadata(self):
        gray = np.full((512, 512), 255, np.uint8)
        cells = []
        puzzle = ("0123456789" * 9)[:81]
        for i, digit in enumerate(puzzle):
            r, c = divmod(i, 9)
            x, y = 35 + c * 50, 35 + r * 50
            cells.append({"row": r + 1, "column": c + 1, "label": int(digit), "is_blank": digit == "0",
                          "inner_crop_quad_final_px": [[x, y], [x + 42, y], [x + 42, y + 42], [x, y + 42]]})
        a = {"split": "train", "puzzle": puzzle, "geometry": {"cells": cells},
             "renderer": {"crop_policy": {"version": "inner-cell-crop-v2", "inset_px": 4}}}
        x, y = annotation_crops(gray, a)
        self.assertEqual(x.shape, (81, 42, 42))
        self.assertEqual("".join(map(str, y)), puzzle)
        changed = copy.deepcopy(a)
        changed["solution"] = "9" * 81
        changed["font_id"] = "unavailable-to-classifier"
        np.testing.assert_array_equal(annotation_crops(gray, changed)[0], x)
        changed["split"] = "test"
        with self.assertRaises(ValueError):
            annotation_crops(gray, changed)
        changed = copy.deepcopy(a)
        changed["geometry"]["cells"][0]["label"] = 9
        with self.assertRaises(ValueError):
            annotation_crops(gray, changed)

    def test_selection_ignores_input_order_and_respects_fonts(self):
        from collections import Counter
        source, fonts = [], {}
        for split in ("train", "validation", "test"):
            for i in range(120):
                pid = f"{split}-{i}"
                source.append({"puzzle_id": pid, "split": split, "clue_count": str(30 + i % 7)})
                fonts[pid] = ("roboto", "liberation_serif", "dejavu_sans_mono")[i % 3]
        a = select_subset(source, fonts)
        self.assertEqual(a, select_subset(source[::-1], fonts))
        self.assertEqual(Counter(row["split"] for row in a), {"train": 64, "validation": 32})
        self.assertEqual(len({row["puzzle_id"] for row in a}), 96)
        self.assertEqual(quotas(Counter({"30": 4, "31": 3, "32": 3}), 4), {"30": 2, "31": 1, "32": 1})


if __name__ == "__main__":
    unittest.main()
