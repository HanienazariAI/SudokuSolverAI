import copy
import unittest

import numpy as np

from src.crop_policy import (
    CROP_SIZE_PX,
    canonical_crop_quad,
    derive_annotation_crop_metadata,
    extract_masked_crop,
)
from src.geometry import transform_edge_points
from src.render_clean import render_clean


class CropPolicyTests(unittest.TestCase):
    def test_canonical_4px_crop_is_42px_half_open(self):
        quad = canonical_crop_quad(1, 1)
        self.assertEqual(quad, [[35.0, 35.0], [77.0, 35.0], [77.0, 77.0], [35.0, 77.0]])
        self.assertEqual(CROP_SIZE_PX, 42)
        self.assertEqual(quad[1][0] - quad[0][0], 42)
        with self.assertRaises(ValueError):
            canonical_crop_quad(0, 1)

    def test_derived_crop_is_transformed_and_does_not_mutate_historical_annotation(self):
        puzzle = "000040810702080690001750002000506700000900041010400080056000200080067300920000000"
        annotation = render_clean(
            puzzle_id="73971891654dc53a5e5caa56519f104871b4df365f4e1e366a366fbb785dbecd",
            puzzle=puzzle, split="train", font_id="roboto"
        )[1]
        # Model the historical 3 px metadata in a copy; derivation must leave it untouched.
        for cell in annotation["geometry"]["cells"]:
            row, col = cell["row"] - 1, cell["column"] - 1
            x0, y0 = 31 + 50 * col, 31 + 50 * row
            cell["inner_crop_quad_final_px"] = [
                [x0 + 3, y0 + 3], [x0 + 47, y0 + 3],
                [x0 + 47, y0 + 47], [x0 + 3, y0 + 47],
            ]
            cell["inner_crop_bounds_final_px"] = {
                "x_min_inclusive": x0 + 3, "y_min_inclusive": y0 + 3,
                "x_max_exclusive": x0 + 47, "y_max_exclusive": y0 + 47,
            }
        original = copy.deepcopy(annotation)
        derived = derive_annotation_crop_metadata(annotation)
        self.assertEqual(annotation, original)
        self.assertEqual(derived["inset_px"], 4)
        self.assertEqual(len(derived["cells"]), 81)
        self.assertEqual(derived["cells"][0]["crop_quad_final_px"], canonical_crop_quad(1, 1))
        self.assertEqual(derived["cells"][0]["crop_bounds_final_px"]["x_max_exclusive"] -
                         derived["cells"][0]["crop_bounds_final_px"]["x_min_inclusive"], 42)
        for cell, crop in zip(annotation["geometry"]["cells"], derived["cells"]):
            if cell["is_blank"]:
                continue
            box = cell["digit_ink_bbox_final_px"]
            bounds = crop["crop_bounds_final_px"]
            self.assertGreaterEqual(box["x_min_inclusive"], bounds["x_min_inclusive"])
            self.assertGreaterEqual(box["y_min_inclusive"], bounds["y_min_inclusive"])
            self.assertLessEqual(box["x_max_exclusive"], bounds["x_max_exclusive"])
            self.assertLessEqual(box["y_max_exclusive"], bounds["y_max_exclusive"])

    def test_derived_crop_follows_recorded_homography(self):
        puzzle = "000040810702080690001750002000506700000900041010400080056000200080067300920000000"
        annotation = render_clean(
            puzzle_id="73971891654dc53a5e5caa56519f104871b4df365f4e1e366a366fbb785dbecd",
            puzzle=puzzle, split="train", font_id="roboto"
        )[1]
        H = np.array([[1.0, 0.02, 1.5], [-0.01, 1.0, 2.0], [0.00001, -0.00002, 1.0]])
        cells = annotation["geometry"]["cells"]
        for cell in cells:
            cell["cell_quad_final_px"] = transform_edge_points(H, cell["cell_quad_final_px"]).tolist()
        annotation["geometry"]["source_to_final_edge_matrix"] = H.tolist()
        derived = derive_annotation_crop_metadata(annotation)
        expected = transform_edge_points(H, canonical_crop_quad(1, 1))
        np.testing.assert_allclose(derived["cells"][0]["crop_quad_final_px"], expected, rtol=0, atol=1e-10)

    def test_masked_extraction_respects_bounds_and_pixel_mask(self):
        image = np.full((64, 64, 3), 255, dtype=np.uint8)
        crop = {
            "crop_quad_final_px": [[12, 12], [28, 12], [28, 28], [12, 28]],
            "crop_bounds_final_px": {
                "x_min_inclusive": 10, "y_min_inclusive": 10,
                "x_max_exclusive": 30, "y_max_exclusive": 30,
            },
        }
        roi, mask = extract_masked_crop(image, crop)
        self.assertEqual(roi.shape, (20, 20, 3))
        self.assertTrue(mask.any())
        self.assertLess(mask.sum(), mask.size)
        with self.assertRaises(ValueError):
            extract_masked_crop(image[:, :, 0], crop)


if __name__ == "__main__":
    unittest.main()
