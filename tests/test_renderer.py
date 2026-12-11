import hashlib
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.render_clean import (
    BOARD_MAX,
    BOARD_MIN,
    FONT_SPECS,
    SCHEMA_NAME,
    SCHEMA_VERSION,
    _encode_png,
    CROP_POLICY_VERSION,
    INNER_CROP_INSET,
    render_clean,
)


PUZZLE_ID = "73971891654dc53a5e5caa56519f104871b4df365f4e1e366a366fbb785dbecd"
PUZZLE = "000040810702080690001750002000506700000900041010400080056000200080067300920000000"


class CleanRendererTests(unittest.TestCase):
    def render(self, puzzle=PUZZLE, font_id="roboto"):
        return render_clean(
            puzzle_id=PUZZLE_ID,
            puzzle=puzzle,
            split="train",
            font_id=font_id,
        )

    def test_dimensions_mode_and_png_hash(self):
        image, annotation = self.render()
        self.assertEqual(image.size, (512, 512))
        self.assertEqual(image.mode, "RGB")
        encoded = _encode_png(image)
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), annotation["image"]["sha256"])
        self.assertTrue(encoded.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_board_grid_cell_and_label_geometry(self):
        image, annotation = self.render()
        geometry = annotation["geometry"]
        self.assertEqual(geometry["board_quad_final_px"], [[31.0,31.0],[481.0,31.0],[481.0,481.0],[31.0,481.0]])
        intersections = geometry["grid_intersections_final_px"]
        self.assertEqual(len(intersections), 10)
        self.assertTrue(all(len(row) == 10 for row in intersections))
        self.assertEqual(intersections[0][0], [31.0, 31.0])
        self.assertEqual(intersections[9][9], [481.0, 481.0])
        cells = geometry["cells"]
        self.assertEqual(len(cells), 81)
        self.assertEqual([(cell["row"],cell["column"]) for cell in cells], [(r,c) for r in range(1,10) for c in range(1,10)])
        self.assertEqual("".join(str(cell["label"]) for cell in cells), PUZZLE)
        self.assertEqual(annotation["schema_name"], SCHEMA_NAME)
        self.assertEqual(annotation["schema_version"], SCHEMA_VERSION)
        self.assertEqual(annotation["variant_id"], "v00_clean")
        self.assertNotIn("solution", annotation)
        self.assertEqual(image.size, tuple(geometry["canvas_dimensions_px"]))

    def test_cell_centers_polygons_and_half_open_crops(self):
        _, annotation = self.render()
        self.assertEqual(INNER_CROP_INSET, 4)
        self.assertEqual(annotation["renderer"]["crop_policy"]["version"], CROP_POLICY_VERSION)
        self.assertEqual(annotation["renderer"]["crop_policy"]["inset_px"], 4)
        self.assertEqual(annotation["renderer"]["crop_policy"]["base_crop_dimensions_px"], [42, 42])
        for index, cell in enumerate(annotation["geometry"]["cells"]):
            row, col = divmod(index, 9)
            x0, y0 = 31 + 50 * col, 31 + 50 * row
            x1, y1 = x0 + 50, y0 + 50
            self.assertEqual(cell["cell_center_final_px"], [x0 + 25, y0 + 25])
            self.assertEqual(cell["cell_quad_final_px"], [[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
            self.assertEqual(cell["inner_crop_quad_final_px"], [[x0+4,y0+4],[x1-4,y0+4],[x1-4,y1-4],[x0+4,y1-4]])
            self.assertEqual(cell["inner_crop_bounds_final_px"], {
                "x_min_inclusive": x0+4, "y_min_inclusive": y0+4,
                "x_max_exclusive": x1-4, "y_max_exclusive": y1-4,
            })

    def test_blank_cells_have_no_digit_ink(self):
        blank_puzzle = "0" * 81
        image, annotation = self.render(puzzle=blank_puzzle)
        self.assertTrue(all(cell["is_blank"] for cell in annotation["geometry"]["cells"]))
        self.assertTrue(all(cell["digit_ink_bbox_final_px"] is None for cell in annotation["geometry"]["cells"]))
        pixels = np.asarray(image)
        for cell in annotation["geometry"]["cells"]:
            x, y = (int(value) for value in cell["cell_center_final_px"])
            self.assertEqual(tuple(pixels[y, x]), (255, 255, 255))

    def test_digit_ink_bounds_match_final_image_support(self):
        image, annotation = self.render()
        pixels = np.asarray(image)
        for cell in annotation["geometry"]["cells"]:
            if cell["is_blank"]:
                self.assertIsNone(cell["digit_ink_bbox_final_px"])
                continue
            box = cell["digit_ink_bbox_final_px"]
            left = int(box["x_min_inclusive"])
            top = int(box["y_min_inclusive"])
            right = int(box["x_max_exclusive"])
            bottom = int(box["y_max_exclusive"])
            digit_pixels = pixels[top:bottom, left:right]
            self.assertTrue(np.any(digit_pixels < 255))

    def test_deterministic_image_and_annotation(self):
        image_a, annotation_a = self.render(font_id="liberation_serif")
        image_b, annotation_b = self.render(font_id="liberation_serif")
        self.assertEqual(_encode_png(image_a), _encode_png(image_b))
        self.assertEqual(annotation_a, annotation_b)

    def test_invalid_inputs_fail_before_rendering(self):
        with self.assertRaises(ValueError):
            self.render(puzzle="123")
        with self.assertRaises(ValueError):
            render_clean(puzzle_id=PUZZLE_ID, puzzle=PUZZLE, split="test-set", font_id="roboto")
        with self.assertRaises(ValueError):
            self.render(font_id="open_sans")

    def test_stroke_alignment_and_border_containment(self):
        image, _ = self.render(puzzle="0" * 81)
        pixels = np.asarray(image)
        # No antialiasing/ringing is permitted outside the geometric board envelope.
        outside = np.concatenate((pixels[:BOARD_MIN].ravel(), pixels[BOARD_MAX:].ravel(),
                                  pixels[:, :BOARD_MIN].ravel(), pixels[:, BOARD_MAX:].ravel()))
        self.assertTrue(np.all(outside == 255))
        gray = np.asarray(image.convert("L"), dtype=np.float64)
        # Vertical thin and block strokes are centered on their continuous edge paths.
        for center, radius in ((81, 4), (181, 5)):
            profile = 255.0 - gray[200, center-radius:center+radius+1]
            cols = np.arange(center-radius, center+radius+1, dtype=np.float64) + 0.5
            centroid = float((profile * cols).sum() / profile.sum())
            self.assertAlmostEqual(centroid, center, delta=0.25)
        # The outer 3 px stroke is fully inward from the unchanged board edge at x=31.
        profile = 255.0 - gray[200, 28:38]
        cols = np.arange(28, 38, dtype=np.float64) + 0.5
        centroid = float((profile * cols).sum() / profile.sum())
        self.assertGreaterEqual(float(np.where(profile > 0)[0].min() + 28), BOARD_MIN)
        self.assertAlmostEqual(centroid, 32.5, delta=0.5)

    def test_all_audited_font_files_are_hash_checked(self):
        for font_id, spec in FONT_SPECS.items():
            path = Path(__file__).resolve().parents[1] / ".venv" / "font-audit-resources" / "verified" / spec.filename
            self.assertTrue(path.is_file(), font_id)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), spec.sha256)


if __name__ == "__main__":
    unittest.main()
