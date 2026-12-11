import hashlib
import json
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.font_assignment import assign_fonts, load_selection_manifest
from src.geometry import edge_to_opencv_homography, transform_edge_points
from src.crop_policy import canonical_crop_quad
from src.render_augmentations import (
    VARIANTS,
    _apply_illumination,
    _add_noise,
    _canonical_gradient,
    _gaussian_blur,
    _jpeg_roundtrip,
    _sample_parameters,
    augmentation_seed_record,
    derive_parameter_seed,
    render_variant,
)
from src.font_assignment import canonical_json_bytes
from src.render_clean import _encode_png, render_clean


ROOT = Path(__file__).resolve().parents[1]
BASELINE_PUZZLE_ID = "73971891654dc53a5e5caa56519f104871b4df365f4e1e366a366fbb785dbecd"
BASELINE_CLEAN_ROBOTO_SHA256 = "4bc2090cb69039e0e0ae687b977f19d2884eab45a0db3f3b6af420dfc82b5667"


class AugmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = ROOT / "metadata" / "manifests" / "sudoku-2000-selection.csv"
        rows = load_selection_manifest(manifest)
        cls.row = next(row for row in rows if row["split"] == "train" and set(row["puzzle"]) >= set("123456789"))
        cls.font = next(item.font_id for item in assign_fonts(rows) if item.puzzle_id == cls.row["puzzle_id"])

    def render(self, variant):
        return render_variant(
            puzzle_id=self.row["puzzle_id"], puzzle=self.row["puzzle"],
            split=self.row["split"], font_id=self.font, variant_id=variant,
        )

    def test_seed_known_vector_and_parameter_independence(self):
        first = derive_parameter_seed(
            puzzle_id="0" * 64, variant_id="v03_illumination", attempt_index=0,
            parameter_id="brightness",
        )
        self.assertEqual(first, derive_parameter_seed(
            puzzle_id="0" * 64, variant_id="v03_illumination", attempt_index=0,
            parameter_id="brightness",
        ))
        self.assertNotEqual(first, derive_parameter_seed(
            puzzle_id="0" * 64, variant_id="v03_illumination", attempt_index=0,
            parameter_id="contrast",
        ))
        self.assertNotEqual(first, derive_parameter_seed(
            puzzle_id="0" * 64, variant_id="v03_illumination", attempt_index=1,
            parameter_id="brightness",
        ))
        self.assertEqual(len(first[1]), 16)
        self.assertEqual(first[1], first[1].lower())
        record = augmentation_seed_record(
            puzzle_id="0" * 64, variant_id="v03_illumination", attempt_index=0,
            parameter_id="brightness",
        )
        self.assertNotIn("split", record)
        self.assertNotIn("font_id", record)
        self.assertNotIn("pilot_seed", record)
        self.assertNotIn("pilot_rank", record)
        self.assertNotIn("pilot_membership", record)
        self.assertEqual(first[2], hashlib.sha256(canonical_json_bytes(record)).hexdigest())
        self.assertEqual(first, (
            7194328997932342376,
            "63d7641b3f0c9c68",
            "63d7641b3f0c9c683b2b010ff2a203bbae79ceafc74f0bbd9b0a6324e319b442",
        ))

    def test_v00_clean_is_byte_compatible(self):
        image, _ = render_clean(
            puzzle_id=BASELINE_PUZZLE_ID,
            puzzle="000040810702080690001750002000506700000900041010400080056000200080067300920000000",
            split="train", font_id="roboto",
        )
        self.assertEqual(hashlib.sha256(_encode_png(image)).hexdigest(), BASELINE_CLEAN_ROBOTO_SHA256)
        variant_image, _ = self.render("v00_clean")
        self.assertEqual(variant_image.size, (512, 512))

    def test_renderer_rejects_font_or_split_that_conflicts_with_assignment(self):
        other_font = next(font for font in ("roboto", "liberation_serif", "dejavu_sans_mono")
                          if font != self.font)
        with self.assertRaisesRegex(ValueError, "differs from pinned assignment"):
            render_variant(
                puzzle_id=self.row["puzzle_id"], puzzle=self.row["puzzle"],
                split="validation", font_id=self.font, variant_id="v00_clean",
            )
        with self.assertRaisesRegex(ValueError, "differs from pinned assignment"):
            render_variant(
                puzzle_id=self.row["puzzle_id"], puzzle=self.row["puzzle"],
                split="train", font_id=other_font, variant_id="v00_clean",
            )

    def test_gradient_canonicalization_and_photometric_extrema(self):
        negative = _canonical_gradient(-0.12, 35.0)
        equivalent = _canonical_gradient(0.12, 215.0)
        self.assertAlmostEqual(negative[0], equivalent[0])
        self.assertAlmostEqual(negative[1], equivalent[1])
        self.assertEqual(_canonical_gradient(0.0, 123.0), (0.0, None))
        board = np.array([[31,31],[481,31],[481,481],[31,481]], dtype=np.float64)
        base = np.full((512,512,3), 0.5, dtype=np.float32)
        for brightness, contrast, magnitude in ((0.80,0.85,0.15),(1.0,1.0,0.0),(1.15,1.15,0.15)):
            result = _apply_illumination(base, board, brightness, contrast, magnitude, 0.0)
            clipped = np.clip(result, 0.0, 1.0)
            self.assertTrue(np.isfinite(clipped).all())
            self.assertGreaterEqual(float(clipped.min()), 0.0)
            self.assertLessEqual(float(clipped.max()), 1.0)

    def test_quality_low_middle_high_values(self):
        source = np.full((64,64,3), 0.5, dtype=np.float32)
        for sigma in (0.0, 0.5, 1.0):
            blurred, metadata = _gaussian_blur(source, sigma)
            self.assertEqual(blurred.shape, source.shape)
            self.assertTrue(np.isfinite(blurred).all())
            self.assertEqual(metadata["sigma_px"], sigma)
        for sigma in (0.0, 2.0/255.0, 4.0/255.0):
            first, noise_a = _add_noise(source, sigma, np.random.Generator(np.random.PCG64(1234)))
            second, noise_b = _add_noise(source, sigma, np.random.Generator(np.random.PCG64(1234)))
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(noise_a, noise_b)
            self.assertTrue(np.isfinite(first).all())
        rgb = np.full((64,64,3), 200, dtype=np.uint8)
        for quality in (75, 85, 95):
            decoded, codec = _jpeg_roundtrip(rgb, quality)
            self.assertEqual(decoded.shape, rgb.shape)
            self.assertEqual(decoded.dtype, np.uint8)
            self.assertIsInstance(codec, (str, type(None)))

    def test_all_six_variants_metadata_geometry_hash_and_determinism(self):
        outputs = {}
        output_hashes = set()
        for variant in VARIANTS:
            image_a, annotation_a = self.render(variant)
            image_b, annotation_b = self.render(variant)
            self.assertEqual(_encode_png(image_a), _encode_png(image_b), variant)
            self.assertEqual(annotation_a, annotation_b, variant)
            self.assertEqual(image_a.size, (512, 512))
            self.assertEqual(image_a.mode, "RGB")
            self.assertEqual(hashlib.sha256(_encode_png(image_a)).hexdigest(), annotation_a["image"]["sha256"])
            output_hashes.add(annotation_a["image"]["sha256"])
            self.assertEqual(annotation_a["split"], "train")
            self.assertEqual(annotation_a["puzzle_id"], self.row["puzzle_id"])
            self.assertEqual(annotation_a["renderer"]["font"]["font_id"], self.font)
            self.assertEqual(annotation_a["font_assignment"]["font_id"], self.font)
            self.assertEqual(annotation_a["font_assignment"]["font_assignment_seed"], 20261111)
            self.assertEqual(annotation_a["variant_id"], variant)
            self.assertEqual(annotation_a["renderer"]["crop_policy"]["inset_px"], 4)
            self.assertEqual(annotation_a["renderer"]["crop_policy"]["base_crop_dimensions_px"], [42, 42])
            self.assertEqual(len(annotation_a["geometry"]["grid_intersections_final_px"]), 10)
            self.assertEqual(len(annotation_a["geometry"]["cells"]), 81)
            self.assertEqual("".join(str(cell["label"]) for cell in annotation_a["geometry"]["cells"]), self.row["puzzle"])
            self.assertNotIn("solution", annotation_a)
            if variant != "v00_clean":
                H = np.asarray(annotation_a["geometry"]["source_to_final_edge_matrix"], dtype=np.float64)
                source_board = np.array([[31,31],[481,31],[481,481],[31,481]], dtype=np.float64)
                expected = transform_edge_points(H, source_board)
                np.testing.assert_allclose(annotation_a["geometry"]["board_quad_final_px"], expected, atol=1e-8)
                geometry = annotation_a["geometry"]
                for cell in geometry["cells"]:
                    quad = np.asarray(cell["cell_quad_final_px"], dtype=float)
                    crop = np.asarray(cell["inner_crop_quad_final_px"], dtype=float)
                    self.assertTrue(np.isfinite(quad).all() and np.isfinite(crop).all())
                    self.assertTrue(np.all(quad >= 0) and np.all(quad <= 512))
                    self.assertTrue(np.all(crop >= 0) and np.all(crop <= 512))
                    expected_crop = transform_edge_points(
                        H, np.asarray(canonical_crop_quad(cell["row"], cell["column"]), dtype=float)
                    )
                    np.testing.assert_allclose(crop, expected_crop, rtol=0, atol=1e-8)
                    bounds = cell["inner_crop_bounds_final_px"]
                    self.assertEqual(bounds["x_min_inclusive"], int(np.floor(crop[:, 0].min())))
                    self.assertEqual(bounds["y_min_inclusive"], int(np.floor(crop[:, 1].min())))
                    self.assertEqual(bounds["x_max_exclusive"], int(np.ceil(crop[:, 0].max())))
                    self.assertEqual(bounds["y_max_exclusive"], int(np.ceil(crop[:, 1].max())))
                self.assertEqual(annotation_a["augmentation"]["attempt_history"][-1]["rejection_reason"], None)
                self.assertTrue(annotation_a["augmentation"]["sampled_parameters"]["finite_output"])
                self.assertGreaterEqual(annotation_a["augmentation"]["sampled_parameters"]["output_intensity_min"], 0)
                self.assertLessEqual(annotation_a["augmentation"]["sampled_parameters"]["output_intensity_max"], 255)
                self.assertEqual(annotation_a["augmentation"]["attempt_history"][-1]["attempt_index"],
                                 annotation_a["augmentation"]["attempt_index"])
                self.assertTrue(all(cell["is_blank"] or cell["digit_ink_min_cell_edge_distance_px"] > 0
                                    for cell in annotation_a["geometry"]["cells"]))
                if variant in ("v03_illumination", "v04_quality"):
                    np.testing.assert_array_equal(H, np.eye(3))
            outputs[variant] = (image_a, annotation_a)
        self.assertEqual(len(outputs), 6)
        self.assertEqual(len(output_hashes), 6)
        self.assertTrue(all(annotation["renderer"]["font"]["font_id"] == self.font
                            for _, annotation in outputs.values()))

    def test_4px_policy_does_not_change_raster_or_parameter_generation(self):
        puzzle_id = "73971891654dc53a5e5caa56519f104871b4df365f4e1e366a366fbb785dbecd"
        puzzle = "000040810702080690001750002000506700000900041010400080056000200080067300920000000"
        expected_images = {
            "v00_clean": "4bc2090cb69039e0e0ae687b977f19d2884eab45a0db3f3b6af420dfc82b5667",
            "v01_rotation": "ebff5ce43d983cadd162fb2b5dfaf9aa9fe60466ac6a33bab1c5b22a2b031a37",
            "v02_perspective": "cedc27f06943ba94849f5e75c8332eb431aa6a38fc6fa65189b79466b73d9be0",
            "v03_illumination": "9593f3b98503e0426337115407b7dd3d6ee6ff511fdbb20b7bdfd56df8ba382d",
            "v04_quality": "581d85bc7c53d8e909ef539e8ff14155b20b476b6acc2a8abae9ed724beeb0cf",
            "v05_composite": "c62c9fae2d9b3436e93f4e471ccb4fa31b621ab5531afd33e2a3052b605cd501",
        }
        expected_parameters = {
            "v01_rotation": "d73a44abf0338e0a22966335a091873ddda534937e123f6f186ab4a388e866f5",
            "v02_perspective": "24a39b64e2f06283919453cba038a3a80c80791889b1173d4398cc6fa5d56962",
            "v03_illumination": "f0c5345d003ea4ffb02f47ce230c852e25d1508792631e9edf41de31a8cbf434",
            "v04_quality": "2642afe85f04f314495bc399f3734bf428beac0e0592ac951edfbdf19fdfff4b",
            "v05_composite": "17519a0546f6d9ad2e9a39b978a3479aa966f83dafdb10525e196b0b659c12c2",
        }
        clean, clean_annotation = render_clean(
            puzzle_id=puzzle_id, puzzle=puzzle, split="train", font_id="roboto"
        )
        self.assertEqual(hashlib.sha256(_encode_png(clean)).hexdigest(), expected_images["v00_clean"])
        self.assertEqual(clean_annotation["image"]["sha256"], expected_images["v00_clean"])
        for variant in VARIANTS[1:]:
            parameters, seeds = _sample_parameters(puzzle_id, variant, 0)
            canonical = json.dumps({"parameters": parameters, "seeds": dict(sorted(seeds.items()))},
                                   sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.assertEqual(hashlib.sha256(canonical).hexdigest(), expected_parameters[variant])
            image, annotation = render_variant(
                puzzle_id=puzzle_id, puzzle=puzzle, split="train", font_id="roboto", variant_id=variant
            )
            self.assertEqual(hashlib.sha256(_encode_png(image)).hexdigest(), expected_images[variant])
            self.assertEqual(annotation["image"]["sha256"], expected_images[variant])

    def test_raster_warp_landmark_matches_transformed_edge_coordinates(self):
        _, annotation = self.render("v02_perspective")
        H = np.asarray(annotation["geometry"]["source_to_final_edge_matrix"], dtype=np.float64)
        source_pixel = np.array([[250, 250]], dtype=np.int32)
        source_edge = source_pixel.astype(np.float64) + 0.5
        expected = transform_edge_points(H, source_edge)[0]
        fixture = np.zeros((512, 512), dtype=np.float32)
        fixture[source_pixel[0, 1], source_pixel[0, 0]] = 1.0
        warped = cv2.warpPerspective(
            fixture, edge_to_opencv_homography(H), (512, 512),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        mass = float(warped.sum())
        yy, xx = np.indices(warped.shape, dtype=np.float64)
        observed = np.array([
            float((warped * (xx + 0.5)).sum() / mass),
            float((warped * (yy + 0.5)).sum() / mass),
        ])
        self.assertLessEqual(float(np.linalg.norm(observed - expected)), 0.5)

    def test_variant_ranges_and_composite_semantics(self):
        for variant in ("v01_rotation", "v02_perspective", "v03_illumination", "v04_quality", "v05_composite"):
            params, _ = _sample_parameters(self.row["puzzle_id"], variant, 0)
            if variant == "v01_rotation":
                self.assertLessEqual(abs(params["rotation_degrees"]), 5.0)
            if variant == "v02_perspective":
                self.assertLessEqual(max(params["perspective"]["corner_displacement_norms_px"]), 18.0 + 1e-6)
            if variant == "v03_illumination":
                self.assertTrue(0.8 <= params["brightness"] <= 1.15)
                self.assertTrue(0.85 <= params["contrast"] <= 1.15)
                self.assertLessEqual(params["gradient_magnitude"], 0.15)
            if variant == "v04_quality":
                self.assertTrue(0 <= params["blur_sigma_px"] <= 1.0)
                self.assertTrue(0 <= params["noise_sigma"] <= 4 / 255)
                self.assertTrue(75 <= params["jpeg_quality"] <= 95)
            if variant == "v05_composite":
                self.assertEqual(len(params["effect_families_processed"]), 6)
                self.assertTrue(0.35 <= params["composite_severity"] <= 0.75)
                self.assertLessEqual(max(params["perspective"]["corner_displacement_norms_px"]), 9.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
