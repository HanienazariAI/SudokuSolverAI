import unittest

import numpy as np

from src.geometry import edge_to_opencv_homography, run_homography_self_test


class GeometryConventionTests(unittest.TestCase):
    def test_edge_to_opencv_conversion_is_identity_preserving(self):
        matrix = np.eye(3, dtype=np.float64)
        np.testing.assert_allclose(edge_to_opencv_homography(matrix), matrix)

    def test_invalid_matrix_is_rejected(self):
        with self.assertRaises(ValueError):
            edge_to_opencv_homography(np.zeros((2, 2)))

    def test_documented_homography_raster_self_test(self):
        result = run_homography_self_test()
        self.assertEqual(result["interpolation"], "INTER_LINEAR")
        self.assertEqual(result["control_points_checked"], 4)
        self.assertEqual(result["raster_landmarks_checked"], 5)
        self.assertLessEqual(result["maximum_centroid_error_px"], 0.5)


if __name__ == "__main__":
    unittest.main()
