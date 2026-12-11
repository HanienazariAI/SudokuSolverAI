"""Coordinate helpers and the deterministic Stage 4A homography self-test."""

from __future__ import annotations

import cv2
import numpy as np


def edge_to_opencv_homography(matrix_edge: np.ndarray) -> np.ndarray:
    """Convert a source-to-destination edge-coordinate homography for OpenCV."""
    matrix_edge = np.asarray(matrix_edge, dtype=np.float64)
    if matrix_edge.shape != (3, 3) or not np.isfinite(matrix_edge).all():
        raise ValueError("matrix_edge must be a finite 3x3 matrix")

    to_edge = np.array(
        [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    to_center = np.array(
        [[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return to_center @ matrix_edge @ to_edge


def transform_edge_points(matrix_edge: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    """Forward-transform pixel-edge points using column-vector homographies."""
    matrix = np.asarray(matrix_edge, dtype=np.float64)
    points = np.asarray(points_xy, dtype=np.float64)
    if matrix.shape != (3, 3) or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected a 3x3 matrix and an Nx2 point array")
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    mapped = (matrix @ homogeneous.T).T
    if np.any(np.isclose(mapped[:, 2], 0.0)):
        raise ValueError("A point maps to the homography horizon")
    return mapped[:, :2] / mapped[:, 2, None]


def run_homography_self_test() -> dict[str, object]:
    """Check the documented edge/center conversion against OpenCV raster warping."""
    matrix_edge = np.array(
        [[1.0, 0.0, 4.0], [0.0, 1.0, 3.0], [1.0 / 256.0, 1.0 / 512.0, 1.0]],
        dtype=np.float64,
    )
    control_src = np.array([[0, 0], [64, 0], [64, 64], [0, 64]], dtype=np.float64)
    control_expected = np.array(
        [[4, 3], [54.4, 2.4], [68 / 1.375, 67 / 1.375], [4 / 1.125, 67 / 1.125]],
        dtype=np.float64,
    )
    control_actual = transform_edge_points(matrix_edge, control_src)
    if not np.allclose(control_actual, control_expected, rtol=0.0, atol=1e-12):
        raise AssertionError("Analytic edge-coordinate control points do not match")

    # One-pixel impulses are raster landmarks at the centers of their source pixels.
    # The origin landmark explicitly checks the documented positive right/down motion.
    source_pixels = np.array([[0, 0], [32, 32], [96, 32], [96, 96], [32, 96]])
    source_edges = source_pixels.astype(np.float64) + 0.5
    expected_edges = transform_edge_points(matrix_edge, source_edges)
    fixture = np.zeros((128, 128), dtype=np.float32)
    fixture[source_pixels[:, 1], source_pixels[:, 0]] = 1.0
    warped = cv2.warpPerspective(
        fixture,
        edge_to_opencv_homography(matrix_edge),
        (128, 128),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    observed_edges = []
    for expected_x, expected_y in expected_edges:
        # Restrict each centroid to a local window so neighboring landmarks cannot mix.
        x0, x1 = max(0, int(expected_x) - 5), min(128, int(expected_x) + 7)
        y0, y1 = max(0, int(expected_y) - 5), min(128, int(expected_y) + 7)
        patch = warped[y0:y1, x0:x1].astype(np.float64)
        mass = patch.sum()
        if mass <= 0:
            raise AssertionError("A raster landmark disappeared during warping")
        yy, xx = np.indices(patch.shape, dtype=np.float64)
        centroid_x = x0 + float((xx * patch).sum() / mass) + 0.5
        centroid_y = y0 + float((yy * patch).sum() / mass) + 0.5
        observed_edges.append([centroid_x, centroid_y])
    observed_edges = np.asarray(observed_edges, dtype=np.float64)
    errors = np.linalg.norm(observed_edges - expected_edges, axis=1)
    if np.any(errors > 0.5):
        raise AssertionError(f"Raster landmark centroid error exceeds 0.5 px: {errors.tolist()}")
    if not (observed_edges[0, 0] > source_edges[0, 0] and observed_edges[0, 1] > source_edges[0, 1]):
        raise AssertionError("Origin raster landmark did not move right and down")

    return {
        "opencv_version": cv2.__version__,
        "interpolation": "INTER_LINEAR",
        "control_points_checked": int(len(control_src)),
        "raster_landmarks_checked": int(len(source_pixels)),
        "maximum_centroid_error_px": float(errors.max()),
        "origin_edge_destination": control_actual[0].tolist(),
    }
