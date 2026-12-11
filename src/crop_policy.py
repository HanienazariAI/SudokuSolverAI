"""Versioned inner-cell crop geometry and extraction for Sudoku annotations."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.geometry import transform_edge_points
from src.render_clean import BOARD_MIN, CELL_PITCH, CROP_POLICY_VERSION, INNER_CROP_INSET


CROP_SIZE_PX = CELL_PITCH - 2 * INNER_CROP_INSET


def _quad(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def canonical_crop_quad(row: int, column: int, inset_px: int = INNER_CROP_INSET) -> list[list[float]]:
    """Return a base-frame half-open crop quad for one-based row/column."""
    if not (1 <= row <= 9 and 1 <= column <= 9):
        raise ValueError("row and column must be in 1..9")
    if not isinstance(inset_px, int) or inset_px < 0 or 2 * inset_px >= CELL_PITCH:
        raise ValueError("inset_px must be an integer leaving a nonempty cell interior")
    x0 = float(BOARD_MIN + (column - 1) * CELL_PITCH)
    y0 = float(BOARD_MIN + (row - 1) * CELL_PITCH)
    return _quad(x0 + inset_px, y0 + inset_px,
                 x0 + CELL_PITCH - inset_px, y0 + CELL_PITCH - inset_px)


def derive_annotation_crop_metadata(annotation: dict[str, Any]) -> dict[str, Any]:
    """Derive 4 px crop coordinates without mutating a historical annotation."""
    geometry = annotation.get("geometry", {})
    cells = geometry.get("cells", [])
    if len(cells) != 81:
        raise ValueError("annotation must contain exactly 81 row-major cells")
    matrix = np.asarray(geometry.get("source_to_final_edge_matrix"), dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(float(np.linalg.det(matrix))) < 1e-12:
        raise ValueError("annotation has an invalid source-to-final edge transform")

    derived_cells = []
    for index, cell in enumerate(cells):
        row, column = divmod(index, 9)
        if cell.get("row") != row + 1 or cell.get("column") != column + 1:
            raise ValueError(f"annotation cells are not row-major at index {index}")
        expected_cell = _quad(
            BOARD_MIN + column * CELL_PITCH, BOARD_MIN + row * CELL_PITCH,
            BOARD_MIN + (column + 1) * CELL_PITCH, BOARD_MIN + (row + 1) * CELL_PITCH,
        )
        mapped_cell = transform_edge_points(matrix, np.asarray(expected_cell, dtype=np.float64))
        actual_cell = np.asarray(cell.get("cell_quad_final_px"), dtype=np.float64)
        if actual_cell.shape != (4, 2) or not np.allclose(mapped_cell, actual_cell, rtol=0, atol=1e-6):
            raise ValueError(f"cell geometry disagrees with transform at row={row+1}, column={column+1}")
        source_crop = canonical_crop_quad(row + 1, column + 1)
        final_crop = transform_edge_points(matrix, np.asarray(source_crop, dtype=np.float64))
        if not np.isfinite(final_crop).all():
            raise ValueError(f"non-finite crop geometry at row={row+1}, column={column+1}")
        x0, y0 = np.floor(final_crop.min(axis=0)).astype(int)
        x1, y1 = np.ceil(final_crop.max(axis=0)).astype(int)
        derived_cells.append({
            "row": row + 1,
            "column": column + 1,
            "label": cell["label"],
            "is_blank": cell["is_blank"],
            "crop_quad_final_px": final_crop.tolist(),
            "crop_bounds_final_px": {
                "x_min_inclusive": int(x0), "y_min_inclusive": int(y0),
                "x_max_exclusive": int(x1), "y_max_exclusive": int(y1),
                "semantics": "half_open_axis_aligned_enclosure_of_crop_quadrilateral",
            },
        })
    return {
        "crop_policy_version": CROP_POLICY_VERSION,
        "inset_px": INNER_CROP_INSET,
        "base_crop_dimensions_px": [CROP_SIZE_PX, CROP_SIZE_PX],
        "coordinate_convention": "continuous_pixel_edge_coordinates",
        "corner_order": ["TL", "TR", "BR", "BL"],
        "crop_region_semantics": "edge-coordinate_half-open",
        "cells": derived_cells,
    }


def extract_masked_crop(image_rgb: np.ndarray, crop: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return an image-space ROI and polygon mask; no resampling is performed."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("image_rgb must be an uint8 RGB image")
    bounds = crop["crop_bounds_final_px"]
    height, width = image_rgb.shape[:2]
    x0 = max(0, int(bounds["x_min_inclusive"]))
    y0 = max(0, int(bounds["y_min_inclusive"]))
    x1 = min(width, int(bounds["x_max_exclusive"]))
    y1 = min(height, int(bounds["y_max_exclusive"]))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("crop is empty or outside the image")
    roi = image_rgb[y0:y1, x0:x1].copy()
    polygon = np.asarray(crop["crop_quad_final_px"], dtype=np.float64).reshape(4, 2)
    local = polygon.copy()
    local[:, 0] -= x0 + 0.5
    local[:, 1] -= y0 + 0.5
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(local).astype(np.int32), 1)
    return roi, mask.astype(bool)
