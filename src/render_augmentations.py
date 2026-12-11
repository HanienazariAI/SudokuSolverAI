"""Deterministic Stage 4B renderers for the five approved augmentation variants."""

from __future__ import annotations

import hashlib
import io
import math
from typing import Any

import cv2
import numpy as np
import PIL
from PIL import Image, features

from src.font_assignment import (
    FONT_ORDER as ASSIGNMENT_FONT_ORDER,
    FONT_ASSIGNMENT_SEED,
    FONT_ASSIGNMENT_VERSION,
    SCHEMA_NAME as FONT_ASSIGNMENT_SCHEMA,
    SCHEMA_VERSION as FONT_ASSIGNMENT_SCHEMA_VERSION,
    canonical_json_bytes,
    font_assignment_digest,
    get_assignment,
)
from src.geometry import edge_to_opencv_homography, transform_edge_points
from src.render_clean import (
    BOARD_MAX,
    BOARD_MIN,
    CELL_PITCH,
    CROP_POLICY_VERSION,
    FINAL_SIZE,
    FONT_SPECS,
    HI_SIZE,
    INNER_CROP_INSET,
    MANIFEST_SHA256,
    PAPER_RGB,
    SUPERSAMPLE,
    _draw_grid,
    _encode_png,
    _font_for_render,
    _validate_annotation,
    default_font_directory,
    render_clean,
    render_clean_supersampled,
)


AUGMENTATION_MASTER_SEED = 20261113
AUGMENTATION_SCHEMA_NAME = "sudoku-augmentation-parameter"
AUGMENTATION_SCHEMA_VERSION = 1
AUGMENTATION_NAMESPACE = "augmentation-parameter-v1"
AUGMENTATION_CONFIG_VERSION = "stage4b-augmentation-v1"
VARIANTS = (
    "v00_clean", "v01_rotation", "v02_perspective", "v03_illumination",
    "v04_quality", "v05_composite",
)
RETRY_LIMIT = 5
ROTATION_CENTER = (256.0, 256.0)


def augmentation_seed_record(
    *, puzzle_id: str, variant_id: str, attempt_index: int, parameter_id: str
) -> dict[str, Any]:
    return {
        "attempt_index": attempt_index,
        "augmentation_config_version": AUGMENTATION_CONFIG_VERSION,
        "augmentation_master_seed": AUGMENTATION_MASTER_SEED,
        "namespace": AUGMENTATION_NAMESPACE,
        "parameter_id": parameter_id,
        "puzzle_id": puzzle_id,
        "renderer_version": "stage4b-augmentation-v1",
        "schema_name": AUGMENTATION_SCHEMA_NAME,
        "schema_version": AUGMENTATION_SCHEMA_VERSION,
        "source_selection_manifest_sha256": MANIFEST_SHA256,
        "variant_id": variant_id,
    }


def derive_parameter_seed(
    *, puzzle_id: str, variant_id: str, attempt_index: int, parameter_id: str
) -> tuple[int, str, str]:
    record = augmentation_seed_record(
        puzzle_id=puzzle_id, variant_id=variant_id,
        attempt_index=attempt_index, parameter_id=parameter_id,
    )
    digest = hashlib.sha256(canonical_json_bytes(record)).digest()
    seed = int.from_bytes(digest[:8], "big", signed=False)
    return seed, f"{seed:016x}", digest.hex()


def _rng(key: dict[str, Any], seed_log: dict[str, str]) -> np.random.Generator:
    _, seed_hex, digest = derive_parameter_seed(
        puzzle_id=key["puzzle_id"], variant_id=key["variant_id"],
        attempt_index=key["attempt_index"], parameter_id=key["parameter_id"],
    )
    seed_log[key["parameter_id"]] = seed_hex
    return np.random.Generator(np.random.PCG64(int(digest[:16], 16)))


def _key(puzzle_id: str, variant_id: str, attempt: int, parameter_id: str) -> dict[str, Any]:
    return {"puzzle_id": puzzle_id, "variant_id": variant_id,
            "attempt_index": attempt, "parameter_id": parameter_id}


def _uniform(
    puzzle_id: str, variant: str, attempt: int, param: str,
    low: float, high: float, seed_log: dict[str, str],
) -> float:
    return float(_rng(_key(puzzle_id, variant, attempt, param), seed_log).uniform(low, high))


def _disk_vector(
    puzzle_id: str, variant: str, attempt: int, param: str,
    radius_max: float, seed_log: dict[str, str],
) -> tuple[list[float], dict[str, float]]:
    rng = _rng(_key(puzzle_id, variant, attempt, param), seed_log)
    radius = radius_max * math.sqrt(float(rng.random()))
    angle = 2.0 * math.pi * float(rng.random())
    return [radius * math.cos(angle), radius * math.sin(angle)], {
        "radius_px": radius, "angle_rad": angle,
    }


def _rotation_matrix(theta_degrees: float) -> np.ndarray:
    theta = math.radians(theta_degrees)
    cosine, sine = math.cos(theta), math.sin(theta)
    cx, cy = ROTATION_CENTER
    # Pixel-edge coordinates have y increasing down; this matrix makes positive
    # angles visually clockwise and rotates around the approved canvas center.
    return np.array([
        [cosine, -sine, cx - cosine * cx + sine * cy],
        [sine, cosine, cy - sine * cx - cosine * cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _sample_perspective(
    puzzle_id: str, variant: str, attempt: int, component_radius: float,
    seed_log: dict[str, str],
) -> tuple[np.ndarray, dict[str, Any]]:
    shared, shared_polar = _disk_vector(
        puzzle_id, variant, attempt, "perspective_shared_vector",
        component_radius, seed_log,
    )
    residuals, residual_meta = [], []
    for corner in range(4):
        vector, polar = _disk_vector(
            puzzle_id, variant, attempt, f"perspective_corner_{corner}_residual",
            component_radius, seed_log,
        )
        residuals.append(vector)
        residual_meta.append(polar)
    displacements = [[shared[0] + v[0], shared[1] + v[1]] for v in residuals]
    source = np.array([
        [BOARD_MIN, BOARD_MIN], [BOARD_MAX, BOARD_MIN],
        [BOARD_MAX, BOARD_MAX], [BOARD_MIN, BOARD_MAX],
    ], dtype=np.float32)
    destination = source.astype(np.float64) + np.asarray(displacements, dtype=np.float64)
    H = cv2.getPerspectiveTransform(source, destination.astype(np.float32)).astype(np.float64)
    if abs(H[2, 2]) > 1e-15:
        H /= H[2, 2]
    return H, {
        "shared_vector_px": shared,
        "shared_radius_px": shared_polar["radius_px"],
        "shared_angle_rad": shared_polar["angle_rad"],
        "corner_residual_vectors_px": residuals,
        "corner_residual_radii_px": [x["radius_px"] for x in residual_meta],
        "corner_displacements_px": displacements,
        "corner_displacement_norms_px": [float(np.linalg.norm(x)) for x in displacements],
        "source_corners_px": source.astype(float).tolist(),
        "destination_corners_px": destination.tolist(),
    }


def _cross(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))


def _valid_convex_quad(quad: np.ndarray, min_area: float = 1e-7) -> bool:
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        return False
    crosses = [_cross(quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]) for i in range(4)]
    # TL→TR→BR→BL has positive signed turns in the documented y-down image frame.
    # Reject reversed winding instead of treating a mirrored board as valid.
    if not all(value > min_area for value in crosses):
        return False
    area = 0.5 * abs(sum(
        quad[i, 0] * quad[(i + 1) % 4, 1] - quad[(i + 1) % 4, 0] * quad[i, 1]
        for i in range(4)
    ))
    return area > min_area


def _within_canvas(points: np.ndarray) -> bool:
    return bool(np.isfinite(points).all() and np.all(points >= -1e-7) and np.all(points <= FINAL_SIZE + 1e-7))


def _transform_quad(H: np.ndarray, quad: list[list[float]]) -> list[list[float]]:
    return transform_edge_points(H, np.asarray(quad, dtype=np.float64)).tolist()


def _validate_geometry(H: np.ndarray, geometry: dict[str, Any], perspective: dict[str, Any] | None) -> str | None:
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
        return "non_finite_or_singular_homography"
    if perspective and max(perspective["corner_displacement_norms_px"], default=0.0) > 18.0 + 1e-6:
        return "corner_displacement_exceeds_18px"
    try:
        board = transform_edge_points(H, np.asarray(geometry["board_quad_final_px"], dtype=np.float64))
        grid = transform_edge_points(H, np.asarray(geometry["grid_intersections_final_px"], dtype=np.float64).reshape(-1, 2))
    except ValueError:
        return "geometry_maps_to_projective_horizon"
    if not _valid_convex_quad(board) or not _within_canvas(board):
        return "invalid_or_out_of_bounds_board_quad"
    if not _within_canvas(grid):
        return "grid_intersection_out_of_bounds"
    for cell in geometry["cells"]:
        quad = transform_edge_points(H, np.asarray(cell["cell_quad_final_px"], dtype=np.float64))
        crop = transform_edge_points(H, np.asarray(cell["inner_crop_quad_final_px"], dtype=np.float64))
        if not _valid_convex_quad(quad) or not _within_canvas(quad):
            return f"invalid_cell_quad_{cell['row']}_{cell['column']}"
        if not _valid_convex_quad(crop) or not _within_canvas(crop):
            return f"invalid_crop_quad_{cell['row']}_{cell['column']}"
    return None


def _sRGB_to_linear(rgb: np.ndarray) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def _linear_to_sRGB(linear: np.ndarray) -> np.ndarray:
    value = np.clip(linear, 0.0, 1.0)
    encoded = np.where(value <= 0.0031308, 12.92 * value, 1.055 * np.power(value, 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(encoded, 0.0, 1.0) * 255.0).astype(np.uint8)


def _canonical_gradient(g_signed: float, base_direction_degrees: float) -> tuple[float, float | None]:
    magnitude = abs(float(g_signed))
    if magnitude == 0.0:
        return 0.0, None
    effective = (base_direction_degrees + (180.0 if g_signed < 0 else 0.0)) % 360.0
    return magnitude, effective


def _apply_gradient(linear: np.ndarray, board: np.ndarray, magnitude: float, direction: float | None) -> np.ndarray:
    if magnitude == 0.0 or direction is None:
        return linear
    theta = math.radians(direction)
    vector = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    projections = board @ vector
    low, high = float(projections.min()), float(projections.max())
    if high <= low:
        raise ValueError("Degenerate gradient normalization interval")
    yy, xx = np.indices((FINAL_SIZE, FINAL_SIZE), dtype=np.float32)
    x_edge, y_edge = xx + 0.5, yy + 0.5
    projected = x_edge * vector[0] + y_edge * vector[1]
    s = np.clip((projected - low) / (high - low), 0.0, 1.0)
    return linear * (1.0 + magnitude * (s[..., None] - 0.5))


def _apply_illumination(
    linear: np.ndarray, board: np.ndarray, brightness: float, contrast: float,
    gradient_magnitude: float, gradient_direction_degrees: float | None,
) -> np.ndarray:
    adjusted = linear * brightness
    adjusted = 0.5 + contrast * (adjusted - 0.5)
    return _apply_gradient(adjusted, board, gradient_magnitude, gradient_direction_degrees)


def _gaussian_blur(linear: np.ndarray, sigma: float) -> tuple[np.ndarray, dict[str, Any]]:
    if sigma == 0.0:
        return linear, {"sigma_px": 0.0, "kernel_size": 1, "border_type": "BORDER_REFLECT_101"}
    radius = max(1, int(math.ceil(3.0 * sigma)))
    size = 2 * radius + 1
    blurred = cv2.GaussianBlur(
        linear, (size, size), sigmaX=sigma, sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT_101,
    )
    return blurred, {"sigma_px": float(sigma), "kernel_size": size, "border_type": "BORDER_REFLECT_101"}


def _add_noise(
    linear: np.ndarray, sigma: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    noise = rng.normal(0.0, sigma, size=(linear.shape[0], linear.shape[1], 1)).astype(np.float32)
    return linear + noise, noise


def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> tuple[np.ndarray, str | None]:
    image = Image.fromarray(rgb, mode="RGB")
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=quality, subsampling=0,
               optimize=False, progressive=False)
    stream.seek(0)
    with Image.open(stream) as decoded:
        output = np.asarray(decoded.convert("RGB"), dtype=np.uint8).copy()
    try:
        codec_version = features.version_codec("jpg")
    except Exception:
        codec_version = None
    return output, codec_version


def _sample_parameters(puzzle_id: str, variant: str, attempt: int) -> tuple[dict[str, Any], dict[str, str]]:
    seeds: dict[str, str] = {}
    p: dict[str, Any] = {"variant_id": variant, "attempt_index": attempt}
    H_rotation = np.eye(3, dtype=np.float64)
    H_perspective = np.eye(3, dtype=np.float64)
    if variant in ("v01_rotation", "v05_composite"):
        limit = 5.0 if variant == "v01_rotation" else 2.5 * p.get("severity_fraction", 0.0)
        if variant == "v05_composite":
            severity = _uniform(puzzle_id, variant, attempt, "composite_severity", 0.35, 0.75, seeds)
            p["composite_severity"] = severity
            p["severity_fraction"] = severity / 0.75
            limit = 2.5 * p["severity_fraction"]
        p["rotation_degrees"] = _uniform(puzzle_id, variant, attempt, "rotation_degrees", -limit, limit, seeds)
        H_rotation = _rotation_matrix(p["rotation_degrees"])
    if variant in ("v02_perspective", "v05_composite"):
        component_radius = 9.0 if variant == "v02_perspective" else 4.5 * p["severity_fraction"]
        H_perspective, perspective = _sample_perspective(
            puzzle_id, variant, attempt, component_radius, seeds,
        )
        p["perspective"] = perspective
        p["perspective_component_radius_cap_px"] = component_radius
    if variant in ("v03_illumination", "v05_composite"):
        factor = p.get("severity_fraction", 1.0)
        if variant == "v03_illumination":
            brightness = _uniform(puzzle_id, variant, attempt, "brightness", 0.80, 1.15, seeds)
            contrast = _uniform(puzzle_id, variant, attempt, "contrast", 0.85, 1.15, seeds)
            signed_g = _uniform(puzzle_id, variant, attempt, "gradient_coefficient_signed", -0.15, 0.15, seeds)
        else:
            brightness = _uniform(puzzle_id, variant, attempt, "brightness", 1.0 - 0.10 * factor, 1.0 + 0.08 * factor, seeds)
            contrast = _uniform(puzzle_id, variant, attempt, "contrast", 1.0 - 0.10 * factor, 1.0 + 0.08 * factor, seeds)
            signed_g = _uniform(puzzle_id, variant, attempt, "gradient_coefficient_signed", -0.08 * factor, 0.08 * factor, seeds)
        direction = _uniform(puzzle_id, variant, attempt, "gradient_direction_degrees", 0.0, 360.0, seeds)
        magnitude, effective_direction = _canonical_gradient(signed_g, direction)
        p["brightness"] = brightness
        p["contrast"] = contrast
        p["gradient_magnitude"] = magnitude
        p["gradient_direction_degrees_effective"] = effective_direction
        p["gradient_direction_degrees_base"] = direction
    if variant in ("v04_quality", "v05_composite"):
        factor = p.get("severity_fraction", 1.0)
        if variant == "v04_quality":
            blur_high, noise_high, q_low = 1.0, 4.0 / 255.0, 75
            blur_low = 0.0
        else:
            blur_high, noise_high, q_low = 0.2 + 0.4 * factor, 2.0 * factor / 255.0, math.ceil(95.0 - 10.0 * factor)
            blur_low = 0.2
        p["blur_sigma_px"] = _uniform(puzzle_id, variant, attempt, "blur_sigma_px", blur_low, blur_high, seeds)
        p["noise_sigma"] = _uniform(puzzle_id, variant, attempt, "noise_sigma", 0.0, noise_high, seeds)
        q_rng = _rng(_key(puzzle_id, variant, attempt, "jpeg_quality"), seeds)
        p["jpeg_quality"] = int(q_rng.integers(q_low, 96))
    if variant == "v05_composite":
        # Parameter keys remain distinct and each corner vector has an independent stream.
        p["effect_families_processed"] = [
            "rotation", "perspective", "illumination", "gaussian_blur", "noise", "jpeg_roundtrip"
        ]
    p["rotation_matrix_edge"] = H_rotation.tolist()
    p["perspective_matrix_edge"] = H_perspective.tolist()
    matrix = H_perspective @ H_rotation
    p["source_to_final_edge_matrix"] = matrix.tolist()
    p["parameter_seeds_u64_hex"] = dict(sorted(seeds.items()))
    return p, seeds


def _transform_annotation_geometry(annotation: dict[str, Any], H: np.ndarray) -> None:
    geometry = annotation["geometry"]
    geometry["board_quad_final_px"] = _transform_quad(H, geometry["board_quad_final_px"])
    grid = np.asarray(geometry["grid_intersections_final_px"], dtype=np.float64)
    transformed_grid = transform_edge_points(H, grid.reshape(-1, 2))
    geometry["grid_intersections_final_px"] = transformed_grid.reshape(10, 10, 2).tolist()
    for cell in geometry["cells"]:
        for name in ("cell_center_final_px",):
            cell[name] = transform_edge_points(H, np.asarray([cell[name]], dtype=np.float64))[0].tolist()
        for name in ("cell_quad_final_px", "inner_crop_quad_final_px"):
            cell[name] = _transform_quad(H, cell[name])
        crop = np.asarray(cell["inner_crop_quad_final_px"], dtype=np.float64)
        x0, y0 = np.floor(crop.min(axis=0)).astype(int)
        x1, y1 = np.ceil(crop.max(axis=0)).astype(int)
        cell["inner_crop_bounds_final_px"] = {
            "x_min_inclusive": int(x0), "y_min_inclusive": int(y0),
            "x_max_exclusive": int(x1), "y_max_exclusive": int(y1),
            "semantics": "half_open_axis_aligned_enclosure_of_transformed_crop_quadrilateral",
        }
    geometry["source_to_final_edge_matrix"] = H.tolist()


def _inside_convex(points: np.ndarray, quad: np.ndarray, tolerance: float = 1e-6) -> bool:
    return bool(np.all(_inside_convex_mask(points, quad, tolerance)))


def _inside_convex_mask(points: np.ndarray, quad: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    if len(points) == 0:
        return np.ones((0,), dtype=bool)
    signs = np.stack([
        (quad[(i + 1) % 4, 0] - quad[i, 0]) * (points[:, 1] - quad[i, 1])
        - (quad[(i + 1) % 4, 1] - quad[i, 1]) * (points[:, 0] - quad[i, 0])
        for i in range(4)
    ])
    return np.all(signs >= -tolerance, axis=0) | np.all(signs <= tolerance, axis=0)


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom == 0.0:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def _update_ink_boxes_and_check(
    annotation: dict[str, Any], digit_mask: np.ndarray, grid_mask: np.ndarray
) -> None:
    if np.any((digit_mask > 0) & (grid_mask > 0)):
        raise ValueError("Digit-mask support overlaps transformed grid-stroke support")
    ys, xs = np.nonzero(digit_mask > 0)
    all_points = np.column_stack((xs + 0.5, ys + 0.5))
    assignments = np.zeros(len(all_points), dtype=np.uint8)
    for cell in annotation["geometry"]["cells"]:
        if cell["is_blank"]:
            cell["digit_ink_bbox_final_px"] = None
            cell["digit_ink_min_cell_edge_distance_px"] = None
            continue
        quad = np.asarray(cell["cell_quad_final_px"], dtype=np.float64)
        crop = np.asarray(cell["inner_crop_quad_final_px"], dtype=np.float64)
        in_cell = _inside_convex_mask(all_points, quad)
        assignments[in_cell] += 1
        points = all_points[in_cell]
        local_x, local_y = xs[in_cell], ys[in_cell]
        if len(points) == 0:
            raise ValueError(f"Digit disappeared in cell {cell['row']},{cell['column']}")
        if not _inside_convex(points, crop):
            # A clue not contained in its own cell/crop is invalid.
            raise ValueError(f"Digit support outside transformed crop in cell {cell['row']},{cell['column']}")
        cell["digit_ink_bbox_final_px"] = {
            "x_min_inclusive": int(local_x.min()), "y_min_inclusive": int(local_y.min()),
            "x_max_exclusive": int(local_x.max() + 1), "y_max_exclusive": int(local_y.max() + 1),
            "semantics": "half_open_pixel_edge_bounds",
        }
        edge_distances = np.column_stack([
            _segment_distance(points, quad[i], quad[(i + 1) % 4]) for i in range(4)
        ])
        cell["digit_ink_min_cell_edge_distance_px"] = float(edge_distances.min())
    if len(assignments) and np.any(assignments != 1):
        raise ValueError("Digit support is outside or ambiguously assigned to transformed cells")


def _render_attempt(
    *, puzzle_id: str, puzzle: str, split: str, font_id: str,
    variant: str, attempt: int, font_directory: Any,
) -> tuple[Image.Image, dict[str, Any], dict[str, Any]]:
    clean_image, annotation = render_clean(
        puzzle_id=puzzle_id, puzzle=puzzle, split=split, font_id=font_id,
        font_directory=font_directory,
    )
    if variant == "v00_clean":
        return clean_image, annotation, {"parameters": {}, "parameter_seeds_u64_hex": {}, "rejection_reason": None}

    parameters, seed_map = _sample_parameters(puzzle_id, variant, attempt)
    H = np.asarray(parameters["source_to_final_edge_matrix"], dtype=np.float64)
    reason = _validate_geometry(H, annotation["geometry"], parameters.get("perspective"))
    if reason:
        return clean_image, annotation, {"parameters": parameters, "parameter_seeds_u64_hex": seed_map,
                                        "rejection_reason": reason}

    spec = FONT_SPECS[font_id]
    font, _ = _font_for_render(spec, font_directory or default_font_directory())
    high_res, digit_mask_hi = render_clean_supersampled(puzzle, font)
    grid_mask_hi = np.any(np.asarray(_draw_grid()) < 255, axis=2).astype(np.uint8) * 255
    geometric = variant in ("v01_rotation", "v02_perspective", "v05_composite")
    if geometric:
        scale = np.diag([SUPERSAMPLE, SUPERSAMPLE, 1.0])
        H_hi = scale @ H @ np.linalg.inv(scale)
        H_cv = edge_to_opencv_homography(H_hi)
        raster = cv2.warpPerspective(
            np.asarray(high_res), H_cv, (HI_SIZE, HI_SIZE),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
            borderValue=PAPER_RGB,
        )
        digit_mask_hi = cv2.warpPerspective(
            digit_mask_hi, H_cv, (HI_SIZE, HI_SIZE), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        grid_mask_hi = cv2.warpPerspective(
            grid_mask_hi, H_cv, (HI_SIZE, HI_SIZE), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
    else:
        raster = np.asarray(high_res)
    image = Image.fromarray(raster.astype(np.uint8), mode="RGB").resize(
        (FINAL_SIZE, FINAL_SIZE), Image.Resampling.LANCZOS
    )
    digit_mask = np.asarray(Image.fromarray(digit_mask_hi.astype(np.uint8), mode="L").resize(
        (FINAL_SIZE, FINAL_SIZE), Image.Resampling.LANCZOS
    ), dtype=np.uint8)
    grid_mask = np.asarray(Image.fromarray(grid_mask_hi.astype(np.uint8), mode="L").resize(
        (FINAL_SIZE, FINAL_SIZE), Image.Resampling.LANCZOS
    ), dtype=np.uint8)
    _transform_annotation_geometry(annotation, H)

    linear = _sRGB_to_linear(np.asarray(image, dtype=np.uint8))
    operations: list[dict[str, Any]] = []
    if variant in ("v01_rotation", "v05_composite"):
        operations.append({"family": "rotation", "parameters": {
            "angle_degrees": parameters["rotation_degrees"],
            "center_edge_px": list(ROTATION_CENTER),
            "positive_angle_direction": "clockwise_in_image_coordinates",
            "matrix_edge": parameters["rotation_matrix_edge"],
        }})
    if variant in ("v02_perspective", "v05_composite"):
        operations.append({"family": "perspective", "parameters": parameters["perspective"]})
    if variant in ("v03_illumination", "v05_composite"):
        board = np.asarray(annotation["geometry"]["board_quad_final_px"], dtype=np.float64)
        linear = _apply_illumination(
            linear, board, parameters["brightness"], parameters["contrast"],
            parameters["gradient_magnitude"], parameters["gradient_direction_degrees_effective"],
        )
        operations.append({"family": "illumination", "parameters": {
            key: parameters[key] for key in (
                "brightness", "contrast", "gradient_magnitude",
                "gradient_direction_degrees_effective", "gradient_direction_degrees_base",
            )
        }, "formula": "linear_brightness_then_midpoint_contrast_then_board_normalized_gradient"})
    if variant in ("v04_quality", "v05_composite"):
        linear, blur_parameters = _gaussian_blur(linear, parameters["blur_sigma_px"])
        operations.append({"family": "gaussian_blur", "parameters": blur_parameters})
        rng = _rng(_key(puzzle_id, variant, attempt, "noise_field"), seed_map)
        linear, _ = _add_noise(linear, parameters["noise_sigma"], rng)
        operations.append({"family": "noise", "parameters": {
            "distribution": "normal_mean_0", "sigma_linear_rgb": parameters["noise_sigma"],
            "channels": "shared_per_pixel_across_rgb",
        }})
    if variant in ("v03_illumination", "v04_quality", "v05_composite"):
        if not np.isfinite(linear).all():
            return clean_image, annotation, {"parameters": parameters, "parameter_seeds_u64_hex": seed_map,
                                            "rejection_reason": "non_finite_photometric_values"}
        linear = np.clip(linear, 0.0, 1.0)
        final_rgb = _linear_to_sRGB(linear)
    else:
        final_rgb = np.asarray(image, dtype=np.uint8).copy()
    codec_version = None
    if variant in ("v04_quality", "v05_composite"):
        final_rgb, codec_version = _jpeg_roundtrip(final_rgb, parameters["jpeg_quality"])
        operations.append({"family": "jpeg_roundtrip", "parameters": {
            "quality": parameters["jpeg_quality"], "subsampling": "4:4:4",
            "codec": "Pillow JPEG", "codec_version": codec_version,
        }})
    image = Image.fromarray(final_rgb, mode="RGB")
    try:
        _update_ink_boxes_and_check(annotation, digit_mask, grid_mask)
    except ValueError as exc:
        return clean_image, annotation, {
            "parameters": parameters,
            "parameter_seeds_u64_hex": seed_map,
            "rejection_reason": f"digit_or_grid_visibility:{exc}",
        }
    parameters["codec_version"] = codec_version
    parameters["operation_order"] = [operation["family"] for operation in operations]
    parameters["warp"] = {
        "performed": geometric, "api": "cv2.warpPerspective" if geometric else None,
        "interpolation": "INTER_LINEAR" if geometric else None,
        "border_mode": "BORDER_CONSTANT_WHITE" if geometric else None,
        "supersampled_size_px": [HI_SIZE, HI_SIZE],
        "downsampling": "Pillow.Image.Resampling.LANCZOS",
        "downsampling_passes": 1,
    }
    parameters["finite_output"] = bool(np.isfinite(np.asarray(image)).all())
    parameters["output_intensity_min"] = int(np.asarray(image).min())
    parameters["output_intensity_max"] = int(np.asarray(image).max())
    _validate_annotation(annotation, puzzle)
    annotation["variant_id"] = variant
    annotation["image_id"] = f"{puzzle_id.lower()}__{variant}__{font_id}"
    annotation["image_path"] = f"images/{annotation['image_id']}.png"
    annotation["renderer"]["version"] = "stage4b-augmentation-v1"
    annotation["renderer"]["configuration_version"] = AUGMENTATION_CONFIG_VERSION
    annotation["renderer"]["augmentation_seed_schema"] = {
        "schema_name": AUGMENTATION_SCHEMA_NAME,
        "schema_version": AUGMENTATION_SCHEMA_VERSION,
        "namespace": AUGMENTATION_NAMESPACE,
        "seed_derivation": "first_8_sha256_bytes_big_endian_unsigned",
        "bit_generator": "NumPy.PCG64",
    }
    annotation["renderer"]["opencv_warp"] = parameters["warp"]
    annotation["renderer"]["crop_policy"] = {
        "version": CROP_POLICY_VERSION,
        "inset_px": INNER_CROP_INSET,
        "base_crop_dimensions_px": [CELL_PITCH - 2 * INNER_CROP_INSET] * 2,
        "bounds_semantics": "edge-coordinate_half-open",
    }
    annotation["geometry"]["digit_mask_support_threshold"] = ">0 after linear warp and LANCZOS downsample"
    annotation["applied_augmentations"] = operations
    annotation["augmentation"] = {
        "augmentation_master_seed": AUGMENTATION_MASTER_SEED,
        "configuration_version": AUGMENTATION_CONFIG_VERSION,
        "attempt_index": attempt,
        "max_attempts_per_image": RETRY_LIMIT,
        "sampled_parameters": parameters,
        "parameter_seeds_u64_hex": dict(sorted(seed_map.items())),
    }
    image_bytes = _encode_png(image)
    annotation["image"]["sha256"] = hashlib.sha256(image_bytes).hexdigest()
    if annotation["image"]["sha256"] != hashlib.sha256(_encode_png(image)).hexdigest():
        raise AssertionError("Saved PNG bytes do not match annotation image SHA-256")
    return image, annotation, {"parameters": parameters, "parameter_seeds_u64_hex": seed_map,
                              "rejection_reason": None}


def render_variant(
    *, puzzle_id: str, puzzle: str, split: str, font_id: str, variant_id: str,
    font_directory: Any = None, image_relpath: str | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Render one of the six paired views; invalid geometry retries deterministically."""
    if variant_id not in VARIANTS:
        raise ValueError(f"Unknown variant_id: {variant_id}")
    assigned = get_assignment(puzzle_id)
    if assigned.split != split or assigned.font_id != font_id:
        raise ValueError(
            f"Requested split/font ({split}/{font_id}) differs from pinned assignment "
            f"({assigned.split}/{assigned.font_id}) for {puzzle_id}"
        )
    if variant_id == "v00_clean":
        image, annotation = render_clean(
            puzzle_id=puzzle_id, puzzle=puzzle, split=split, font_id=font_id,
            font_directory=font_directory, image_relpath=image_relpath,
        )
        annotation["font_assignment"] = {
            "schema_name": FONT_ASSIGNMENT_SCHEMA,
            "schema_version": FONT_ASSIGNMENT_SCHEMA_VERSION,
            "namespace": "font-assignment-v1",
            "font_assignment_seed": FONT_ASSIGNMENT_SEED,
            "font_assignment_version": FONT_ASSIGNMENT_VERSION,
            "font_id": font_id,
            "canonical_font_order": list(ASSIGNMENT_FONT_ORDER),
            "within_split_rank": assigned.rank,
            "assignment_sha256": font_assignment_digest(puzzle_id.lower()),
        }
        return image, annotation
    history = []
    for attempt in range(RETRY_LIMIT):
        image, annotation, outcome = _render_attempt(
            puzzle_id=puzzle_id, puzzle=puzzle, split=split, font_id=font_id,
            variant=variant_id, attempt=attempt, font_directory=font_directory,
        )
        history.append({
            "attempt_index": attempt,
            "parameters": outcome["parameters"],
            "parameter_seeds_u64_hex": outcome["parameter_seeds_u64_hex"],
            "rejection_reason": outcome["rejection_reason"],
        })
        if outcome["rejection_reason"] is None:
            annotation["augmentation"]["attempt_history"] = history
            annotation["font_assignment"] = {
                "schema_name": FONT_ASSIGNMENT_SCHEMA,
                "schema_version": FONT_ASSIGNMENT_SCHEMA_VERSION,
                "namespace": "font-assignment-v1",
                "font_assignment_seed": FONT_ASSIGNMENT_SEED,
                "font_assignment_version": FONT_ASSIGNMENT_VERSION,
                "font_id": font_id,
                "canonical_font_order": list(ASSIGNMENT_FONT_ORDER),
                "within_split_rank": assigned.rank,
                "assignment_sha256": font_assignment_digest(puzzle_id.lower()),
            }
            if image_relpath:
                annotation["image_path"] = image_relpath
            return image, annotation
    raise RuntimeError(f"All {RETRY_LIMIT} deterministic attempts failed for {puzzle_id}/{variant_id}: {history}")

