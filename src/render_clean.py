"""Deterministic v00_clean Sudoku image and annotation renderer."""

from __future__ import annotations

import hashlib
import json
import platform
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

from src.geometry import transform_edge_points


FINAL_SIZE = 512
SUPERSAMPLE = 2
HI_SIZE = FINAL_SIZE * SUPERSAMPLE
BOARD_MIN = 31
BOARD_MAX = 481
CELL_PITCH = 50
INNER_CROP_INSET = 4
CROP_POLICY_VERSION = "inner-cell-crop-v2"
FONT_SIZE_FINAL_PX = 28
PAPER_RGB = (255, 255, 255)
INK_RGB = (0, 0, 0)
VARIANT_ID = "v00_clean"
SCHEMA_NAME = "sudoku-image-annotation"
SCHEMA_VERSION = 1
RENDERER_NAME = "sudoku-vision-clean-renderer"
RENDERER_VERSION = "stage4a-clean-v1"
CONFIG_VERSION = "v00-clean-config-v1"
COORDINATE_CONVENTION = "continuous_pixel_edge_coordinates"
CORNER_ORDER = ("TL", "TR", "BR", "BL")
MANIFEST_SHA256 = "60eaf2fcda40fe123f425288bd26fca841f5023136178dda340f00c4a2e19056"


@dataclass(frozen=True)
class FontSpec:
    font_id: str
    filename: str
    sha256: str
    source_url: str
    license_file: str
    family_label: str
    axes: tuple[tuple[str, int], ...] = ()


FONT_SPECS: dict[str, FontSpec] = {
    "roboto": FontSpec(
        "roboto",
        "Roboto[wdth,wght].ttf",
        "d7598e12c5dbef095ff8272cfc55da0250bd07fbdecbac8a530b9b277872a134",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/Roboto%5Bwdth%2Cwght%5D.ttf",
        "OFL-Roboto.txt",
        "Roboto",
        (("Weight", 400), ("Width", 100)),
    ),
    "liberation_serif": FontSpec(
        "liberation_serif",
        "LiberationSerif-Regular.ttf",
        "058ea80864aef09a23f45cbec2bb5400bc3dfbdea01c3f10538a21fcb497fb74",
        "https://github.com/liberationfonts/liberation-fonts/files/7261482/liberation-fonts-ttf-2.1.5.tar.gz",
        "LiberationSerif-Regular.ttf.LICENSE",
        "Liberation Serif",
    ),
    "dejavu_sans_mono": FontSpec(
        "dejavu_sans_mono",
        "DejaVuSansMono.ttf",
        "b4a6c3e4faab8773f4ff761d56451646409f29abedd68f05d38c2df667d3c582",
        "https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.zip",
        "DejaVuSansMono.ttf.LICENSE",
        "DejaVu Sans Mono",
    ),
}


def default_font_directory() -> Path:
    return Path(__file__).resolve().parents[1] / ".venv" / "font-audit-resources" / "verified"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _font_for_render(font_spec: FontSpec, font_directory: Path) -> tuple[ImageFont.FreeTypeFont, bytes]:
    path = font_directory / font_spec.filename
    data = path.read_bytes()
    digest = _sha256(data)
    if digest != font_spec.sha256:
        raise ValueError(f"Font SHA-256 mismatch for {font_spec.font_id}: {digest}")
    font = ImageFont.truetype(str(path), FONT_SIZE_FINAL_PX * SUPERSAMPLE)
    if font_spec.axes:
        # Pillow/FreeType reports this Roboto file's axis order as Weight, Width.
        font.set_variation_by_axes([value for _, value in font_spec.axes])
    return font, data


def _edge(v: int | float) -> float:
    return float(v)


def _quad(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    """Return an edge-coordinate quadrilateral ordered TL, TR, BR, BL."""
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _grid_intersections() -> list[list[list[float]]]:
    points = [
        [[_edge(BOARD_MIN + CELL_PITCH * c), _edge(BOARD_MIN + CELL_PITCH * r)] for c in range(10)]
        for r in range(10)
    ]
    return points


def _centered_stroke(pixels: np.ndarray, center: int, width: int, start: int, stop: int, vertical: bool) -> None:
    """Paint one half-open stroke rectangle; repeated intersections are idempotent."""
    low = center - width // 2
    high = low + width
    if vertical:
        pixels[start:stop, low:high] = INK_RGB
    else:
        pixels[low:high, start:stop] = INK_RGB


def _draw_grid() -> np.ndarray:
    pixels = np.full((HI_SIZE, HI_SIZE, 3), PAPER_RGB, dtype=np.uint8)
    start = BOARD_MIN * SUPERSAMPLE
    stop = BOARD_MAX * SUPERSAMPLE

    # Interior paths are centered on their approved edge coordinates.
    for i in range(1, 9):
        width = 6 if i in (3, 6) else 2
        center = (BOARD_MIN + CELL_PITCH * i) * SUPERSAMPLE
        _centered_stroke(pixels, center, width, start, stop, vertical=True)
        _centered_stroke(pixels, center, width, start, stop, vertical=False)

    # The user's explicit containment requirement makes the border's outer edge
    # coincide with the board boundary; its 6 px rectangle is centered 3 px inward.
    border = 6
    for left in (start, stop - border):
        pixels[start:stop, left:left + border] = INK_RGB
    for top in (start, stop - border):
        pixels[top:top + border, start:stop] = INK_RGB
    return pixels


def _cell_bounds(row: int, column: int) -> tuple[float, float, float, float]:
    x0 = float(BOARD_MIN + CELL_PITCH * column)
    y0 = float(BOARD_MIN + CELL_PITCH * row)
    return x0, y0, x0 + CELL_PITCH, y0 + CELL_PITCH


def _render_digit_mask(puzzle: str, font: ImageFont.FreeTypeFont) -> np.ndarray:
    mask = Image.new("L", (HI_SIZE, HI_SIZE), 0)
    draw = ImageDraw.Draw(mask)
    for index, value in enumerate(puzzle):
        if value == "0":
            continue
        row, column = divmod(index, 9)
        x0, y0, x1, y1 = _cell_bounds(row, column)
        center_x = (x0 + x1) * SUPERSAMPLE / 2
        center_y = (y0 + y1) * SUPERSAMPLE / 2
        bbox = draw.textbbox((0, 0), value, font=font)
        text_x = center_x - (bbox[0] + bbox[2]) / 2
        text_y = center_y - (bbox[1] + bbox[3]) / 2
        draw.text((text_x, text_y), value, fill=255, font=font)

    return np.asarray(mask, dtype=np.uint8)


def render_clean_supersampled(puzzle: str, font: ImageFont.FreeTypeFont) -> tuple[Image.Image, np.ndarray]:
    """Build the shared Stage 4A source raster and digit provenance mask at 2x."""
    high_res_pixels = _draw_grid()
    digit_mask_hi = _render_digit_mask(puzzle, font)
    digit_layer = Image.new("RGB", (HI_SIZE, HI_SIZE), PAPER_RGB)
    digit_layer.paste(INK_RGB, mask=Image.fromarray(digit_mask_hi, mode="L"))
    high_res = Image.fromarray(high_res_pixels, mode="RGB")
    high_res = Image.composite(digit_layer, high_res, Image.fromarray(digit_mask_hi, mode="L"))
    return high_res, digit_mask_hi


def _half_open_bbox(box: tuple[int, int, int, int] | None) -> dict[str, float | str] | None:
    if box is None:
        return None
    left, top, right, bottom = box
    return {
        "x_min_inclusive": float(left),
        "y_min_inclusive": float(top),
        "x_max_exclusive": float(right),
        "y_max_exclusive": float(bottom),
        "semantics": "half_open_pixel_edge_bounds",
    }


def render_clean(
    *,
    puzzle_id: str,
    puzzle: str,
    split: str,
    font_id: str,
    font_directory: Path | None = None,
    image_relpath: str | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Render one validated source puzzle as a deterministic clean RGB PNG image."""
    if len(puzzle) != 81 or any(ch not in "0123456789" for ch in puzzle):
        raise ValueError("puzzle must contain exactly 81 characters from 0 through 9")
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {split}")
    if re.fullmatch(r"[0-9a-fA-F]{64}", puzzle_id) is None:
        raise ValueError("puzzle_id must be a 64-character hexadecimal identifier")
    if font_id not in FONT_SPECS:
        raise ValueError(f"Unknown font_id: {font_id}")

    spec = FONT_SPECS[font_id]
    directory = font_directory or default_font_directory()
    font, font_bytes = _font_for_render(spec, directory)
    high_res, digit_mask_hi = render_clean_supersampled(puzzle, font)
    image = high_res.resize((FINAL_SIZE, FINAL_SIZE), Image.Resampling.LANCZOS)

    # LANCZOS has a finite ringing footprint. Keep final pixels outside the
    # geometric board domain paper-white so the outer border cannot leak outward.
    final_pixels = np.asarray(image).copy()
    final_pixels[:BOARD_MIN, :, :] = PAPER_RGB
    final_pixels[BOARD_MAX:, :, :] = PAPER_RGB
    final_pixels[:, :BOARD_MIN, :] = PAPER_RGB
    final_pixels[:, BOARD_MAX:, :] = PAPER_RGB
    image = Image.fromarray(final_pixels, mode="RGB")
    digit_mask_final = Image.fromarray(digit_mask_hi, mode="L").resize(
        (FINAL_SIZE, FINAL_SIZE), Image.Resampling.LANCZOS
    )
    digit_mask_pixels = np.asarray(digit_mask_final)

    grid = _grid_intersections()
    identity = np.eye(3, dtype=np.float64)
    cells: list[dict[str, Any]] = []
    for index, char in enumerate(puzzle):
        row0, col0 = divmod(index, 9)
        x0, y0, x1, y1 = _cell_bounds(row0, col0)
        crop_x0, crop_y0 = x0 + INNER_CROP_INSET, y0 + INNER_CROP_INSET
        crop_x1, crop_y1 = x1 - INNER_CROP_INSET, y1 - INNER_CROP_INSET
        final_box = None
        if char != "0":
            crop_left, crop_top = int(crop_x0), int(crop_y0)
            crop_right, crop_bottom = int(crop_x1), int(crop_y1)
            support = digit_mask_pixels[crop_top:crop_bottom, crop_left:crop_right] > 0
            yy, xx = np.nonzero(support)
            if len(xx) == 0:
                raise ValueError(f"No final visible ink for cell {row0 + 1},{col0 + 1}")
            final_box = (
                int(xx.min()) + crop_left,
                int(yy.min()) + crop_top,
                int(xx.max()) + crop_left + 1,
                int(yy.max()) + crop_top + 1,
            )
            left, top, right, bottom = final_box
            clearance = min(left - x0, top - y0, x1 - right, y1 - bottom)
            if clearance < 4:
                raise ValueError(f"Digit in cell {row0 + 1},{col0 + 1} violates the proposed 4 px clearance")

        cells.append({
            "row": row0 + 1,
            "column": col0 + 1,
            "label": int(char),
            "is_blank": char == "0",
            "cell_center_final_px": [(x0 + x1) / 2, (y0 + y1) / 2],
            "cell_quad_final_px": _quad(x0, y0, x1, y1),
            "inner_crop_quad_final_px": _quad(crop_x0, crop_y0, crop_x1, crop_y1),
            "inner_crop_bounds_final_px": {
                "x_min_inclusive": crop_x0,
                "y_min_inclusive": crop_y0,
                "x_max_exclusive": crop_x1,
                "y_max_exclusive": crop_y1,
            },
            "digit_ink_bbox_final_px": _half_open_bbox(final_box),
        })

    image_bytes = _encode_png(image)
    puzzle_tag = puzzle_id.lower()
    image_id = f"{puzzle_tag}__{VARIANT_ID}__{font_id}"
    board = _quad(BOARD_MIN, BOARD_MIN, BOARD_MAX, BOARD_MAX)
    annotation: dict[str, Any] = {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "image_id": image_id,
        "image_path": image_relpath or f"images/{image_id}.png",
        "puzzle_id": puzzle_tag,
        "split": split,
        "variant_id": VARIANT_ID,
        "puzzle": puzzle,
        "image": {
            "width": FINAL_SIZE,
            "height": FINAL_SIZE,
            "mode": "RGB",
            "format": "PNG",
            "sha256": _sha256(image_bytes),
        },
        "renderer": {
            "name": RENDERER_NAME,
            "version": RENDERER_VERSION,
            "configuration_version": CONFIG_VERSION,
            "crop_policy": {
                "version": CROP_POLICY_VERSION,
                "inset_px": INNER_CROP_INSET,
                "base_crop_dimensions_px": [
                    CELL_PITCH - 2 * INNER_CROP_INSET,
                    CELL_PITCH - 2 * INNER_CROP_INSET,
                ],
                "bounds_semantics": "edge-coordinate_half-open",
            },
            "python_version": platform.python_version(),
            "pillow_version": PIL.__version__,
            "opencv_version": cv2.__version__,
            "supersampling_factor": SUPERSAMPLE,
            "downsampling": "Pillow.Image.Resampling.LANCZOS",
            "downsampling_passes": 1,
            "grid_rasterization": "centered_half_open_filled_rectangles",
            "outer_border_policy": "inward_and_clipped_to_board_edge",
            "background_rgb": list(PAPER_RGB),
            "ink_rgb": list(INK_RGB),
            "font": {
                "font_id": spec.font_id,
                "family": spec.family_label,
                "filename": spec.filename,
                "sha256": _sha256(font_bytes),
                "source_url": spec.source_url,
                "license_file": spec.license_file,
                "variation_axes": {name: value for name, value in spec.axes},
                "size_final_px": FONT_SIZE_FINAL_PX,
                "size_supersampled_px": FONT_SIZE_FINAL_PX * SUPERSAMPLE,
            },
        },
        "geometry": {
            "coordinate_convention": COORDINATE_CONVENTION,
            "corner_order": list(CORNER_ORDER),
            "polygon_semantics": "vertices_follow_TL_TR_BR_BL; polygon interior is left/top inclusive and right/bottom exclusive in local cell coordinates",
            "crop_region_semantics": "edge-coordinate half-open rectangle [x_min,x_max) x [y_min,y_max)",
            "canvas_dimensions_px": [FINAL_SIZE, FINAL_SIZE],
            "board_quad_final_px": board,
            "grid_intersections_final_px": grid,
            "source_to_final_edge_matrix": identity.tolist(),
            "cells": cells,
        },
        "source_selection_manifest_sha256": MANIFEST_SHA256,
        "applied_augmentations": [],
    }
    _validate_annotation(annotation, puzzle)
    # Validate that the renderer's bytes and annotation hash agree before returning.
    if _sha256(image_bytes) != annotation["image"]["sha256"]:
        raise AssertionError("Image hash mismatch")
    return image, annotation


def _encode_png(image: Image.Image) -> bytes:
    from io import BytesIO

    stream = BytesIO()
    image.save(stream, format="PNG", optimize=False, compress_level=9)
    return stream.getvalue()


def save_render(image: Image.Image, annotation: dict[str, Any], image_path: Path, annotation_path: Path) -> None:
    """Write deterministic PNG and JSON sidecar files."""
    import hashlib

    image_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(image_path, format="PNG", optimize=False, compress_level=9)
    actual_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    if actual_hash != annotation.get("image", {}).get("sha256"):
        raise AssertionError("Saved PNG bytes do not match the annotation image SHA-256")
    serialized = json.dumps(annotation, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    annotation_path.write_text(serialized, encoding="utf-8", newline="\n")


def _validate_annotation(annotation: dict[str, Any], puzzle: str) -> None:
    if annotation.get("schema_name") != SCHEMA_NAME or annotation.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported annotation schema")
    if annotation.get("puzzle") != puzzle:
        raise ValueError("Annotation puzzle does not match source")
    cells = annotation.get("geometry", {}).get("cells", [])
    if len(cells) != 81:
        raise ValueError("Annotation must contain exactly 81 cells")
    observed = []
    for index, cell in enumerate(cells):
        row, column = divmod(index, 9)
        if cell.get("row") != row + 1 or cell.get("column") != column + 1:
            raise ValueError("Cells must be uniquely ordered row-major")
        label = cell.get("label")
        if label != int(puzzle[index]) or cell.get("is_blank") != (puzzle[index] == "0"):
            raise ValueError(f"Annotation label mismatch at cell {index}")
        if (puzzle[index] == "0") != (cell.get("digit_ink_bbox_final_px") is None):
            raise ValueError(f"Blank/ink geometry mismatch at cell {index}")
        observed.append(str(label))
    if "solution" in annotation or "solution" in annotation.get("renderer", {}):
        raise ValueError("Solution values must not be serialized as image labels")
    if "".join(observed) != puzzle:
        raise ValueError("Row-major annotation labels do not reconstruct the source puzzle")


def transform_cell_corners(matrix_edge: np.ndarray, quad: list[list[float]]) -> list[list[float]]:
    """Utility reserved for later geometry tests; no augmentation is implemented here."""
    return transform_edge_points(matrix_edge, np.asarray(quad, dtype=np.float64)).tolist()
