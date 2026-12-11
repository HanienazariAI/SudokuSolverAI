"""Prepare deterministic Stage 4C augmentation parameter records (no rendering)."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.font_assignment import (
    EXPECTED_COUNTS,
    FONT_ASSIGNMENT_SEED,
    FONT_ASSIGNMENT_VERSION,
    FONT_ORDER,
    assign_fonts,
    load_selection_manifest,
    validate_assignments,
)
from src.geometry import transform_edge_points
from src.render_augmentations import RETRY_LIMIT, VARIANTS, _sample_parameters
from src.render_clean import BOARD_MAX, BOARD_MIN, CELL_PITCH, INNER_CROP_INSET, MANIFEST_SHA256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = PROJECT_ROOT / "metadata/manifests/sudoku-2000-selection.csv"
ASSIGNMENT_MANIFEST = PROJECT_ROOT / "metadata/manifests/sudoku-2000-font-assignments.csv"
OUTPUT_MANIFEST = PROJECT_ROOT / "metadata/manifests/stage4c-train-augmentation-parameters.jsonl.gz"
PARAMETER_VARIANTS = VARIANTS[1:]
ATTEMPTS = tuple(range(RETRY_LIMIT))


def _quad(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def base_geometry() -> dict[str, Any]:
    """Rebuild the approved clean edge-coordinate geometry without rendering."""
    grid = [
        [[float(BOARD_MIN + CELL_PITCH * c), float(BOARD_MIN + CELL_PITCH * r)] for c in range(10)]
        for r in range(10)
    ]
    cells = []
    for row in range(9):
        for column in range(9):
            x0 = float(BOARD_MIN + CELL_PITCH * column)
            y0 = float(BOARD_MIN + CELL_PITCH * row)
            x1, y1 = x0 + CELL_PITCH, y0 + CELL_PITCH
            cells.append({
                "row": row + 1,
                "column": column + 1,
                "cell_quad_final_px": _quad(x0, y0, x1, y1),
                "inner_crop_quad_final_px": _quad(
                    x0 + INNER_CROP_INSET, y0 + INNER_CROP_INSET,
                    x1 - INNER_CROP_INSET, y1 - INNER_CROP_INSET,
                ),
            })
    return {
        "board_quad_final_px": _quad(BOARD_MIN, BOARD_MIN, BOARD_MAX, BOARD_MAX),
        "grid_intersections_final_px": grid,
        "cells": cells,
    }


def geometry_preflight(matrix: Any, geometry: dict[str, Any], perspective: dict[str, Any] | None) -> str | None:
    """Vectorized equivalent of the renderer's geometric validity checks."""
    H = np.asarray(matrix, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-12:
        return "non_finite_or_singular_homography"
    if perspective and max(perspective["corner_displacement_norms_px"], default=0.0) > 18.0 + 1e-6:
        return "corner_displacement_exceeds_18px"
    quads = [geometry["board_quad_final_px"]]
    for cell in geometry["cells"]:
        quads.extend((cell["cell_quad_final_px"], cell["inner_crop_quad_final_px"]))
    quad_array = np.asarray(quads, dtype=np.float64)
    grid = np.asarray(geometry["grid_intersections_final_px"], dtype=np.float64).reshape(-1, 2)
    board = np.asarray(geometry["board_quad_final_px"], dtype=np.float64)
    points = np.concatenate((quad_array.reshape(-1, 2), grid), axis=0)
    try:
        mapped = transform_edge_points(H, points)
    except ValueError:
        return "geometry_maps_to_projective_horizon"
    if not np.isfinite(mapped).all() or np.any(mapped < -1e-7) or np.any(mapped > 512.0 + 1e-7):
        return "geometry_out_of_bounds"
    mapped_quads = mapped[: len(quad_array) * 4].reshape(-1, 4, 2)
    edges = np.roll(mapped_quads, -1, axis=1) - mapped_quads
    turns = edges[:, :, 0] * np.roll(edges, -1, axis=1)[:, :, 1] - edges[:, :, 1] * np.roll(edges, -1, axis=1)[:, :, 0]
    areas = 0.5 * np.abs(np.sum(
        mapped_quads[:, :, 0] * np.roll(mapped_quads[:, :, 1], -1, axis=1)
        - np.roll(mapped_quads[:, :, 0], -1, axis=1) * mapped_quads[:, :, 1], axis=1
    ))
    if np.any(turns <= 1e-7) or np.any(areas <= 1e-7):
        return "invalid_or_degenerate_quad"
    # The homography denominator is linear over the convex board. Equal nonzero
    # signs at all four corners rule out a projective horizon crossing its interior.
    denominators = (H[2, :2] @ board.T) + H[2, 2]
    if np.any(np.abs(denominators) < 1e-12) or not (np.all(denominators > 0) or np.all(denominators < 0)):
        return "projective_horizon_crosses_board"
    return None


def verify_assignment_manifest(assignments: list[Any]) -> str:
    raw = ASSIGNMENT_MANIFEST.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with ASSIGNMENT_MANIFEST.open("r", encoding="utf-8", newline="") as stream:
        saved = {row["puzzle_id"]: row for row in csv.DictReader(stream)}
    if len(saved) != 2000:
        raise ValueError(f"Expected 2,000 assignment rows, found {len(saved)}")
    expected = {item.puzzle_id: item for item in assignments}
    for puzzle_id, item in expected.items():
        row = saved.get(puzzle_id)
        if row is None or row["split"] != item.split or row["font_id"] != item.font_id:
            raise ValueError(f"Font-assignment manifest mismatch for {puzzle_id}")
        if row["assignment_sha256"] != item.assignment_sha256:
            raise ValueError(f"Font-assignment digest mismatch for {puzzle_id}")
        if row["source_selection_manifest_sha256"] != MANIFEST_SHA256:
            raise ValueError("Font-assignment manifest references a different source manifest")
    return digest


def build_records(rows: Iterable[dict[str, str]], assignment_by_id: dict[str, Any]) -> list[dict[str, Any]]:
    geometry = base_geometry()
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for row in rows:
        puzzle_id = row["puzzle_id"]
        assignment = assignment_by_id[puzzle_id]
        if row["split"] != "train" or assignment.split != "train":
            continue
        for variant_id in PARAMETER_VARIANTS:
            for attempt_index in ATTEMPTS:
                parameters, seeds = _sample_parameters(puzzle_id, variant_id, attempt_index)
                matrix = parameters["source_to_final_edge_matrix"]
                H = np.asarray(matrix, dtype=np.float64)
                perspective = parameters.get("perspective")
                reason = geometry_preflight(H, geometry, perspective)
                key = (puzzle_id, variant_id, attempt_index)
                if key in seen:
                    raise ValueError(f"Duplicate parameter record key: {key}")
                seen.add(key)
                records.append({
                    "schema_name": "stage4c-augmentation-parameter-record",
                    "schema_version": 1,
                    "puzzle_id": puzzle_id,
                    "split": "train",
                    "font_id": assignment.font_id,
                    "font_assignment_sha256": assignment.assignment_sha256,
                    "font_assignment_seed": FONT_ASSIGNMENT_SEED,
                    "font_assignment_version": FONT_ASSIGNMENT_VERSION,
                    "variant_id": variant_id,
                    "attempt_index": attempt_index,
                    "source_selection_manifest_sha256": MANIFEST_SHA256,
                    "parameters": parameters,
                    "parameter_seeds_u64_hex": seeds,
                    "geometry_preflight": {
                        "status": "pass" if reason is None else "fail",
                        "reason": reason,
                    },
                    "rendered_or_pixel_qc": False,
                })
    records.sort(key=lambda record: (record["puzzle_id"], record["variant_id"], record["attempt_index"]))
    return records


def validate_records(records: list[dict[str, Any]], train_ids: set[str]) -> dict[str, int]:
    expected_n = 1600 * len(PARAMETER_VARIANTS) * len(ATTEMPTS)
    keys = {(r["puzzle_id"], r["variant_id"], r["attempt_index"]) for r in records}
    if len(records) != expected_n or len(keys) != expected_n:
        raise ValueError(f"Expected {expected_n} unique records, found {len(records)} / {len(keys)}")
    if {r["puzzle_id"] for r in records} != train_ids:
        raise ValueError("Parameter schedule does not cover exactly the Train IDs")
    expected_keys = {
        (puzzle_id, variant, attempt)
        for puzzle_id in train_ids
        for variant in PARAMETER_VARIANTS
        for attempt in ATTEMPTS
    }
    if keys != expected_keys:
        raise ValueError("Schedule does not contain the full puzzle × variant × retry product")
    if any(r["split"] != "train" or r["rendered_or_pixel_qc"] for r in records):
        raise ValueError("Non-Train record or rendered/QC status found")
    if any(r["geometry_preflight"]["status"] != "pass" for r in records):
        failures = [r for r in records if r["geometry_preflight"]["status"] != "pass"]
        raise ValueError(f"Geometry preflight failures: {len(failures)}; first={failures[0]}")
    counts = {variant: sum(r["variant_id"] == variant for r in records) for variant in PARAMETER_VARIANTS}
    if any(counts[v] != 1600 * len(ATTEMPTS) for v in PARAMETER_VARIANTS):
        raise ValueError(f"Unexpected per-variant record counts: {counts}")
    return counts


def write_deterministic_gzip(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="stage4c-params-", suffix=".jsonl.gz", delete=False) as raw:
            temporary_path = Path(raw.name)
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=9) as stream:
                for record in records:
                    line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    stream.write(line.encode("utf-8") + b"\n")
        if output_path.exists():
            if hashlib.sha256(output_path.read_bytes()).digest() != hashlib.sha256(temporary_path.read_bytes()).digest():
                raise ValueError(f"Existing manifest differs from deterministic regeneration: {output_path}")
            return
        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    rows = load_selection_manifest(SOURCE_MANIFEST)
    assignments = assign_fonts(rows)
    split_font_counts = validate_assignments(assignments)
    assignment_sha256 = verify_assignment_manifest(assignments)
    train_rows = [row for row in rows if row["split"] == "train"]
    assignment_by_id = {item.puzzle_id: item for item in assignments}
    train_ids = {row["puzzle_id"] for row in train_rows}
    records = build_records(train_rows, assignment_by_id)
    variant_counts = validate_records(records, train_ids)
    write_deterministic_gzip(records, OUTPUT_MANIFEST)
    output_hash = hashlib.sha256(OUTPUT_MANIFEST.read_bytes()).hexdigest()
    print(json.dumps({
        "source_selection_manifest_sha256": MANIFEST_SHA256,
        "font_assignment_manifest_sha256": assignment_sha256,
        "font_counts": split_font_counts["train"],
        "train_puzzles": len(train_ids),
        "variants": list(PARAMETER_VARIANTS),
        "attempt_indices": list(ATTEMPTS),
        "record_count": len(records),
        "variant_attempt_record_counts": variant_counts,
        "geometry_preflight_failures": 0,
        "rendered_images": 0,
        "output_path": str(OUTPUT_MANIFEST.relative_to(PROJECT_ROOT)),
        "output_bytes": OUTPUT_MANIFEST.stat().st_size,
        "output_sha256": output_hash,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
