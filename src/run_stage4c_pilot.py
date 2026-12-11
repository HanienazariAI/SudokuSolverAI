"""Render and automatically audit the authorized 600-image Stage 4C Pilot."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

from src.font_assignment import (
    FONT_ASSIGNMENT_NAMESPACE, FONT_ASSIGNMENT_SEED, FONT_ASSIGNMENT_VERSION,
    FONT_ORDER as ASSIGNMENT_FONT_ORDER, SCHEMA_NAME as FONT_SCHEMA_NAME,
    SCHEMA_VERSION as FONT_SCHEMA_VERSION, assign_fonts, load_selection_manifest,
)
from src.prepare_stage4c_parameters import OUTPUT_MANIFEST as PARAMETER_MANIFEST, SOURCE_MANIFEST
from src.render_augmentations import RETRY_LIMIT, VARIANTS, _encode_png, render_variant
from src.render_clean import (
    CROP_POLICY_VERSION, FINAL_SIZE, FONT_SPECS, INNER_CROP_INSET, MANIFEST_SHA256,
    default_font_directory, render_clean, save_render,
)

ROOT = Path(__file__).resolve().parents[1]
SELECTION_MANIFEST = ROOT / "metadata/manifests/sudoku-pilot-100-selection.csv"
OUTPUT = ROOT / "data/synthetic/pilot-stage4c-crop-v2"
RUN_ID = "stage4c-pilot-crop-v2"
EXPECTED_SELECTION_SHA256 = "573f8f4a747246f423370e1a682dc6aef8373082b46b2932d46f9c00e5f0658d"
EXPECTED_PARAMETER_SHA256 = "38dc0a88a07e10dbc2a085d684d84c341e91d6abc0e09e845286152d6a3d3c9a"
FONT_ORDER = ("roboto", "liberation_serif", "dejavu_sans_mono")
DIAGNOSTIC_DARKER_THAN_MEDIAN = 20


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def contains_expected(actual: Any, expected: Any) -> bool:
    """Require every immutable sampled field while allowing renderer-derived metadata."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and contains_expected(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(contains_expected(a, e) for a, e in zip(actual, expected))
    return actual == expected


def read_parameter_records(selected_ids: set[str]) -> dict[tuple[str, str, int], dict[str, Any]]:
    records: dict[tuple[str, str, int], dict[str, Any]] = {}
    with gzip.open(PARAMETER_MANIFEST, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["puzzle_id"] not in selected_ids:
                continue
            key = (row["puzzle_id"], row["variant_id"], row["attempt_index"])
            if key in records:
                raise ValueError(f"Duplicate augmentation parameter record: {key}")
            if row["split"] != "train" or row["source_selection_manifest_sha256"] != MANIFEST_SHA256:
                raise ValueError(f"Parameter provenance mismatch for {key}")
            if row["rendered_or_pixel_qc"] or row["geometry_preflight"]["status"] != "pass":
                raise ValueError(f"Unexpected pre-render status for {key}")
            records[key] = row
    expected = {
        (pid, variant, attempt)
        for pid in selected_ids
        for variant in VARIANTS[1:]
        for attempt in range(RETRY_LIMIT)
    }
    if set(records) != expected:
        raise ValueError(f"Parameter manifest coverage mismatch: expected {len(expected)}, found {len(records)}")
    return records


def transform_points(matrix: np.ndarray, points: Any) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((pts, np.ones(len(pts))))
    mapped = (matrix @ homogeneous.T).T
    if not np.isfinite(mapped).all() or np.any(np.abs(mapped[:, 2]) < 1e-12):
        raise ValueError("Projective transform maps coordinates to infinity")
    return mapped[:, :2] / mapped[:, 2:3]


def polygon_contains(poly: Any, points: Any, tolerance: float = 1e-5) -> bool:
    polygon = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    edges = np.roll(polygon, -1, axis=0) - polygon
    rel = pts[:, None, :] - polygon[None, :, :]
    crosses = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return bool(np.all(np.all(crosses >= -tolerance, axis=1) | np.all(crosses <= tolerance, axis=1)))


def geometry_issues(annotation: dict[str, Any], base: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    geo, base_geo = annotation["geometry"], base["geometry"]
    matrix = np.asarray(geo["source_to_final_edge_matrix"], dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(float(np.linalg.det(matrix))) < 1e-12:
        return ["invalid_transform_matrix"]

    def compare(path: str, source: Any, actual: Any) -> None:
        try:
            expected = transform_points(matrix, source)
            found = np.asarray(actual, dtype=np.float64).reshape(-1, 2)
            if expected.shape != found.shape or not np.allclose(expected, found, rtol=0, atol=1e-6):
                issues.append(path)
        except (ValueError, TypeError):
            issues.append(path)

    compare("board_corners", base_geo["board_quad_final_px"], geo["board_quad_final_px"])
    compare("grid_intersections", base_geo["grid_intersections_final_px"], geo["grid_intersections_final_px"])
    if len(geo.get("cells", [])) != 81:
        issues.append("cell_count")
        return issues
    for index, (source_cell, cell) in enumerate(zip(base_geo["cells"], geo["cells"])):
        for key in ("cell_center_final_px", "cell_quad_final_px", "inner_crop_quad_final_px"):
            compare(f"cell_{index}_{key}", source_cell[key], cell.get(key))
        crop = np.asarray(cell.get("inner_crop_quad_final_px", []), dtype=np.float64)
        if crop.shape == (4, 2):
            expected_bounds = {
                "x_min_inclusive": int(np.floor(crop[:, 0].min())),
                "y_min_inclusive": int(np.floor(crop[:, 1].min())),
                "x_max_exclusive": int(np.ceil(crop[:, 0].max())),
                "y_max_exclusive": int(np.ceil(crop[:, 1].max())),
            }
            actual_bounds = cell.get("inner_crop_bounds_final_px", {})
            if any(actual_bounds.get(k) != v for k, v in expected_bounds.items()):
                issues.append(f"cell_{index}_crop_bounds")
        else:
            issues.append(f"cell_{index}_crop_polygon")
    all_points = [np.asarray(geo["board_quad_final_px"], dtype=float).reshape(-1, 2),
                  np.asarray(geo["grid_intersections_final_px"], dtype=float).reshape(-1, 2)]
    all_points.extend(np.asarray(c["cell_quad_final_px"], dtype=float).reshape(-1, 2) for c in geo["cells"])
    if any(not np.isfinite(p).all() or np.any(p < -1e-6) or np.any(p > FINAL_SIZE + 1e-6) for p in all_points):
        issues.append("coordinates_out_of_bounds")
    if geo.get("corner_order") != ["TL", "TR", "BR", "BL"]:
        issues.append("corner_order")
    return issues


def crop_pixels(gray: np.ndarray, polygon: Any, bounds: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0 = int(bounds["x_min_inclusive"]), int(bounds["y_min_inclusive"])
    x1, y1 = int(bounds["x_max_exclusive"]), int(bounds["y_max_exclusive"])
    x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(gray.shape[1], x1), min(gray.shape[0], y1)
    if x1c <= x0c or y1c <= y0c:
        return np.empty((0, 0), dtype=np.uint8), np.empty((0, 0), dtype=bool)
    local = np.asarray(polygon, dtype=np.float64).reshape(4, 2).copy()
    local[:, 0] -= x0c + 0.5
    local[:, 1] -= y0c + 0.5
    mask = np.zeros((y1c - y0c, x1c - x0c), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(local).astype(np.int32), 1)
    return gray[y0c:y1c, x0c:x1c], mask.astype(bool)


def challenge_score(variant: str, annotation: dict[str, Any]) -> float:
    if variant == "v00_clean":
        return 0.0
    p = annotation.get("augmentation", {}).get("sampled_parameters", {})
    if variant == "v01_rotation":
        return abs(float(p.get("rotation_degrees", 0))) / 5.0
    if variant == "v02_perspective":
        return max(p.get("perspective", {}).get("corner_displacement_norms_px", [0])) / 18.0
    if variant == "v03_illumination":
        return min(1.0, abs(float(p.get("brightness", 1)-1))/.15 + abs(float(p.get("contrast", 1)-1))/.15 + float(p.get("gradient_magnitude", 0))/.15) / 3
    if variant == "v04_quality":
        return min(1.0, float(p.get("blur_sigma_px", 0)) + float(p.get("noise_sigma", 0)) * 255 / 4 + (95-int(p.get("jpeg_quality", 95))) / 20) / 3
    return float(p.get("severity_fraction", 0))


def make_contact_sheet(records: list[dict[str, Any]], kind: str, path: Path) -> None:
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    for font in FONT_ORDER:
        for variant in VARIANTS:
            candidates = [r for r in records if r["font_id"] == font and r["variant_id"] == variant]
            if not candidates:
                selected[(font, variant)] = {"missing": True, "puzzle_id": "NO OUTPUT", "font_id": font,
                                             "variant_id": variant, "attempt_index": -1, "challenge_score": 0.0}
                continue
            candidates.sort(key=lambda r: (r["challenge_score"], r["puzzle_id"]))
            index = len(candidates) // 2 if kind == "representative" else len(candidates) - 1
            selected[(font, variant)] = candidates[index]
    tile_w, tile_h, image_h, header_h = 350, 320, 280, 40
    sheet = Image.new("RGB", (tile_w * len(FONT_ORDER), tile_h * len(VARIANTS)), (238, 238, 238))
    draw = ImageDraw.Draw(sheet)
    for row, variant in enumerate(VARIANTS):
        for col, font in enumerate(FONT_ORDER):
            item = selected[(font, variant)]
            x, y = col * tile_w, row * tile_h
            label = f"{font} | {variant} | {item['puzzle_id'][:10]}"
            draw.text((x + 5, y + 4), label, fill=(0, 0, 0))
            draw.text((x + 5, y + 20), f"attempt={item['attempt_index']} score={item['challenge_score']:.3f}", fill=(35, 35, 35))
            if item.get("missing"):
                draw.rectangle((x + 10, y + header_h, x + tile_w - 10, y + header_h + image_h), fill=(255, 230, 230))
                draw.text((x + 120, y + header_h + image_h//2), "MISSING", fill=(180, 0, 0))
            else:
                with Image.open(ROOT / item["image_path"]) as im:
                    preview = im.convert("RGB").resize((image_h, image_h), Image.Resampling.LANCZOS)
                sheet.paste(preview, (x + (tile_w-image_h)//2, y + header_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, format="PNG", optimize=False, compress_level=9)


def main() -> None:
    started = time.perf_counter()
    for path, expected, label in (
        (SOURCE_MANIFEST, MANIFEST_SHA256, "source selection manifest"),
        (SELECTION_MANIFEST, EXPECTED_SELECTION_SHA256, "Pilot selection manifest"),
        (PARAMETER_MANIFEST, EXPECTED_PARAMETER_SHA256, "augmentation parameter manifest"),
    ):
        actual = sha256_bytes(path.read_bytes())
        if actual != expected:
            raise ValueError(f"{label} SHA-256 mismatch: {actual}; expected {expected}")
    font_dir = default_font_directory()
    for font_id, spec in FONT_SPECS.items():
        font_path = font_dir / spec.filename
        if not font_path.is_file() or sha256_bytes(font_path.read_bytes()) != spec.sha256:
            raise ValueError(f"Missing or hash-mismatched audited font: {font_path}")

    source_rows = load_selection_manifest(SOURCE_MANIFEST)
    source_by_id = {r["puzzle_id"]: r for r in source_rows}
    assignments = {a.puzzle_id: a for a in assign_fonts(source_rows)}
    with SELECTION_MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        selection = list(csv.DictReader(stream))
    if len(selection) != 100 or len({r["puzzle_id"] for r in selection}) != 100:
        raise ValueError("Selection manifest must contain exactly 100 unique puzzle IDs")
    if Counter(r["font_id"] for r in selection) != {"roboto": 34, "liberation_serif": 33, "dejavu_sans_mono": 33}:
        raise ValueError("Pilot font quotas do not match 34/33/33")
    selected_ids = {r["puzzle_id"] for r in selection}
    if any(r["split"] != "train" or r["puzzle_id"] not in source_by_id or source_by_id[r["puzzle_id"]]["split"] != "train" for r in selection):
        raise ValueError("Selection includes an unknown or non-Train puzzle")
    for row in selection:
        assignment = assignments[row["puzzle_id"]]
        if assignment.font_id != row["font_id"] or assignment.split != row["split"]:
            raise ValueError(f"Selection font/split disagrees with pinned assignment for {row['puzzle_id']}")
    parameter_records = read_parameter_records(selected_ids)

    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing Pilot output at {OUTPUT}; choose a new output directory explicitly."
        )
    (OUTPUT / "images").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "annotations").mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    base_annotations: dict[str, dict[str, Any]] = {}
    retry_counts: Counter[tuple[str, int]] = Counter()
    for selected_row in selection:
        pid = selected_row["puzzle_id"]
        source = source_by_id[pid]
        font_id = selected_row["font_id"]
        assignment = assignments[pid]
        base_img, base_ann = render_clean(
            puzzle_id=pid, puzzle=source["puzzle"], split="train", font_id=font_id,
            image_relpath=f"data/synthetic/pilot-stage4c/images/train/{font_id}/{pid}__v00_clean__{font_id}.png",
        )
        base_annotations[pid] = base_ann
        for variant in VARIANTS:
            image_relpath = f"data/synthetic/pilot-stage4c/images/train/{font_id}/{pid}__{variant}__{font_id}.png"
            image_path = ROOT / image_relpath
            annotation_path = ROOT / "data/synthetic/pilot-stage4c/annotations/train" / font_id / f"{pid}__{variant}__{font_id}.json"
            try:
                if variant == "v00_clean":
                    image, annotation = base_img.copy(), json.loads(json.dumps(base_ann))
                    annotation["font_assignment"] = {
                        "schema_name": FONT_SCHEMA_NAME,
                        "schema_version": FONT_SCHEMA_VERSION,
                        "namespace": FONT_ASSIGNMENT_NAMESPACE,
                        "font_assignment_seed": FONT_ASSIGNMENT_SEED,
                        "font_assignment_version": FONT_ASSIGNMENT_VERSION,
                        "font_id": font_id,
                        "canonical_font_order": list(ASSIGNMENT_FONT_ORDER),
                        "within_split_rank": assignment.rank,
                        "assignment_sha256": assignment.assignment_sha256,
                    }
                    attempt_history: list[dict[str, Any]] = []
                    attempt_index = 0
                else:
                    image, annotation = render_variant(
                        puzzle_id=pid, puzzle=source["puzzle"], split="train", font_id=font_id,
                        variant_id=variant, image_relpath=image_relpath,
                    )
                    attempt_history = annotation["augmentation"]["attempt_history"]
                    attempt_index = int(annotation["augmentation"]["attempt_index"])
                    for history in attempt_history:
                        key = (pid, variant, int(history["attempt_index"]))
                        expected = parameter_records[key]
                        actual_parameters = history["parameters"]
                        if not contains_expected(actual_parameters, expected["parameters"]):
                            raise ValueError(f"Renderer parameters differ from immutable manifest: {key}")
                        if not contains_expected(history["parameter_seeds_u64_hex"], expected["parameter_seeds_u64_hex"]):
                            raise ValueError(f"Renderer seed record differs from immutable manifest: {key}")
                        retry_counts[(variant, int(history["attempt_index"]))] += 1
                annotation["image_path"] = image_relpath
                annotation["pilot_run"] = {
                    "run_id": RUN_ID,
                    "selection_manifest_sha256": EXPECTED_SELECTION_SHA256,
                    "augmentation_parameter_manifest_sha256": EXPECTED_PARAMETER_SHA256,
                    "selected_attempt_index": attempt_index,
                    "attempt_history": attempt_history,
                    "attempt_semantics": "clean_baseline_no_retry" if variant == "v00_clean" else "renderer_deterministic_retry_policy",
                }
                save_render(image, annotation, image_path, annotation_path)
                records.append({
                    "puzzle_id": pid, "split": "train", "font_id": font_id,
                    "variant_id": variant, "attempt_index": attempt_index,
                    "attempt_history": attempt_history, "image_path": image_relpath,
                    "annotation_path": annotation_path.relative_to(ROOT).as_posix(),
                    "challenge_score": challenge_score(variant, annotation),
                })
            except Exception as exc:
                failures.append({"puzzle_id": pid, "variant_id": variant, "error": f"{type(exc).__name__}: {exc}"})

    # Independent file/annotation/geometry and image-content checks.
    qa_counts = Counter()
    contamination: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    min_blank_gray: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    geometry_error_examples: list[dict[str, Any]] = []
    digit_error_examples: list[dict[str, Any]] = []
    annotation_error_examples: list[dict[str, Any]] = []
    for record in records:
        image_path, ann_path = ROOT / record["image_path"], ROOT / record["annotation_path"]
        try:
            raw = image_path.read_bytes()
            ann_raw = ann_path.read_bytes()
            ann = json.loads(ann_raw.decode("utf-8"))
            with Image.open(image_path) as im:
                im.load()
                if im.format != "PNG" or im.mode != "RGB" or im.size != (FINAL_SIZE, FINAL_SIZE):
                    raise ValueError("wrong PNG format, RGB mode, or dimensions")
                rgb = np.asarray(im.convert("RGB"))
            actual_hash = sha256_bytes(raw)
            if actual_hash != ann.get("image", {}).get("sha256"):
                raise ValueError("saved image hash differs from annotation")
            if ann.get("image", {}).get("sha256") != actual_hash or ann.get("image", {}).get("width") != FINAL_SIZE or ann.get("image", {}).get("height") != FINAL_SIZE:
                raise ValueError("annotation image metadata/hash mismatch")
            if record["puzzle_id"] != ann.get("puzzle_id") or ann.get("split") != "train" or ann.get("variant_id") != record["variant_id"]:
                raise ValueError("puzzle/split/variant identity mismatch")
            source_puzzle = source_by_id[record["puzzle_id"]]["puzzle"]
            if ann.get("puzzle") != source_puzzle:
                raise ValueError("annotation puzzle differs from pinned source")
            cells = ann.get("geometry", {}).get("cells", [])
            if len(cells) != 81 or "solution" in ann:
                raise ValueError("invalid cell count or solution leaked into annotation")
            labels = "".join(str(c.get("label")) for c in cells)
            if labels != source_puzzle or any(bool(c.get("is_blank")) != (source_puzzle[i] == "0") for i, c in enumerate(cells)):
                raise ValueError("row-major labels or blank flags mismatch source puzzle")
            if ann.get("renderer", {}).get("font", {}).get("font_id") != record["font_id"]:
                raise ValueError("renderer font does not match assigned font")
            if ann.get("font_assignment", {}).get("font_id") != record["font_id"]:
                raise ValueError("annotation font assignment mismatch")
            grid_points = ann.get("geometry", {}).get("grid_intersections_final_px", [])
            if len(grid_points) != 10 or any(len(line) != 10 for line in grid_points):
                raise ValueError("grid intersections are not 10×10")
            if ann.get("source_selection_manifest_sha256") != MANIFEST_SHA256:
                raise ValueError("annotation source manifest hash mismatch")
            issues = geometry_issues(ann, base_annotations[record["puzzle_id"]])
            if issues:
                qa_counts["geometry_failures"] += 1
                if len(geometry_error_examples) < 20:
                    geometry_error_examples.append({"image": record["image_path"], "issues": issues})
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            for index, cell in enumerate(cells):
                row, col = divmod(index, 9)
                if cell.get("row") != row + 1 or cell.get("column") != col + 1:
                    raise ValueError(f"cell order mismatch at row-major index {index}")
                crop_poly = cell["inner_crop_quad_final_px"]
                gray_crop, mask = crop_pixels(gray, crop_poly, cell["inner_crop_bounds_final_px"])
                if gray_crop.size == 0 or not mask.any():
                    raise ValueError(f"empty crop polygon at cell {index}")
                crop_values = gray_crop[mask]
                if cell["is_blank"]:
                    qa_counts["blank_cells"] += 1
                    median = float(np.median(crop_values))
                    contaminated = bool(np.any(crop_values <= median - DIAGNOSTIC_DARKER_THAN_MEDIAN))
                    location = "outer_row_or_column" if row in (0, 8) or col in (0, 8) else "interior"
                    key = (record["variant_id"], record["font_id"], location)
                    contamination[key]["total"] += 1
                    contamination[key]["contaminated"] += int(contaminated)
                    min_blank_gray[key].append(int(crop_values.min()))
                else:
                    qa_counts["nonblank_cells"] += 1
                    bbox = cell.get("digit_ink_bbox_final_px")
                    if not bbox:
                        raise ValueError(f"nonblank cell has no digit ink box at {index}")
                    x0, y0, x1, y1 = (float(bbox[k]) for k in ("x_min_inclusive", "y_min_inclusive", "x_max_exclusive", "y_max_exclusive"))
                    if x1 <= x0 or y1 <= y0:
                        raise ValueError(f"degenerate digit bbox at {index}")
                    bbox_corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    if not polygon_contains(crop_poly, bbox_corners) or not polygon_contains(cell["cell_quad_final_px"], bbox_corners):
                        qa_counts["digit_clipping"] += 1
                        if len(digit_error_examples) < 20:
                            digit_error_examples.append({"image": record["image_path"], "cell": index, "issue": "digit bbox outside cell/crop"})
                    px0, py0, px1, py1 = int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1))
                    if min(py1, FINAL_SIZE) <= max(py0, 0) or min(px1, FINAL_SIZE) <= max(px0, 0) or int(gray[max(py0,0):min(py1,FINAL_SIZE), max(px0,0):min(px1,FINAL_SIZE)].min()) > 235:
                        qa_counts["digit_pixel_support_missing"] += 1
                        if len(digit_error_examples) < 20:
                            digit_error_examples.append({"image": record["image_path"], "cell": index, "issue": "no dark image pixels inside annotated digit bbox"})
            qa_counts["images_validated"] += 1
        except Exception as exc:
            qa_counts["annotation_or_image_errors"] += 1
            if len(annotation_error_examples) < 20:
                annotation_error_examples.append({"image": record["image_path"], "error": f"{type(exc).__name__}: {exc}"})

    if len(records) != 600:
        qa_counts["incomplete_image_count"] = 600 - len(records)
    missing_files = []
    for record in records:
        if not (ROOT / record["image_path"]).is_file() or not (ROOT / record["annotation_path"]).is_file():
            missing_files.append(record["image_path"])
    expected_keys = {(r["puzzle_id"], v) for r in selection for v in VARIANTS}
    actual_keys = {(r["puzzle_id"], r["variant_id"]) for r in records}
    missing_pairs = sorted(expected_keys - actual_keys)
    qa_counts["missing_image_or_annotation_files"] = len(missing_files) + len(missing_pairs)

    # Re-render a deterministic 18-image subset (one puzzle per font × variant).
    replay_results = []
    representative_by_font = {}
    for font in FONT_ORDER:
        representative_by_font[font] = next(r for r in selection if r["font_id"] == font)
    records_by_key = {(r["puzzle_id"], r["variant_id"]): r for r in records}
    for font in FONT_ORDER:
        row = representative_by_font[font]
        for variant in VARIANTS:
            record = records_by_key.get((row["puzzle_id"], variant))
            if not record:
                continue
            image, ann = render_variant(
                puzzle_id=row["puzzle_id"], puzzle=source_by_id[row["puzzle_id"]]["puzzle"],
                split="train", font_id=font, variant_id=variant,
                image_relpath=record["image_path"],
            )
            expected_raw = (ROOT / record["image_path"]).read_bytes()
            replay_raw = _encode_png(image)
            replay_results.append({"puzzle_id": row["puzzle_id"], "font_id": font, "variant_id": variant,
                                  "identical_png_bytes": replay_raw == expected_raw,
                                  "expected_sha256": sha256_bytes(expected_raw),
                                  "replay_sha256": sha256_bytes(replay_raw)})
            if replay_raw != expected_raw:
                qa_counts["reproducibility_mismatches"] += 1

    contact_dir = OUTPUT / "contact-sheets"
    make_contact_sheet(records, "representative", contact_dir / "pilot-representative-3fonts-x-6variants.png")
    make_contact_sheet(records, "challenging", contact_dir / "pilot-challenging-3fonts-x-6variants.png")
    image_bytes_total = sum((ROOT / r["image_path"]).stat().st_size for r in records if (ROOT / r["image_path"]).is_file())
    annotation_bytes_total = sum((ROOT / r["annotation_path"]).stat().st_size for r in records if (ROOT / r["annotation_path"]).is_file())
    elapsed = time.perf_counter() - started
    contamination_report = []
    for variant in VARIANTS:
        for font in FONT_ORDER:
            for location in ("interior", "outer_row_or_column"):
                counts = contamination[(variant, font, location)]
                if not counts["total"]:
                    continue
                lows = min_blank_gray[(variant, font, location)]
                contamination_report.append({
                    "variant_id": variant, "font_id": font, "location": location,
                    "blank_crop_count": counts["total"], "contaminated_count": counts["contaminated"],
                    "contamination_percent": round(100 * counts["contaminated"] / counts["total"], 3),
                    "minimum_grayscale": min(lows),
                })
    run = {
        "run_id": RUN_ID,
        "source_selection_manifest_sha256": EXPECTED_SELECTION_SHA256,
        "source_puzzle_manifest_sha256": MANIFEST_SHA256,
        "augmentation_parameter_manifest_sha256": EXPECTED_PARAMETER_SHA256,
        "selection_count": len(selection), "expected_image_count": 600,
        "successful_records": len(records), "variants": list(VARIANTS),
        "font_counts": dict(Counter(r["font_id"] for r in selection)),
        "renderer_versions": {"stage4b": "stage4b-augmentation-v1", "Pillow": PIL.__version__,
                              "OpenCV": cv2.__version__},
        "crop_inset_px": INNER_CROP_INSET,
        "crop_policy_version": CROP_POLICY_VERSION,
        "retry_limit": RETRY_LIMIT,
        "retry_counts_by_variant_and_attempt": {f"{v}:attempt_{a}": retry_counts[(v, a)] for v in VARIANTS[1:] for a in range(RETRY_LIMIT)},
        "failures": failures, "qa_counts": dict(qa_counts),
        "blank_crop_contamination_threshold": f"any pixel inside crop polygon <= crop median - {DIAGNOSTIC_DARKER_THAN_MEDIAN} grayscale levels",
        "blank_crop_contamination": contamination_report,
        "digit_clipping_examples": digit_error_examples,
        "geometry_error_examples": geometry_error_examples,
        "annotation_or_image_error_examples": annotation_error_examples,
        "missing_image_paths": missing_files, "missing_puzzle_variant_pairs": missing_pairs,
        "reproducibility_subset": replay_results,
        "reproducibility_pass_count": sum(x["identical_png_bytes"] for x in replay_results),
        "reproducibility_sample_count": len(replay_results),
        "image_bytes": image_bytes_total, "annotation_bytes": annotation_bytes_total,
        "render_and_qa_elapsed_seconds": round(elapsed, 3),
        "human_visual_review_required": True,
        "visual_review_note": "Automatic checks do not establish human readability or acceptable appearance; inspect both contact sheets.",
        "images": [
            {**r, "image_sha256": sha256_bytes((ROOT/r["image_path"]).read_bytes()),
             "annotation_sha256": sha256_bytes((ROOT/r["annotation_path"]).read_bytes())}
            for r in records if (ROOT/r["image_path"]).is_file() and (ROOT/r["annotation_path"]).is_file()
        ],
    }
    (OUTPUT / "pilot-run-manifest.json").write_text(json.dumps(run, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    md = [
        "# Stage 4C — 600-Image Pilot Run", "",
        f"- Images / annotations: **{len(records)} / {len(records)}** (expected 600)",
        f"- Font counts: `{run['font_counts']}`; crop inset: **{INNER_CROP_INSET}px**.",
        f"- Image bytes: **{image_bytes_total:,}**; annotation bytes: **{annotation_bytes_total:,}**.",
        f"- Elapsed render + QA time: **{elapsed:.1f}s**.",
        f"- Rendering failures: **{len(failures)}**; annotation/image QA errors: **{qa_counts['annotation_or_image_errors']}**; geometry failures: **{qa_counts['geometry_failures']}**; digit clipping/support issues: **{qa_counts['digit_clipping'] + qa_counts['digit_pixel_support_missing']}**.",
        f"- Determinism replay: **{run['reproducibility_pass_count']}/{run['reproducibility_sample_count']} identical PNG byte checks** across one sample per font × variant.",
        "- Human visual review is still required; see both contact sheets.", "",
        "## Blank-cell crop contamination", "",
        f"Rule: any pixel inside the crop polygon at least {DIAGNOSTIC_DARKER_THAN_MEDIAN} grayscale levels darker than that crop's median.",
        "", "| Variant | Font | Location | Contaminated / blank crops | Percent | Minimum grayscale |", "|---|---|---|---:|---:|---:|",
    ]
    for item in contamination_report:
        md.append(f"| {item['variant_id']} | {item['font_id']} | {item['location']} | {item['contaminated_count']} / {item['blank_crop_count']} | {item['contamination_percent']:.3f}% | {item['minimum_grayscale']} |")
    md.extend(["", "## Retry usage", "", "Counts below are attempted parameter records, including the accepted attempt.", "", "| Variant | Attempt index | Attempts observed |", "|---|---:|---:|"])
    for variant in VARIANTS[1:]:
        for attempt in range(RETRY_LIMIT):
            md.append(f"| {variant} | {attempt} | {retry_counts[(variant, attempt)]} |")
    md.extend(["", "## Outputs", "", "- Images: `images/train/<font_id>/`", "- Annotations: `annotations/train/<font_id>/`", "- Contact sheets: `contact-sheets/`", "- Per-image file hashes and QA evidence: `pilot-run-manifest.json`", "", "## Review boundary", "", "These automated checks verify file integrity, source labels, metadata, geometric transforms, digit support and crop screening. They cannot judge whether every rendering looks natural or legible to a person. No Pilot image was used to train or evaluate a digit classifier. The remaining 11,400 full-dataset images and model training were not generated/run.", ""])
    (OUTPUT / "pilot-qa-report.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    print(json.dumps({
        "output": str(OUTPUT.relative_to(ROOT)), "records": len(records), "failures": len(failures),
        "qa_counts": dict(qa_counts), "font_counts": run["font_counts"],
        "retry_counts": run["retry_counts_by_variant_and_attempt"],
        "image_bytes": image_bytes_total, "annotation_bytes": annotation_bytes_total,
        "elapsed_seconds": round(elapsed, 3), "manifest_sha256": sha256_bytes((OUTPUT/"pilot-run-manifest.json").read_bytes()),
        "contact_sheets": [str(p.relative_to(ROOT)) for p in sorted(contact_dir.glob("*.png"))],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
