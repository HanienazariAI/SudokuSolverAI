"""Independent structural, integrity, and geometry QA for generated datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "metadata/manifests/sudoku-2000-selection.csv"
FONT_MANIFEST = ROOT / "metadata/manifests/sudoku-2000-font-assignments.csv"
SOURCE_SHA256 = "60eaf2fcda40fe123f425288bd26fca841f5023136178dda340f00c4a2e19056"
FONT_SHA256 = "00fdf3df3449c85c116919032b927e6082d9af1418aa9b999b7903a9186048f3"
PARAMETER_SHA256 = "38dc0a88a07e10dbc2a085d684d84c341e91d6abc0e09e845286152d6a3d3c9a"
VARIANTS = (
    "v00_clean", "v01_rotation", "v02_perspective", "v03_illumination",
    "v04_quality", "v05_composite",
)
FONT_ORDER = ("roboto", "liberation_serif", "dejavu_sans_mono")
EXPECTED_SPLITS = {"train": 1600, "validation": 200, "test": 200}
EXPECTED_FONT_SPLIT = {
    "train": {"roboto": 534, "liberation_serif": 533, "dejavu_sans_mono": 533},
    "validation": {"roboto": 67, "liberation_serif": 67, "dejavu_sans_mono": 66},
    "test": {"roboto": 67, "liberation_serif": 67, "dejavu_sans_mono": 66},
}
FINAL_SIZE = 512
BOARD_MIN = 31.0
BOARD_MAX = 481.0
CELL_PITCH = 50.0
CROP_INSET = 4.0
CROP_POLICY = "inner-cell-crop-v2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def transform(points: list[list[float]], matrix: Any) -> np.ndarray:
    h = np.asarray(matrix, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all() or abs(float(np.linalg.det(h))) < 1e-12:
        raise ValueError("invalid/singular source_to_final_edge_matrix")
    homogeneous = np.column_stack((p, np.ones(len(p), dtype=np.float64))) @ h.T
    denominator = homogeneous[:, 2]
    if not np.isfinite(homogeneous).all() or np.any(np.abs(denominator) < 1e-12):
        raise ValueError("geometry crosses projective horizon")
    return homogeneous[:, :2] / denominator[:, None]


def quad_valid(quad: Any) -> bool:
    q = np.asarray(quad, dtype=np.float64)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        return False
    crosses = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        ab, bc = b - a, c - b
        crosses.append(float(ab[0] * bc[1] - ab[1] * bc[0]))
    return all(x > 1e-7 for x in crosses)


def verify_geometry(annotation: dict[str, Any], errors: list[str]) -> None:
    geometry = annotation.get("geometry", {})
    try:
        H = geometry["source_to_final_edge_matrix"]
        board_expected = transform(
            [[BOARD_MIN, BOARD_MIN], [BOARD_MAX, BOARD_MIN],
             [BOARD_MAX, BOARD_MAX], [BOARD_MIN, BOARD_MAX]], H,
        )
        board = np.asarray(geometry["board_quad_final_px"], dtype=np.float64)
        if not np.allclose(board, board_expected, rtol=0, atol=1e-6) or not quad_valid(board):
            errors.append("board quadrilateral disagrees with transform or is invalid")
        if np.any(board < -1e-7) or np.any(board > FINAL_SIZE + 1e-7):
            errors.append("board quadrilateral is outside canvas")

        intersections = geometry["grid_intersections_final_px"]
        if len(intersections) != 10 or any(len(row) != 10 for row in intersections):
            errors.append("grid intersections are not 10x10")
        else:
            expected = np.asarray([
                [transform([[BOARD_MIN + CELL_PITCH * c, BOARD_MIN + CELL_PITCH * r]], H)[0]
                 for c in range(10)] for r in range(10)
            ])
            if not np.allclose(np.asarray(intersections), expected, rtol=0, atol=1e-6):
                errors.append("grid intersections disagree with transform")
            if np.any(expected < -1e-7) or np.any(expected > FINAL_SIZE + 1e-7):
                errors.append("grid intersection outside canvas")

        cells = geometry.get("cells", [])
        if len(cells) != 81:
            errors.append(f"expected 81 cells, found {len(cells)}")
            return
        for index, cell in enumerate(cells):
            row, col = divmod(index, 9)
            if (cell.get("row"), cell.get("column")) != (row + 1, col + 1):
                errors.append(f"cell {index}: row/column order mismatch")
                continue
            x0, y0 = BOARD_MIN + col * CELL_PITCH, BOARD_MIN + row * CELL_PITCH
            expected_cell = transform(
                [[x0, y0], [x0 + CELL_PITCH, y0],
                 [x0 + CELL_PITCH, y0 + CELL_PITCH], [x0, y0 + CELL_PITCH]], H,
            )
            cell_quad = np.asarray(cell.get("cell_quad_final_px"), dtype=np.float64)
            expected_crop = transform(
                [[x0 + CROP_INSET, y0 + CROP_INSET],
                 [x0 + CELL_PITCH - CROP_INSET, y0 + CROP_INSET],
                 [x0 + CELL_PITCH - CROP_INSET, y0 + CELL_PITCH - CROP_INSET],
                 [x0 + CROP_INSET, y0 + CELL_PITCH - CROP_INSET]], H,
            )
            crop = np.asarray(cell.get("inner_crop_quad_final_px"), dtype=np.float64)
            if not np.allclose(cell_quad, expected_cell, rtol=0, atol=1e-6) or not quad_valid(cell_quad):
                errors.append(f"cell {index}: quadrilateral mismatch/invalid")
            if np.any(cell_quad < -1e-7) or np.any(cell_quad > FINAL_SIZE + 1e-7):
                errors.append(f"cell {index}: cell quadrilateral outside canvas")
            if not np.allclose(crop, expected_crop, rtol=0, atol=1e-6) or not quad_valid(crop):
                errors.append(f"cell {index}: crop quadrilateral mismatch/invalid")
            if np.any(crop < -1e-7) or np.any(crop > FINAL_SIZE + 1e-7):
                errors.append(f"cell {index}: crop outside canvas")
            bounds = cell.get("inner_crop_bounds_final_px", {})
            expected_bounds = {
                "x_min_inclusive": int(np.floor(crop[:, 0].min())),
                "y_min_inclusive": int(np.floor(crop[:, 1].min())),
                "x_max_exclusive": int(np.ceil(crop[:, 0].max())),
                "y_max_exclusive": int(np.ceil(crop[:, 1].max())),
            }
            if bounds.get("semantics") == "half_open_axis_aligned_enclosure_of_transformed_crop_quadrilateral":
                expected_bounds["semantics"] = "half_open_axis_aligned_enclosure_of_transformed_crop_quadrilateral"
            if bounds != expected_bounds:
                errors.append(f"cell {index}: half-open crop bounds mismatch")
            center_expected = transform([[x0 + CELL_PITCH / 2, y0 + CELL_PITCH / 2]], H)[0]
            if not np.allclose(cell.get("cell_center_final_px"), center_expected, rtol=0, atol=1e-6):
                errors.append(f"cell {index}: center mismatch")
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        errors.append(f"geometry validation exception: {exc}")


def _contact_sheet(output: Path, manifest_rows: list[dict[str, Any]], dataset: Path,
                   smoke: bool) -> str:
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in sorted(manifest_rows, key=lambda x: (x["split"], x["font_id"], x["variant_id"], x["puzzle_id"])):
        groups.setdefault((record["split"], record["font_id"], record["variant_id"]), record)
    group_keys = sorted(groups)
    cols = 6
    cell_w, cell_h = 240, 205
    rows = (len(group_keys) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    for i, key in enumerate(group_keys):
        record = groups[key]
        with Image.open(dataset / record["image_path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((160, 160), Image.Resampling.LANCZOS)
            x = (i % cols) * cell_w + (cell_w - im.width) // 2
            y = (i // cols) * cell_h + 2
            sheet.paste(im, (x, y))
        x_label, y_label = (i % cols) * cell_w + 6, (i // cols) * cell_h + 164
        draw.text((x_label, y_label), f"{key[0]} / {key[1]}", fill="black", font=font)
        draw.text((x_label, y_label + 14), key[2], fill="black", font=font)
        draw.text((x_label, y_label + 28), record["puzzle_id"][:20], fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="PNG", optimize=True)
    return output.as_posix()


def validate_dataset(dataset: Path, smoke: bool = False, report_dir: Path | None = None) -> dict[str, Any]:
    dataset = dataset.resolve()
    errors: list[str] = []
    warnings: list[str] = []
    config_path, summary_path, manifest_path = (
        dataset / "run-config.json", dataset / "run-summary.json", dataset / "dataset-manifest.jsonl",
    )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "FAIL", "errors": [f"run metadata unavailable/invalid: {exc}"], "warnings": []}
    if not manifest_path.is_file():
        return {"status": "FAIL", "errors": ["dataset-manifest.jsonl is missing"], "warnings": []}
    mode = config.get("mode")
    if smoke and mode != "benchmark":
        errors.append("--smoke requires a benchmark run-config")
    if not smoke and mode != "full":
        errors.append("full validation requires a full run-config; use --smoke for benchmark outputs")
    try:
        manifest_rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "FAIL", "errors": [f"dataset manifest unreadable: {exc}"], "warnings": []}
    manifest_hash = sha256_file(manifest_path)
    if summary.get("manifest_sha256") != manifest_hash:
        errors.append("dataset manifest SHA-256 differs from run-summary")
    expected_count = 18 if smoke else 12000
    expected_puzzles = 3 if smoke else 2000
    if len(manifest_rows) != expected_count:
        errors.append(f"expected {expected_count} manifest records, found {len(manifest_rows)}")
    if config.get("expected_images") != expected_count or config.get("puzzle_count") != expected_puzzles:
        errors.append("run-config counts do not match requested validation mode")
    if config.get("crop_policy_version") != CROP_POLICY or config.get("crop_inset_px") != CROP_INSET:
        errors.append("run-config does not use inner-cell-crop-v2 at 4 px")
    if config.get("variants") != list(VARIANTS):
        errors.append("run-config variant list differs from the approved six variants")
    if (config.get("augmentation_parameter_manifest_sha256") != PARAMETER_SHA256
            or config.get("augmentation_master_seed") != 20261113
            or config.get("font_assignment_seed") != 20261111
            or config.get("font_assignment_version") != "font-assignment-v2"):
        errors.append("run-config seed/version/source-parameter pins are inconsistent")

    source_rows = read_csv(SOURCE_MANIFEST)
    font_rows = read_csv(FONT_MANIFEST)
    if sha256_file(SOURCE_MANIFEST) != SOURCE_SHA256 or config.get("source_manifest_sha256") != SOURCE_SHA256:
        errors.append("source selection manifest hash mismatch")
    if sha256_file(FONT_MANIFEST) != FONT_SHA256 or config.get("font_assignment_manifest_sha256") != FONT_SHA256:
        errors.append("font assignment manifest hash mismatch")
    source = {row["puzzle_id"]: row for row in source_rows}
    assignments = {row["puzzle_id"]: row for row in font_rows}
    if len(source) != 2000 or len(assignments) != 2000:
        errors.append("pinned source or font assignment manifest has unexpected row/ID count")
    if smoke:
        allowed_ids = {r["puzzle_id"] for r in manifest_rows}
        if len(allowed_ids) != expected_puzzles or any(source.get(pid, {}).get("split") != "train" for pid in allowed_ids):
            errors.append("benchmark is not exactly three unique Train puzzles")

    keys: set[tuple[str, str]] = set()
    seen_paths: set[str] = set()
    images: set[str] = set()
    annotations: set[str] = set()
    image_hash_owners: dict[str, list[str]] = defaultdict(list)
    puzzle_splits: dict[str, set[str]] = defaultdict(set)
    per_puzzle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()
    font_counts: Counter[str] = Counter()
    checked_images = checked_annotations = 0

    for record in manifest_rows:
        pid = str(record.get("puzzle_id", ""))
        split, font_id, variant = record.get("split"), record.get("font_id"), record.get("variant_id")
        key = (pid, str(variant))
        if key in keys:
            errors.append(f"duplicate dataset identity: {key}")
        keys.add(key)
        if not pid or split not in EXPECTED_SPLITS or font_id not in FONT_ORDER or variant not in VARIANTS:
            errors.append(f"invalid manifest identity fields: {key}")
            continue
        expected = source.get(pid)
        assigned = assignments.get(pid)
        if expected is None or assigned is None:
            errors.append(f"unknown puzzle ID in output: {pid}")
            continue
        if split != expected["split"] or split != assigned["split"]:
            errors.append(f"split mismatch/leakage for {pid}: {split}")
        if font_id != assigned["font_id"]:
            errors.append(f"font assignment mismatch for {pid}: {font_id} != {assigned['font_id']}")
        puzzle_splits[pid].add(str(split))
        per_puzzle[pid].append(record)
        split_counts[str(split)] += 1
        variant_counts[str(variant)] += 1
        font_counts[str(font_id)] += 1

        image_rel, annotation_rel = record.get("image_path", ""), record.get("annotation_path", "")
        if not image_rel.startswith("images/") or not annotation_rel.startswith("annotations/") or ".." in Path(image_rel).parts + Path(annotation_rel).parts:
            errors.append(f"unsafe/unexpected paths for {key}")
            continue
        if image_rel in seen_paths or annotation_rel in seen_paths:
            errors.append(f"duplicate output path for {key}")
        seen_paths.update((image_rel, annotation_rel))
        image_path, annotation_path = dataset / Path(image_rel), dataset / Path(annotation_rel)
        images.add(image_rel)
        annotations.add(annotation_rel)
        try:
            image_bytes, ann_bytes = image_path.read_bytes(), annotation_path.read_bytes()
            ann = json.loads(ann_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"missing/corrupt pair {key}: {exc}")
            continue
        checked_annotations += 1
        actual_image_hash, actual_ann_hash = hashlib.sha256(image_bytes).hexdigest(), hashlib.sha256(ann_bytes).hexdigest()
        if actual_image_hash != record.get("image_sha256") or actual_ann_hash != record.get("annotation_sha256"):
            errors.append(f"manifest hash mismatch for {key}")
        if len(image_bytes) != record.get("image_bytes") or len(ann_bytes) != record.get("annotation_bytes"):
            errors.append(f"manifest byte-size mismatch for {key}")
        if ann.get("image", {}).get("sha256") != actual_image_hash:
            errors.append(f"annotation image hash mismatch for {key}")
        image_hash_owners[actual_image_hash].append(f"{pid}:{variant}")
        if (ann.get("schema_name"), ann.get("schema_version")) != ("sudoku-image-annotation", 1):
            errors.append(f"annotation schema mismatch for {key}")
        if (ann.get("puzzle_id"), ann.get("split"), ann.get("variant_id"), ann.get("image_path")) != (pid, split, variant, image_rel):
            errors.append(f"annotation identity mismatch for {key}")
        if ann.get("source_selection_manifest_sha256") != SOURCE_SHA256:
            errors.append(f"source manifest provenance mismatch for {key}")
        if ann.get("puzzle") != expected["puzzle"]:
            errors.append(f"source puzzle mismatch for {key}")
        if ann.get("solution") is not None or "solution" in ann:
            errors.append(f"solution leaked into image annotation for {key}")
        if ann.get("font_assignment", {}).get("font_id") != font_id:
            errors.append(f"annotation font mismatch for {key}")
        assignment_annotation = ann.get("font_assignment", {})
        for ann_key, source_key in (("assignment_sha256", "assignment_sha256"),
                                    ("within_split_rank", "font_assignment_rank"),
                                    ("font_assignment_seed", "font_assignment_seed"),
                                    ("font_assignment_version", "font_assignment_version")):
            expected_assignment_value: Any = assigned.get(source_key)
            if ann_key in {"within_split_rank", "font_assignment_seed"} and expected_assignment_value is not None:
                expected_assignment_value = int(expected_assignment_value)
            if assignment_annotation.get(ann_key) != expected_assignment_value:
                errors.append(f"font assignment provenance {ann_key} mismatch for {key}")
        if ann.get("renderer", {}).get("font", {}).get("font_id") != font_id:
            errors.append(f"renderer font provenance mismatch for {key}")
        crop = ann.get("renderer", {}).get("crop_policy", {})
        if crop != {"version": CROP_POLICY, "inset_px": 4, "base_crop_dimensions_px": [42, 42],
                    "bounds_semantics": "edge-coordinate_half-open"}:
            errors.append(f"crop policy mismatch for {key}")
        cell_labels = ann.get("geometry", {}).get("cells", [])
        if len(cell_labels) != 81 or "".join(str(c.get("label")) for c in cell_labels) != expected["puzzle"]:
            errors.append(f"cell labels/order mismatch for {key}")
        elif any(c.get("is_blank") != (expected["puzzle"][i] == "0") for i, c in enumerate(cell_labels)):
            errors.append(f"blank flags mismatch for {key}")
        if ann.get("dataset_run", {}).get("selected_attempt_index") != record.get("attempt_index"):
            errors.append(f"selected attempt index mismatch for {key}")
        attempt_history = ann.get("augmentation", {}).get("attempt_history", [])
        if ann.get("dataset_run", {}).get("attempt_history", []) != attempt_history:
            errors.append(f"attempt history mismatch in annotation for {key}")
        selected_attempt = int(record.get("attempt_index", 0))
        selected_attempt_record = next(
            (h for h in attempt_history if int(h.get("attempt_index", -1)) == selected_attempt), None,
        )
        selected_parameters = selected_attempt_record.get("parameters", {}) if selected_attempt_record else {}
        selected_seeds = selected_attempt_record.get("parameter_seeds_u64_hex", {}) if selected_attempt_record else {}
        if variant != "v00_clean" and selected_attempt_record is None:
            errors.append(f"selected attempt is absent from annotation history for {key}")
        if (record.get("selected_parameters", {}) != selected_parameters
                or record.get("selected_parameter_seeds_u64_hex", {}) != selected_seeds):
            errors.append(f"manifest selected parameters/seeds differ from annotation for {key}")
        if variant == "v00_clean":
            expected_matrix = np.eye(3, dtype=np.float64)
        elif selected_attempt_record:
            expected_matrix = np.asarray(selected_parameters.get("source_to_final_edge_matrix"), dtype=np.float64)
        else:
            expected_matrix = None
        if expected_matrix is not None:
            annotated_matrix = np.asarray(ann.get("geometry", {}).get("source_to_final_edge_matrix"), dtype=np.float64)
            if annotated_matrix.shape != (3, 3) or not np.allclose(annotated_matrix, expected_matrix, rtol=0, atol=1e-10):
                errors.append(f"geometry transform differs from selected augmentation parameters for {key}")
        try:
            with Image.open(image_path) as im:
                im.verify()
            with Image.open(image_path) as im:
                if im.format != "PNG" or im.mode != "RGB" or im.size != (FINAL_SIZE, FINAL_SIZE):
                    errors.append(f"PNG format/mode/dimensions mismatch for {key}")
            checked_images += 1
        except (OSError, ValueError) as exc:
            errors.append(f"corrupt image {key}: {exc}")
        verify_geometry(ann, errors)

    if smoke:
        expected_split_counts = {"train": 18}
        expected_variant_counts = {v: 3 for v in VARIANTS}
        expected_font_counts = {f: 6 for f in FONT_ORDER}
    else:
        expected_split_counts = {s: n * 6 for s, n in EXPECTED_SPLITS.items()}
        expected_variant_counts = {v: 2000 for v in VARIANTS}
        expected_font_counts = {f: sum(v[f] for v in EXPECTED_FONT_SPLIT.values()) * 6 for f in FONT_ORDER}
        if len(per_puzzle) != 2000 or set(per_puzzle) != set(source):
            errors.append(f"expected exactly all 2,000 source puzzles; found {len(per_puzzle)}")
        if split_counts != Counter(expected_split_counts):
            errors.append(f"split image counts mismatch: {dict(split_counts)}")
        for split, expected_puzzles in EXPECTED_SPLITS.items():
            actual_ids = [pid for pid, rows in per_puzzle.items() if rows and rows[0]["split"] == split]
            if len(actual_ids) != expected_puzzles:
                errors.append(f"{split} puzzle count mismatch: {len(actual_ids)}")
            actual_font_puzzles = Counter(assignments[pid]["font_id"] for pid in actual_ids)
            if actual_font_puzzles != Counter(EXPECTED_FONT_SPLIT[split]):
                errors.append(f"{split} puzzle font quotas mismatch: {dict(actual_font_puzzles)}")
    if variant_counts != Counter(expected_variant_counts):
        errors.append(f"variant counts mismatch: {dict(variant_counts)}")
    if font_counts != Counter(expected_font_counts):
        errors.append(f"font image counts mismatch: {dict(font_counts)}")
    for pid, records in per_puzzle.items():
        if puzzle_splits[pid] and len(puzzle_splits[pid]) != 1:
            errors.append(f"puzzle crosses splits: {pid}")
        variants = [r["variant_id"] for r in records]
        if len(records) != 6 or set(variants) != set(VARIANTS):
            errors.append(f"puzzle missing/duplicate variants: {pid}")
        if len({r["font_id"] for r in records}) != 1:
            errors.append(f"font changes across variants: {pid}")
    duplicate_hashes = {h: owners for h, owners in image_hash_owners.items() if len(owners) > 1}
    if duplicate_hashes:
        errors.append(f"duplicate image byte hashes across identities: {len(duplicate_hashes)} groups")
    if summary.get("duplicate_image_hash_groups") != duplicate_hashes:
        errors.append("run-summary duplicate image hash report differs from independent scan")

    actual_image_files = {p.relative_to(dataset).as_posix() for p in (dataset / "images").rglob("*.png")}
    actual_annotation_files = {p.relative_to(dataset).as_posix() for p in (dataset / "annotations").rglob("*.json")}
    if actual_image_files != images:
        errors.append(f"image file set differs: missing={len(images-actual_image_files)}, extra={len(actual_image_files-images)}")
    if actual_annotation_files != annotations:
        errors.append(f"annotation file set differs: missing={len(annotations-actual_annotation_files)}, extra={len(actual_annotation_files-annotations)}")
    expected_summary_counts = {
        "images": len(manifest_rows),
        "split_image_counts": dict(split_counts),
        "variant_image_counts": dict(variant_counts),
        "font_image_counts": dict(font_counts),
        "status": "benchmark_complete" if smoke else "generation_complete",
    }
    for key, value in expected_summary_counts.items():
        if summary.get(key) != value:
            errors.append(f"run-summary field {key} mismatch")

    report_dir = report_dir or (dataset / "qa")
    sheet_path = report_dir / "contact-sheet.png"
    try:
        sheet_rel = _contact_sheet(sheet_path, manifest_rows, dataset, smoke)
    except (OSError, ValueError) as exc:
        errors.append(f"contact sheet generation failed: {exc}")
        sheet_rel = ""
    report = {
        "schema_name": "sudoku-synthetic-dataset-qa", "schema_version": 1,
        "mode": "smoke" if smoke else "full", "dataset_path": str(dataset),
        "status": "PASS" if not errors else "FAIL", "errors": errors, "warnings": warnings,
        "counts": {"manifest_records": len(manifest_rows), "puzzles": len(per_puzzle),
                   "images_verified": checked_images, "annotations_verified": checked_annotations,
                   "split_images": dict(split_counts), "variant_images": dict(variant_counts),
                   "font_images": dict(font_counts), "duplicate_image_hash_groups": len(duplicate_hashes)},
        "dataset_manifest_sha256": manifest_hash,
        "contact_sheet": sheet_rel,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "qa-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"# Synthetic Dataset QA — {report['status']}", "", f"Mode: `{report['mode']}`",
             f"Dataset manifest SHA-256: `{manifest_hash}`", f"Verified PNGs/annotations: {checked_images}/{checked_annotations}",
             f"Contact sheet: `{sheet_rel}`", "", "## Counts", "", "```json",
             json.dumps(report["counts"], indent=2, sort_keys=True), "```", "", "## Errors", ""]
    lines += [f"- {e}" for e in errors] if errors else ["- None"]
    (report_dir / "qa-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Validate the exact 18-image benchmark profile")
    parser.add_argument("--report-dir", type=Path, help="Where to write QA report and deterministic contact sheet")
    args = parser.parse_args()
    report = validate_dataset(args.dataset_dir, smoke=args.smoke, report_dir=args.report_dir)
    printable = {**report, "errors": report["errors"][:30], "error_count": len(report["errors"])}
    print(json.dumps(printable, indent=2, sort_keys=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
