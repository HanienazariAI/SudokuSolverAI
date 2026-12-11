"""Resumable full synthetic-data generator; full runs require explicit approval."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.font_assignment import (
    FONT_ASSIGNMENT_NAMESPACE, FONT_ASSIGNMENT_SEED, FONT_ASSIGNMENT_VERSION,
    FONT_ORDER, SCHEMA_NAME as FONT_SCHEMA_NAME, SCHEMA_VERSION as FONT_SCHEMA_VERSION,
    assign_fonts, load_selection_manifest, validate_assignments,
)
from src.crop_policy import canonical_crop_quad
from src.geometry import transform_edge_points
from src.render_augmentations import RETRY_LIMIT, VARIANTS, _sample_parameters, render_variant
from src.render_clean import (
    BOARD_MAX, BOARD_MIN, CELL_PITCH, CROP_POLICY_VERSION, CORNER_ORDER,
    FINAL_SIZE, FONT_SPECS, INNER_CROP_INSET, MANIFEST_SHA256,
    _encode_png, default_font_directory, render_clean,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "metadata/manifests/sudoku-2000-selection.csv"
FONT_MANIFEST = ROOT / "metadata/manifests/sudoku-2000-font-assignments.csv"
PARAMETER_MANIFEST = ROOT / "metadata/manifests/stage4c-train-augmentation-parameters.jsonl.gz"
PILOT_SELECTION = ROOT / "metadata/manifests/sudoku-pilot-100-selection.csv"
EXPECTED_SOURCE_SHA256 = MANIFEST_SHA256
EXPECTED_FONT_MANIFEST_SHA256 = "00fdf3df3449c85c116919032b927e6082d9af1418aa9b999b7903a9186048f3"
EXPECTED_PARAMETER_SHA256 = "38dc0a88a07e10dbc2a085d684d84c341e91d6abc0e09e845286152d6a3d3c9a"
DEFAULT_OUTPUT = ROOT / "data/synthetic/full-dataset-v1"
BENCHMARK_OUTPUT = ROOT / "data/synthetic/stage4d-benchmark"
RUN_SCHEMA = "sudoku-synthetic-dataset-run"
RUN_SCHEMA_VERSION = 1


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=path.name + ".", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8") + b"\n"


def contains_expected(actual: Any, expected: Any) -> bool:
    """Compare immutable sampled fields while allowing renderer-derived additions."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and contains_expected(actual[k], v)
                                                for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            contains_expected(a, e) for a, e in zip(actual, expected)
        )
    return actual == expected


def load_parameters() -> dict[tuple[str, str, int], dict[str, Any]]:
    if file_sha256(PARAMETER_MANIFEST) != EXPECTED_PARAMETER_SHA256:
        raise ValueError("Pinned Train augmentation parameter manifest hash mismatch")
    result: dict[tuple[str, str, int], dict[str, Any]] = {}
    with gzip.open(PARAMETER_MANIFEST, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["puzzle_id"], row["variant_id"], int(row["attempt_index"]))
            if key in result or row["split"] != "train":
                raise ValueError(f"Duplicate or non-Train parameter record: {key}")
            result[key] = row
    if len(result) != 40_000:
        raise ValueError(f"Expected 40,000 Train parameter records, found {len(result)}")
    return result


def load_inputs() -> tuple[list[dict[str, str]], dict[str, Any], dict[tuple[str, str, int], dict[str, Any]], dict[str, str]]:
    if file_sha256(SOURCE_MANIFEST) != EXPECTED_SOURCE_SHA256:
        raise ValueError("Pinned Sudoku selection manifest hash mismatch")
    if file_sha256(FONT_MANIFEST) != EXPECTED_FONT_MANIFEST_SHA256:
        raise ValueError("Pinned font assignment manifest hash mismatch")
    rows = load_selection_manifest(SOURCE_MANIFEST)
    assignments = assign_fonts(rows)
    if len(rows) != 2_000 or len({r["puzzle_id"] for r in rows}) != 2_000:
        raise ValueError("Expected 2,000 unique source puzzle IDs")
    split_counts = Counter(r["split"] for r in rows)
    if split_counts != Counter({"train": 1600, "validation": 200, "test": 200}):
        raise ValueError(f"Unexpected split counts: {dict(split_counts)}")
    assignment_map = {item.puzzle_id: item for item in assignments}
    if len(assignment_map) != 2_000:
        raise ValueError("Font assignments are not unique and complete")
    validate_assignments(assignments)
    parameter_map = load_parameters()
    train_ids = {r["puzzle_id"] for r in rows if r["split"] == "train"}
    expected_parameter_keys = {
        (pid, variant, attempt)
        for pid in train_ids for variant in VARIANTS[1:] for attempt in range(RETRY_LIMIT)
    }
    if set(parameter_map) != expected_parameter_keys:
        raise ValueError("Pinned augmentation schedule does not exactly cover Train × variants × attempts")
    fonts = {font_id: FONT_SPECS[font_id].sha256 for font_id in FONT_ORDER}
    for font_id, expected_hash in fonts.items():
        font_path = default_font_directory() / FONT_SPECS[font_id].filename
        if not font_path.is_file() or file_sha256(font_path) != expected_hash:
            raise ValueError(f"Missing or hash-mismatched verified font binary: {font_id}")
    metadata = {
        "schema_name": RUN_SCHEMA,
        "schema_version": RUN_SCHEMA_VERSION,
        "source_manifest_sha256": EXPECTED_SOURCE_SHA256,
        "font_assignment_manifest_sha256": EXPECTED_FONT_MANIFEST_SHA256,
        "augmentation_parameter_manifest_sha256": EXPECTED_PARAMETER_SHA256,
        "font_assignment_seed": FONT_ASSIGNMENT_SEED,
        "font_assignment_version": FONT_ASSIGNMENT_VERSION,
        "augmentation_master_seed": 20261113,
        "crop_policy_version": CROP_POLICY_VERSION,
        "crop_inset_px": INNER_CROP_INSET,
        "variants": list(VARIANTS),
        "font_file_sha256": fonts,
    }
    return rows, assignment_map, parameter_map, metadata


def _assignment_metadata(assignment: Any) -> dict[str, Any]:
    return {
        "schema_name": FONT_SCHEMA_NAME,
        "schema_version": FONT_SCHEMA_VERSION,
        "namespace": FONT_ASSIGNMENT_NAMESPACE,
        "font_assignment_seed": FONT_ASSIGNMENT_SEED,
        "font_assignment_version": FONT_ASSIGNMENT_VERSION,
        "font_id": assignment.font_id,
        "canonical_font_order": list(FONT_ORDER),
        "within_split_rank": assignment.rank,
        "assignment_sha256": assignment.assignment_sha256,
    }


def render_record(row: dict[str, str], assignment: Any, variant: str,
                  relative_image_path: str, run_id: str,
                  parameter_map: dict[tuple[str, str, int], dict[str, Any]]) -> tuple[bytes, dict[str, Any]]:
    if variant == "v00_clean":
        image, annotation = render_clean(
            puzzle_id=row["puzzle_id"], puzzle=row["puzzle"], split=row["split"],
            font_id=assignment.font_id, image_relpath=relative_image_path,
        )
        annotation["font_assignment"] = _assignment_metadata(assignment)
        attempt_history: list[dict[str, Any]] = []
        attempt_index = 0
    else:
        image, annotation = render_variant(
            puzzle_id=row["puzzle_id"], puzzle=row["puzzle"], split=row["split"],
            font_id=assignment.font_id, variant_id=variant, image_relpath=relative_image_path,
        )
        attempt_history = annotation["augmentation"]["attempt_history"]
        attempt_index = int(annotation["augmentation"]["attempt_index"])
        for history in attempt_history:
            key = (row["puzzle_id"], variant, int(history["attempt_index"]))
            if row["split"] == "train":
                expected = parameter_map[key]
                if not contains_expected(history["parameters"], expected["parameters"]) or not contains_expected(history["parameter_seeds_u64_hex"], expected["parameter_seeds_u64_hex"]):
                    raise ValueError(f"Rendered augmentation differs from immutable Train schedule at {key}")
            else:
                expected_parameters, expected_seeds = _sample_parameters(*key)
                if not contains_expected(history["parameters"], expected_parameters) or not contains_expected(history["parameter_seeds_u64_hex"], expected_seeds):
                    raise ValueError(f"Nondeterministic augmentation values at {key}")
    annotation["font_assignment"] = _assignment_metadata(assignment)
    annotation["image_path"] = relative_image_path
    annotation["dataset_run"] = {
        "run_id": run_id,
        "run_schema": RUN_SCHEMA,
        "run_schema_version": RUN_SCHEMA_VERSION,
        "crop_policy_version": CROP_POLICY_VERSION,
        "selected_attempt_index": attempt_index,
        "attempt_history": attempt_history,
    }
    return _encode_png(image), annotation


def valid_existing_pair(image_path: Path, annotation_path: Path, row: dict[str, str],
                        assignment: Any, variant: str, image_rel: str,
                        parameter_map: dict[tuple[str, str, int], dict[str, Any]],
                        output_root: Path) -> dict[str, Any] | None:
    try:
        image_bytes = image_path.read_bytes()
        annotation_bytes = annotation_path.read_bytes()
        ann = json.loads(annotation_bytes.decode("utf-8"))
        if sha256_bytes(image_bytes) != ann["image"]["sha256"]:
            return None
        with Image.open(image_path) as im:
            im.verify()
            if im.format != "PNG" or im.mode != "RGB" or im.size != (FINAL_SIZE, FINAL_SIZE):
                return None
        if ann.get("schema_name") != "sudoku-image-annotation" or ann.get("schema_version") != 1:
            return None
        if (ann.get("puzzle_id") != row["puzzle_id"] or ann.get("split") != row["split"]
                or ann.get("variant_id") != variant or ann.get("image_path") != image_rel
                or ann.get("puzzle") != row["puzzle"] or "solution" in ann):
            return None
        if (ann.get("font_assignment", {}).get("font_id") != assignment.font_id
                or ann.get("renderer", {}).get("font", {}).get("font_id") != assignment.font_id):
            return None
        if ann.get("source_selection_manifest_sha256") != EXPECTED_SOURCE_SHA256:
            return None
        if ann.get("dataset_run", {}).get("run_id") != "stage4d-full-v1":
            return None
        if ann.get("renderer", {}).get("crop_policy") != {
            "version": CROP_POLICY_VERSION, "inset_px": 4, "base_crop_dimensions_px": [42, 42],
            "bounds_semantics": "edge-coordinate_half-open",
        }:
            return None
        cells = ann.get("geometry", {}).get("cells", [])
        if len(cells) != 81 or "".join(str(c.get("label")) for c in cells) != row["puzzle"]:
            return None
        if any(c.get("is_blank") != (row["puzzle"][i] == "0") for i, c in enumerate(cells)):
            return None
        H = ann.get("geometry", {}).get("source_to_final_edge_matrix")
        if H is None:
            return None
        grid = ann["geometry"].get("grid_intersections_final_px", [])
        expected_grid = [[transform_edge_points(H, [[BOARD_MIN + CELL_PITCH*c, BOARD_MIN + CELL_PITCH*r]])[0].tolist()
                          for c in range(10)] for r in range(10)]
        if len(grid) != 10 or any(len(line) != 10 for line in grid) or not np.allclose(grid, expected_grid, rtol=0, atol=1e-6):
            return None
        expected_board = transform_edge_points(H, [[BOARD_MIN,BOARD_MIN],[BOARD_MAX,BOARD_MIN],
                                                   [BOARD_MAX,BOARD_MAX],[BOARD_MIN,BOARD_MAX]])
        if not np.allclose(ann["geometry"].get("board_quad_final_px"), expected_board, rtol=0, atol=1e-6):
            return None
        if ann["geometry"].get("corner_order") != list(CORNER_ORDER):
            return None
        for i, cell in enumerate(cells):
            rr, cc = divmod(i, 9)
            if cell.get("row") != rr + 1 or cell.get("column") != cc + 1:
                return None
            expected_crop = transform_edge_points(H, canonical_crop_quad(rr + 1, cc + 1))
            actual_crop = cell.get("inner_crop_quad_final_px")
            if not np.allclose(expected_crop, actual_crop, rtol=0, atol=1e-6):
                return None
            x0, y0 = BOARD_MIN + cc * CELL_PITCH, BOARD_MIN + rr * CELL_PITCH
            expected_cell = transform_edge_points(H, [[x0,y0],[x0+CELL_PITCH,y0],
                                                       [x0+CELL_PITCH,y0+CELL_PITCH],[x0,y0+CELL_PITCH]])
            if not np.allclose(expected_cell, cell.get("cell_quad_final_px"), rtol=0, atol=1e-6):
                return None
            crop = np.asarray(actual_crop, dtype=np.float64)
            bounds = cell.get("inner_crop_bounds_final_px", {})
            if (bounds.get("x_min_inclusive") != int(np.floor(crop[:, 0].min()))
                    or bounds.get("y_min_inclusive") != int(np.floor(crop[:, 1].min()))
                    or bounds.get("x_max_exclusive") != int(np.ceil(crop[:, 0].max()))
                    or bounds.get("y_max_exclusive") != int(np.ceil(crop[:, 1].max()))):
                return None
        if variant != "v00_clean":
            if ann.get("augmentation", {}).get("attempt_index") != ann.get("dataset_run", {}).get("selected_attempt_index"):
                return None
            for history in ann["augmentation"].get("attempt_history", []):
                key = (row["puzzle_id"], variant, int(history["attempt_index"]))
                if row["split"] == "train":
                    expected = parameter_map[key]
                    if not contains_expected(history["parameters"], expected["parameters"]) or not contains_expected(history["parameter_seeds_u64_hex"], expected["parameter_seeds_u64_hex"]):
                        return None
                else:
                    p, seeds = _sample_parameters(*key)
                    if not contains_expected(history["parameters"], p) or not contains_expected(history["parameter_seeds_u64_hex"], seeds):
                        return None
        augmentation = ann.get("augmentation", {})
        attempt_history = augmentation.get("attempt_history", [])
        if ann.get("dataset_run", {}).get("attempt_history", []) != attempt_history:
            return None
        selected_attempt = int(ann.get("dataset_run", {}).get("selected_attempt_index", 0))
        selected_record = next(
            (item for item in attempt_history if int(item.get("attempt_index", -1)) == selected_attempt),
            None,
        )
        if variant != "v00_clean" and selected_record is None:
            return None
        return {
            "puzzle_id": row["puzzle_id"], "split": row["split"], "font_id": assignment.font_id,
            "variant_id": variant, "attempt_index": ann["dataset_run"]["selected_attempt_index"],
            "selected_parameters": selected_record.get("parameters", {}) if selected_record else {},
            "selected_parameter_seeds_u64_hex": selected_record.get("parameter_seeds_u64_hex", {}) if selected_record else {},
            "image_path": image_rel, "annotation_path": annotation_path.relative_to(output_root).as_posix(),
            "image_sha256": sha256_bytes(image_bytes), "annotation_sha256": sha256_bytes(annotation_bytes),
            "image_bytes": len(image_bytes), "annotation_bytes": len(annotation_bytes),
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def save_pair(image_path: Path, annotation_path: Path, image_bytes: bytes, annotation: dict[str, Any]) -> None:
    annotation_bytes = canonical_json_bytes(annotation)
    # Each file replacement is atomic. If interrupted between replacements, resume
    # detects the pair mismatch and regenerates that pair before accepting it.
    atomic_write(image_path, image_bytes)
    atomic_write(annotation_path, annotation_bytes)


def choose_benchmark_rows(rows: list[dict[str, str]], assignment_map: dict[str, Any]) -> list[dict[str, str]]:
    chosen: list[dict[str, str]] = []
    used_fonts: set[str] = set()
    for row in rows:
        if row["split"] == "train":
            font = assignment_map[row["puzzle_id"]].font_id
            if font not in used_fonts:
                used_fonts.add(font)
                chosen.append(row)
        if len(chosen) == len(FONT_ORDER):
            break
    if used_fonts != set(FONT_ORDER):
        raise ValueError("Could not find one Train puzzle for every font")
    return chosen


def run(output: Path, benchmark: bool = False) -> dict[str, Any]:
    rows, assignment_map, parameter_map, run_config = load_inputs()
    output = output.resolve()
    if output.resolve() == (ROOT / "data/synthetic/pilot-stage4c").resolve():
        raise ValueError("Historical Stage 4C Pilot path is protected")
    if not output.resolve().is_relative_to((ROOT / "data/synthetic").resolve()):
        raise ValueError("Output must be under data/synthetic")
    if benchmark:
        rows = choose_benchmark_rows(rows, assignment_map)
    config = {**run_config, "mode": "benchmark" if benchmark else "full", "puzzle_count": len(rows),
              "expected_images": len(rows) * len(VARIANTS)}
    config_path = output / "run-config.json"
    if output.exists():
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise FileExistsError(f"Output exists without matching run configuration: {output}")
    else:
        output.mkdir(parents=True)
        atomic_write(config_path, json.dumps(config, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    started = time.perf_counter()
    records: dict[tuple[str, str], dict[str, Any]] = {}
    processed = 0
    progress_path = output / "progress.jsonl"
    with progress_path.open("a", encoding="utf-8", newline="\n") as progress:
        for row in rows:
            pid, split = row["puzzle_id"], row["split"]
            assignment = assignment_map[pid]
            for variant in VARIANTS:
                stem = f"{pid}__{variant}__{assignment.font_id}"
                image_rel = (Path("images") / split / assignment.font_id / f"{stem}.png").as_posix()
                ann_rel = (Path("annotations") / split / assignment.font_id / f"{stem}.json").as_posix()
                image_path, annotation_path = output / image_rel, output / ann_rel
                current = valid_existing_pair(image_path, annotation_path, row, assignment, variant, image_rel, parameter_map, output) \
                    if image_path.is_file() and annotation_path.is_file() else None
                if current is None:
                    image_bytes, annotation = render_record(row, assignment, variant, image_rel, "stage4d-full-v1", parameter_map)
                    save_pair(image_path, annotation_path, image_bytes, annotation)
                    current = valid_existing_pair(image_path, annotation_path, row, assignment, variant, image_rel, parameter_map, output)
                    if current is None:
                        raise RuntimeError(f"Generated pair failed self-validation: {stem}")
                    state = "generated"
                else:
                    state = "reused_on_resume"
                key = (pid, variant)
                if key in records:
                    raise ValueError(f"Duplicate output identity: {key}")
                records[key] = current
                processed += 1
                progress.write(json.dumps({"processed": processed, "total": config["expected_images"],
                                           "identity": key, "status": state}, separators=(",", ":")) + "\n")
                if processed % 100 == 0:
                    progress.flush()
                    os.fsync(progress.fileno())
                    print(f"progress {processed}/{config['expected_images']} ({processed/config['expected_images']:.1%})")
    expected_ids = {r["puzzle_id"] for r in rows}
    expected_keys = {(pid, variant) for pid in expected_ids for variant in VARIANTS}
    if set(records) != expected_keys:
        raise RuntimeError("Output set is incomplete or contains unexpected records")
    expected_image_paths = {r["image_path"] for r in records.values()}
    expected_annotation_paths = {r["annotation_path"] for r in records.values()}
    actual_image_paths = {p.relative_to(output).as_posix() for p in (output / "images").rglob("*.png")}
    actual_annotation_paths = {p.relative_to(output).as_posix() for p in (output / "annotations").rglob("*.json")}
    if actual_image_paths != expected_image_paths:
        raise RuntimeError("Dataset image directory contains missing or unexpected files")
    if actual_annotation_paths != expected_annotation_paths:
        raise RuntimeError("Dataset annotation directory contains missing or unexpected files")
    split_counts = Counter(row["split"] for row in rows)
    expected_split_images = {s: n * len(VARIANTS) for s, n in split_counts.items()}
    actual_split_images = dict(Counter(r["split"] for r in records.values()))
    if expected_split_images != actual_split_images:
        raise RuntimeError(f"Split image counts differ: {actual_split_images} != {expected_split_images}")
    manifest_records = [records[key] for key in sorted(records)]
    manifest_path = output / "dataset-manifest.jsonl"
    manifest_bytes = b"".join(canonical_json_bytes(record) for record in manifest_records)
    atomic_write(manifest_path, manifest_bytes)
    hashes_by_image: dict[str, list[tuple[str, str]]] = {}
    for (puzzle_id, variant_id), record in records.items():
        hashes_by_image.setdefault(record["image_sha256"], []).append((puzzle_id, variant_id))
    duplicate_hash_groups = {
        digest: identities for digest, identities in hashes_by_image.items() if len(identities) > 1
    }
    summary = {
        "schema_name": RUN_SCHEMA, "schema_version": RUN_SCHEMA_VERSION,
        "run_config": config, "puzzles": len(rows), "images": len(records),
        "split_image_counts": actual_split_images,
        "variant_image_counts": dict(Counter(r["variant_id"] for r in records.values())),
        "font_image_counts": dict(Counter(r["font_id"] for r in records.values())),
        "duplicate_image_hash_groups": duplicate_hash_groups,
        "image_bytes": sum(r["image_bytes"] for r in records.values()),
        "annotation_bytes": sum(r["annotation_bytes"] for r in records.values()),
        "manifest_sha256": file_sha256(manifest_path),
        "run_elapsed_seconds": round(time.perf_counter() - started, 3),
        "status": "benchmark_complete" if benchmark else "generation_complete",
    }
    atomic_write(output / "run-summary.json", json.dumps(summary, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Generate only 18 images (one Train puzzle per font × six variants)")
    parser.add_argument("--output", type=Path, help="Output directory under data/synthetic")
    parser.add_argument("--resume", action="store_true", help="Resume only when run-config.json matches existing settings")
    parser.add_argument("--confirm-full-generation", action="store_true",
                        help="Required safety acknowledgement for the 12,000-image full run")
    args = parser.parse_args()
    if not args.benchmark and not args.confirm_full_generation:
        parser.error("Full generation is gated; pass --confirm-full-generation only after explicit owner approval")
    output = args.output or (BENCHMARK_OUTPUT if args.benchmark else DEFAULT_OUTPUT)
    if output.exists() and not args.resume:
        raise FileExistsError("Output already exists; use --resume after checking the directory")
    print(json.dumps(run(output, args.benchmark), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
