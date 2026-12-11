"""Create separate 4 px crop metadata for the historical 3 px Stage 4C Pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from src.crop_policy import derive_annotation_crop_metadata


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/synthetic/pilot-stage4c"
DEFAULT_OUTPUT = ROOT / "data/synthetic/pilot-stage4c-derived-crops-v2/derived-crop-metadata.jsonl"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_records(input_root: Path) -> list[dict[str, Any]]:
    run_manifest = input_root / "pilot-run-manifest.json"
    if not run_manifest.is_file():
        raise FileNotFoundError(f"Pilot run manifest not found: {run_manifest}")
    run_hash = sha256_file(run_manifest)
    annotations_root = input_root / "annotations"
    paths = sorted(annotations_root.rglob("*.json"))
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for annotation_path in paths:
        annotation_bytes = annotation_path.read_bytes()
        annotation = json.loads(annotation_bytes)
        puzzle_id = annotation.get("puzzle_id")
        identity = (puzzle_id or "", annotation.get("variant_id", ""))
        if not puzzle_id or identity in seen:
            raise ValueError(f"Missing or duplicate puzzle/variant annotation identity: {annotation_path}")
        seen.add(identity)
        image_declared = PurePosixPath(annotation["image_path"])
        if image_declared.is_absolute() or ".." in image_declared.parts or "images" not in image_declared.parts:
            raise ValueError(f"Unsafe or unexpected image path in {annotation_path}")
        images_index = image_declared.parts.index("images")
        image_rel = Path("images", *image_declared.parts[images_index + 1:])
        image_path = input_root / image_rel
        if not image_path.is_file():
            raise FileNotFoundError(f"Pilot image missing: {image_path}")
        image_hash = sha256_file(image_path)
        if image_hash != annotation.get("image", {}).get("sha256"):
            raise ValueError(f"Pilot image hash mismatch: {image_path}")
        crop_metadata = derive_annotation_crop_metadata(annotation)
        records.append({
            "schema_name": "sudoku-derived-crop-record",
            "schema_version": 1,
            "source_pilot_run_manifest_sha256": run_hash,
            "source_annotation_path": annotation_path.relative_to(input_root).as_posix(),
            "source_annotation_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
            "source_image_path": image_rel.as_posix(),
            "source_image_sha256": image_hash,
            "puzzle_id": annotation["puzzle_id"],
            "split": annotation["split"],
            "variant_id": annotation["variant_id"],
            "font_id": annotation["renderer"]["font"]["font_id"],
            "crop": crop_metadata,
        })
    if len(records) != 600:
        raise ValueError(f"Expected 600 historical Pilot annotations, found {len(records)}")
    if len({(r["puzzle_id"], r["variant_id"]) for r in records}) != 600:
        raise ValueError("Duplicate puzzle/variant identities in Pilot annotations")
    return records


def write_records(records: list[dict[str, Any]], output_path: Path) -> None:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite derived crop metadata: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", delete=False,
                                         dir=output_path.parent, prefix="crop-meta-", suffix=".tmp") as stream:
            temporary = Path(stream.name)
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":"), allow_nan=False) + "\n")
        os.replace(temporary, output_path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    records = build_records(args.input_root)
    write_records(records, args.output)
    print(json.dumps({
        "records": len(records),
        "cells": sum(len(record["crop"]["cells"]) for record in records),
        "crop_policy_version": records[0]["crop"]["crop_policy_version"],
        "inset_px": records[0]["crop"]["inset_px"],
        "source_run_manifest_sha256": records[0]["source_pilot_run_manifest_sha256"],
        "output": str(args.output),
        "output_sha256": sha256_file(args.output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
