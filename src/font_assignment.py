"""Reproducible per-split font assignment for the pinned Sudoku selection."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.render_clean import FONT_SPECS, MANIFEST_SHA256


SCHEMA_NAME = "sudoku-font-assignment"
SCHEMA_VERSION = 1
FONT_ASSIGNMENT_NAMESPACE = "font-assignment-v1"
FONT_ASSIGNMENT_VERSION = "font-assignment-v2"
FONT_ASSIGNMENT_SEED = 20261111
FONT_ORDER = ("roboto", "liberation_serif", "dejavu_sans_mono")
EXPECTED_COUNTS = {
    "train": {"roboto": 534, "liberation_serif": 533, "dejavu_sans_mono": 533},
    "validation": {"roboto": 67, "liberation_serif": 67, "dejavu_sans_mono": 66},
    "test": {"roboto": 67, "liberation_serif": 67, "dejavu_sans_mono": 66},
}


def canonical_json_bytes(record: dict[str, Any]) -> bytes:
    """Serialize the approved finite, integer/string-only identity records."""
    return json.dumps(
        record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def font_assignment_record(puzzle_id: str) -> dict[str, Any]:
    return {
        "font_assignment_seed": FONT_ASSIGNMENT_SEED,
        "font_assignment_version": FONT_ASSIGNMENT_VERSION,
        "namespace": FONT_ASSIGNMENT_NAMESPACE,
        "puzzle_id": puzzle_id,
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
    }


def font_assignment_digest(puzzle_id: str) -> str:
    return hashlib.sha256(canonical_json_bytes(font_assignment_record(puzzle_id))).hexdigest()


@dataclass(frozen=True)
class FontAssignment:
    puzzle_id: str
    split: str
    font_id: str
    rank: int
    assignment_sha256: str


def load_selection_manifest(path: Path) -> list[dict[str, str]]:
    """Read and validate the immutable source selection manifest."""
    raw = path.read_bytes()
    actual_hash = hashlib.sha256(raw).hexdigest()
    if actual_hash != MANIFEST_SHA256:
        raise ValueError(f"Selection manifest SHA-256 mismatch: {actual_hash}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"puzzle_id", "puzzle", "solution", "split"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"Selection manifest lacks columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    seen: set[str] = set()
    for index, row in enumerate(rows, start=2):
        puzzle_id = row["puzzle_id"]
        if puzzle_id in seen:
            raise ValueError(f"Duplicate puzzle_id at manifest line {index}: {puzzle_id}")
        seen.add(puzzle_id)
        if row["split"] not in EXPECTED_COUNTS:
            raise ValueError(f"Unknown split at manifest line {index}: {row['split']}")
        if len(puzzle_id) != 64 or any(ch not in "0123456789abcdef" for ch in puzzle_id):
            raise ValueError(f"Invalid puzzle_id at manifest line {index}: {puzzle_id}")
        if len(row["puzzle"]) != 81 or any(ch not in "0123456789" for ch in row["puzzle"]):
            raise ValueError(f"Invalid puzzle string at manifest line {index}")
    actual_splits = Counter(row["split"] for row in rows)
    expected_splits = {"train": 1600, "validation": 200, "test": 200}
    if dict(actual_splits) != expected_splits:
        raise ValueError(f"Unexpected split sizes: {dict(actual_splits)}")
    return rows


def assign_fonts(rows: list[dict[str, str]]) -> list[FontAssignment]:
    """Rank independently in each existing split, then cycle canonical fonts."""
    by_split: dict[str, list[dict[str, str]]] = {name: [] for name in EXPECTED_COUNTS}
    ids: set[str] = set()
    for row in rows:
        puzzle_id, split = row["puzzle_id"], row["split"]
        if puzzle_id in ids:
            raise ValueError(f"Duplicate puzzle_id: {puzzle_id}")
        ids.add(puzzle_id)
        if split not in by_split:
            raise ValueError(f"Unknown split: {split}")
        by_split[split].append(row)

    result: list[FontAssignment] = []
    for split in ("train", "validation", "test"):
        ranked = sorted(
            by_split[split],
            key=lambda row: (font_assignment_digest(row["puzzle_id"]), row["puzzle_id"]),
        )
        for rank, row in enumerate(ranked):
            result.append(FontAssignment(
                puzzle_id=row["puzzle_id"], split=split,
                font_id=FONT_ORDER[rank % len(FONT_ORDER)], rank=rank,
                assignment_sha256=font_assignment_digest(row["puzzle_id"]),
            ))
    return result


def validate_assignments(assignments: list[FontAssignment]) -> dict[str, dict[str, int]]:
    if len(assignments) != 2000 or len({item.puzzle_id for item in assignments}) != 2000:
        raise ValueError("Assignments must cover 2,000 unique puzzles")
    counts = {split: dict(Counter(item.font_id for item in assignments if item.split == split))
              for split in ("train", "validation", "test")}
    for split, expected in EXPECTED_COUNTS.items():
        if counts[split] != expected:
            raise ValueError(f"Unexpected {split} font quotas: {counts[split]}")
    if any(item.font_id not in FONT_SPECS for item in assignments):
        raise ValueError("Assignment contains an unknown font")
    return counts


@lru_cache(maxsize=1)
def _default_assignment_lookup() -> dict[str, FontAssignment]:
    project_root = Path(__file__).resolve().parents[1]
    source = project_root / "metadata" / "manifests" / "sudoku-2000-selection.csv"
    assigned = assign_fonts(load_selection_manifest(source))
    validate_assignments(assigned)
    return {item.puzzle_id: item for item in assigned}


def get_assignment(puzzle_id: str) -> FontAssignment:
    """Return the pinned assignment and fail if a caller supplies another font/split."""
    try:
        return _default_assignment_lookup()[puzzle_id.lower()]
    except KeyError as exc:
        raise ValueError(f"Puzzle ID is not in the pinned selection manifest: {puzzle_id}") from exc


def write_assignment_manifest(assignments: list[FontAssignment], path: Path) -> None:
    validate_assignments(assignments)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["puzzle_id", "split", "font_id", "font_assignment_rank", "assignment_sha256",
              "font_assignment_seed", "font_assignment_version", "source_selection_manifest_sha256"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for item in assignments:
            writer.writerow({
                "puzzle_id": item.puzzle_id,
                "split": item.split,
                "font_id": item.font_id,
                "font_assignment_rank": item.rank,
                "assignment_sha256": item.assignment_sha256,
                "font_assignment_seed": FONT_ASSIGNMENT_SEED,
                "font_assignment_version": FONT_ASSIGNMENT_VERSION,
                "source_selection_manifest_sha256": MANIFEST_SHA256,
            })


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    source = project_root / "metadata" / "manifests" / "sudoku-2000-selection.csv"
    output = project_root / "metadata" / "manifests" / "sudoku-2000-font-assignments.csv"
    assigned = assign_fonts(load_selection_manifest(source))
    counts = validate_assignments(assigned)
    write_assignment_manifest(assigned, output)
    print(f"Wrote {len(assigned)} assignments to {output}")
    for split, split_counts in counts.items():
        print(f"{split}: {split_counts}")
