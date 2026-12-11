"""Validate the local official iCoSys Sudoku V2 files and build safe metadata.

This tool never downloads data, changes source files, creates cell crops, or
trains/tunes a model. The official test images are opened only to verify image
integrity and grid-corner annotation alignment in clearly labelled QA sheets.
The public manifest contains a SHA-256 puzzle fingerprint, never a puzzle
string or raw 9x9 annotation.

Run from the project root after placing the pinned official files under
data/external/icosys-v2/:

    python src/validate_icosys.py

Optional paths can be supplied with --dataset-root, --manifest, --provenance,
and --qa-dir. A manifest is written only if structural and policy validation
has no errors. Warnings, including the expected missing outline for image103,
are retained in the manifest and report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont, ImageOps


SOURCE_REPOSITORY = "https://github.com/wichtounet/sudoku_dataset"
SOURCE_COMMIT = "0db6de036b80b4e8e4574abe6e15026331bd5c2c"
SOURCE_TREE = "fce3acd7de0cbf5a8aa6103eeb2032e4d5f5ba79"
EXPECTED_GIT_BLOBS = {
    "v2_train.tar.bz2": "f2db2f01774292d6ecbc1624a1208a6c40272995",
    "v2_test.tar.bz2": "009a6138e56b2eb3f2ce3c3b3e723b521092a4e8",
}
EXPECTED_TEXT_GIT_BLOBS = {
    "datasets/v2_train.desc": "e1828cd84dc3774ee8a72c614a2bf1708f4e71ab",
    "datasets/v2_test.desc": "9f2b928f9e3860b90070ef95fe3f9ad6e5ec4312",
    "outlines_sorted.csv": "f48330be7456aa413d71c2cc0617d729a380f8fc",
}
EXPECTED_MISSING_OUTLINE = "image103"
EXPECTED_COUNTS = {"train": 160, "test": 40}
EXPECTED_CROSS_SPLIT_GROUPS = 15
EXPECTED_OVERLAP_TRAIN = 94
EXPECTED_DEV_ONLY_TRAIN = 66

MANIFEST_FIELDS = [
    "image_id",
    "image_path",
    "annotation_path",
    "official_split",
    "puzzle_id",
    "puzzle_group_size",
    "puzzle_in_official_test",
    "crosses_official_split",
    "policy_bucket",
    "has_outline",
    "p1_x",
    "p1_y",
    "p2_x",
    "p2_y",
    "p3_x",
    "p3_y",
    "p4_x",
    "p4_y",
    "actual_image_width",
    "actual_image_height",
    "metadata_resolution_raw",
    "resolution_status",
    "image_sha256",
    "annotation_sha256",
    "validation_status",
    "validation_flags",
    "notes",
]

RESOLUTION_PATTERN = re.compile(r"^\s*(\d+)\s*x\s*(\d+)\s*:")
IMAGE_ID_PATTERN = re.compile(r"^image\d+$")


@dataclass
class IssueLog:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    policies: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warning(self, message: str) -> None:
        self.warnings.append(message)

    def policy(self, message: str) -> None:
        self.policies.append(message)

    def information(self, message: str) -> None:
        self.info.append(message)


@dataclass
class ImageRecord:
    image_id: str
    relative_image: str
    relative_annotation: str
    split: str
    puzzle: str
    phone: str
    metadata_resolution: str
    width: int
    height: int
    oriented_width: int
    oriented_height: int
    image_bytes: int
    image_sha256: str
    annotation_sha256: str
    outline: tuple[tuple[float, float], ...] | None = None
    flags: set[str] = field(default_factory=set)
    notes: set[str] = field(default_factory=set)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    payload = f"blob {len(data)}\0".encode("ascii") + data
    return hashlib.sha1(payload).hexdigest()


def natural_image_key(image_id: str) -> tuple[int, str]:
    return (int(image_id[5:]), image_id)


def parse_descriptor(path: Path, split: str, root: Path, issues: IssueLog) -> list[tuple[str, Path]]:
    if not path.is_file():
        issues.error(f"Missing official descriptor: {path}")
        return []
    seen: set[str] = set()
    entries: list[tuple[str, Path]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        item = raw.strip()
        if not item:
            continue
        posix = PurePosixPath(item)
        if posix.is_absolute() or ".." in posix.parts or len(posix.parts) != 2 or posix.parts[0] != "images":
            issues.error(f"Invalid {split} descriptor path at line {line_number}: {item!r}")
            continue
        filename = posix.name
        if not filename.lower().endswith(".jpg"):
            issues.error(f"Non-JPEG entry in {split} descriptor at line {line_number}: {item!r}")
            continue
        image_id = filename[:-4]
        if not IMAGE_ID_PATTERN.fullmatch(image_id):
            issues.error(f"Unexpected image ID in {split} descriptor at line {line_number}: {image_id!r}")
            continue
        if image_id in seen:
            issues.error(f"Duplicate image ID in {split} descriptor: {image_id}")
            continue
        seen.add(image_id)
        entries.append((image_id, root / f"v2_{split}" / filename))
    return entries


def parse_annotation(path: Path, image_id: str) -> tuple[str, str, str] | None:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 11:
        raise ValueError(f"expected 11 lines, found {len(lines)}")
    phone = lines[0].strip()
    metadata_resolution = lines[1].strip()
    rows: list[str] = []
    for row_index, raw in enumerate(lines[2:], 1):
        values = raw.split()
        if len(values) != 9:
            raise ValueError(f"row {row_index} has {len(values)} cells, expected 9")
        if any(len(value) != 1 or value not in "0123456789" for value in values):
            raise ValueError(f"row {row_index} contains a symbol outside 0-9")
        rows.append("".join(values))
    puzzle = "".join(rows)
    grid = [puzzle[offset : offset + 9] for offset in range(0, 81, 9)]
    units: list[tuple[str, str]] = []
    units.extend((f"row {i + 1}", row) for i, row in enumerate(grid))
    units.extend((f"column {c + 1}", "".join(grid[r][c] for r in range(9))) for c in range(9))
    for box_row in range(0, 9, 3):
        for box_col in range(0, 9, 3):
            box = "".join(grid[r][c] for r in range(box_row, box_row + 3) for c in range(box_col, box_col + 3))
            units.append((f"box {box_row // 3 + 1},{box_col // 3 + 1}", box))
    for label, unit in units:
        clues = [value for value in unit if value != "0"]
        if len(clues) != len(set(clues)):
            raise ValueError(f"conflicting clues in {label}")
    return puzzle, phone, metadata_resolution


def read_outline_csv(path: Path, issues: IssueLog) -> dict[str, tuple[tuple[float, float], ...]]:
    if not path.is_file():
        issues.error(f"Missing outline file: {path}")
        return {}
    result: dict[str, tuple[tuple[float, float], ...]] = {}
    required = ["filepath"] + [f"p{i}_{axis}" for i in range(1, 5) for axis in ("x", "y")]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or any(name not in reader.fieldnames for name in required):
            issues.error("outlines_sorted.csv is missing one or more required columns")
            return {}
        for row_number, row in enumerate(reader, 2):
            raw_path = (row.get("filepath") or "").strip().replace("\\", "/")
            while raw_path.startswith("./"):
                raw_path = raw_path[2:]
            posix = PurePosixPath(raw_path)
            if posix.is_absolute() or ".." in posix.parts or len(posix.parts) != 2 or posix.parts[0] != "images":
                issues.warning(f"Ignoring invalid outline path at row {row_number}")
                continue
            filename = posix.name
            if not filename.lower().endswith(".jpg"):
                issues.warning(f"Ignoring non-JPEG outline path at row {row_number}")
                continue
            image_id = filename[:-4]
            if image_id in result:
                issues.error(f"Duplicate outline row for {image_id}")
                continue
            try:
                points = tuple(
                    (float(row[f"p{i}_x"]), float(row[f"p{i}_y"])) for i in range(1, 5)
                )
            except (TypeError, ValueError, KeyError) as exc:
                issues.error(f"Invalid outline coordinates for {image_id}: {exc}")
                continue
            if not all(math.isfinite(v) for point in points for v in point):
                issues.error(f"Non-finite outline coordinate for {image_id}")
                continue
            result[image_id] = points
    return result


def signed_area(points: tuple[tuple[float, float], ...]) -> float:
    return 0.5 * sum(
        points[i][0] * points[(i + 1) % 4][1] - points[(i + 1) % 4][0] * points[i][1]
        for i in range(4)
    )


def cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])


def segments_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    def orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0


def validate_outline(record: ImageRecord, points: tuple[tuple[float, float], ...], issues: IssueLog) -> None:
    record.outline = points
    for point_index, (x, y) in enumerate(points, 1):
        if not (0 <= x < record.oriented_width and 0 <= y < record.oriented_height):
            issues.error(f"Outline p{point_index} out of bounds for {record.image_id}")
            record.flags.add("outline_out_of_bounds")
    if segments_intersect(points[0], points[1], points[2], points[3]) or segments_intersect(points[1], points[2], points[3], points[0]):
        issues.error(f"Self-intersecting outline quadrilateral for {record.image_id}")
        record.flags.add("outline_self_intersection")
        return
    turns = [cross(points[i], points[(i + 1) % 4], points[(i + 2) % 4]) for i in range(4)]
    if any(abs(turn) < 1e-6 for turn in turns) or not (all(turn > 0 for turn in turns) or all(turn < 0 for turn in turns)):
        issues.error(f"Non-convex or degenerate outline quadrilateral for {record.image_id}")
        record.flags.add("outline_nonconvex_or_degenerate")
        return
    area = abs(signed_area(points))
    if area < 0.01 * record.oriented_width * record.oriented_height:
        issues.warning(f"Suspiciously small grid outline area for {record.image_id}")
        record.flags.add("outline_small_area")
    upper_mid = (points[0][1] + points[1][1]) / 2
    lower_mid = (points[2][1] + points[3][1]) / 2
    left_mid = (points[0][0] + points[3][0]) / 2
    right_mid = (points[1][0] + points[2][0]) / 2
    if upper_mid >= lower_mid or left_mid >= right_mid:
        issues.warning(f"Outline point order is not p1 upper-left, p2 upper-right, p3 lower-right, p4 lower-left for {record.image_id}")
        record.flags.add("outline_order_suspicious")


def parse_metadata_resolution(value: str) -> tuple[int, int] | None:
    match = RESOLUTION_PATTERN.match(value)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def validate_archive_members(
    path: Path,
    split: str,
    expected_ids: set[str],
    dataset_root: Path,
    issues: IssueLog,
) -> None:
    expected = {f"v2_{split}/{image_id}.{suffix}" for image_id in expected_ids for suffix in ("jpg", "dat")}
    try:
        with tarfile.open(path, mode="r:bz2") as archive:
            actual: set[str] = set()
            local_files: set[str] = set()
            for member in archive.getmembers():
                name = member.name.replace("\\", "/")
                while name.startswith("./"):
                    name = name[2:]
                posix = PurePosixPath(name)
                has_windows_drive = bool(re.match(r"^[A-Za-z]:", name))
                if posix.is_absolute() or has_windows_drive or ".." in posix.parts:
                    issues.error(f"Unsafe path in {path.name}: {member.name!r}")
                    continue
                if member.isdir():
                    if posix.parts != (f"v2_{split}",):
                        issues.error(f"Unexpected directory in {path.name}: {member.name!r}")
                    continue
                if not member.isfile():
                    issues.error(f"Unsupported archive member type in {path.name}: {member.name!r}")
                    continue
                member_path = posix.as_posix()
                is_image_or_annotation = posix.suffix.lower() in {".jpg", ".dat"}
                if len(posix.parts) != 2 or posix.parts[0] != f"v2_{split}" or not is_image_or_annotation:
                    if is_image_or_annotation:
                        issues.error(f"Unexpected image/annotation member in {path.name}: {member.name!r}")
                    else:
                        issues.warning(f"{path.name} contains unrelated member {member.name!r}")
                    continue
                if member_path in actual:
                    issues.error(f"Duplicate archive member in {path.name}: {member_path}")
                    continue
                actual.add(member_path)
                if member_path not in expected:
                    issues.error(f"Unexpected image/annotation member in {path.name}: {member_path}")
                    continue

                extracted_path = dataset_root.joinpath(*posix.parts)
                try:
                    extracted_resolved = extracted_path.resolve()
                    extracted_resolved.relative_to(dataset_root.resolve())
                except (OSError, ValueError):
                    issues.error(f"Extracted file resolves outside the dataset root: {member_path}")
                    continue
                if extracted_path.is_symlink() or not extracted_path.is_file():
                    issues.error(f"Missing or unsafe extracted file for archive member: {member_path}")
                    continue
                local_files.add(member_path)
                if extracted_path.stat().st_size != member.size:
                    issues.error(f"Extracted size mismatch for {member_path}: archive={member.size}, extracted={extracted_path.stat().st_size}")
                source = archive.extractfile(member)
                if source is None:
                    issues.error(f"Cannot read archive payload for {member_path}")
                    continue
                payload_matches = True
                with source, extracted_path.open("rb") as extracted:
                    while True:
                        archive_block = source.read(1024 * 1024)
                        extracted_block = extracted.read(1024 * 1024)
                        if archive_block != extracted_block:
                            payload_matches = False
                        if not archive_block and not extracted_block:
                            break
                if not payload_matches:
                    issues.error(f"Extracted payload differs from pinned archive member: {member_path}")

            missing = expected - actual
            extra = actual - expected
            if missing:
                issues.error(f"{path.name} is missing {len(missing)} expected {split} image/annotation file(s)")
            if extra:
                issues.error(f"{path.name} contains {len(extra)} image/annotation file(s) outside the official {split} descriptor")

            split_root = dataset_root / f"v2_{split}"
            for local_path in split_root.rglob("*") if split_root.exists() else ():
                if local_path.is_file() and local_path.suffix.lower() in {".jpg", ".dat"}:
                    local_files.add(local_path.relative_to(dataset_root).as_posix())
            extra_extracted = local_files - expected
            if extra_extracted:
                issues.error(f"Extracted {split} directory contains {len(extra_extracted)} unlisted JPG/DAT file(s)")
    except (OSError, tarfile.TarError, KeyError) as exc:
        issues.error(f"Cannot read official archive {path.name}: {exc}")


def make_contact_sheet(records: list[ImageRecord], root: Path, output: Path, banner: str) -> None:
    outlined = [record for record in records if record.outline is not None]
    if not outlined:
        return
    columns = 5
    tile_width, tile_height, label_height = 300, 245, 28
    banner_height = 54
    page_size = 25
    output.parent.mkdir(parents=True, exist_ok=True)
    for page_number, page_start in enumerate(range(0, len(outlined), page_size), 1):
        page_records = outlined[page_start : page_start + page_size]
        rows = math.ceil(len(page_records) / columns)
        sheet = Image.new("RGB", (columns * tile_width, banner_height + rows * (tile_height + label_height)), "white")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()
        draw.rectangle((0, 0, sheet.width, banner_height), fill=(255, 236, 180))
        draw.text((12, 10), f"{banner} — PAGE {page_number}", fill=(90, 25, 10), font=font)
        draw.text((12, 29), "Corner polygon overlay is for annotation alignment QA only; no OCR/model development.", fill=(90, 25, 10), font=font)
        for index, record in enumerate(page_records):
            row, column = divmod(index, columns)
            x0, y0 = column * tile_width, banner_height + row * (tile_height + label_height)
            with Image.open(root / record.relative_image) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((tile_width - 8, tile_height - 8))
            sheet.paste(image, (x0 + (tile_width - image.width) // 2, y0 + 4))
            scale = min((tile_width - 8) / record.oriented_width, (tile_height - 8) / record.oriented_height)
            offset_x = x0 + (tile_width - image.width) / 2
            offset_y = y0 + 4
            if record.outline:
                points = [(offset_x + px * scale, offset_y + py * scale) for px, py in record.outline]
                draw.line(points + [points[0]], fill=(255, 0, 0), width=3)
                radius = 4
                for point_index, (px, py) in enumerate(points, 1):
                    draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=(255, 230, 0), outline=(150, 0, 0))
                    draw.text((px + 4, py + 2), str(point_index), fill=(120, 0, 0), font=font)
            draw.text((x0 + 8, y0 + tile_height), f"{record.image_id} | {record.split}", fill=(0, 0, 0), font=font)
        page_path = output.with_name(f"{output.stem}-page-{page_number:02d}{output.suffix}")
        sheet.save(page_path, format="JPEG", quality=88, optimize=True)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=project_root / "data" / "external" / "icosys-v2")
    parser.add_argument("--manifest", type=Path, default=project_root / "metadata" / "manifests" / "icosys-v2-manifest.csv")
    parser.add_argument("--provenance", type=Path, default=project_root / "metadata" / "manifests" / "icosys-v2-provenance.json")
    parser.add_argument("--qa-dir", type=Path, default=project_root / "data" / "processed" / "icosys-v2" / "qa")
    parser.add_argument("--retrieval-date", default=date.today().isoformat())
    return parser.parse_args()


def build_and_validate(args: argparse.Namespace) -> tuple[list[dict[str, str]], dict[str, Any], IssueLog]:
    root = args.dataset_root.resolve()
    issues = IssueLog()
    datasets_dir = root / "datasets"
    train_entries = parse_descriptor(datasets_dir / "v2_train.desc", "train", root, issues)
    test_entries = parse_descriptor(datasets_dir / "v2_test.desc", "test", root, issues)
    if len(train_entries) != EXPECTED_COUNTS["train"]:
        issues.error(f"Expected 160 train descriptor entries, found {len(train_entries)}")
    if len(test_entries) != EXPECTED_COUNTS["test"]:
        issues.error(f"Expected 40 test descriptor entries, found {len(test_entries)}")
    train_ids = {image_id for image_id, _ in train_entries}
    test_ids = {image_id for image_id, _ in test_entries}
    if train_ids & test_ids:
        issues.error("Train and test descriptors are not disjoint")
    all_entries = [("train", image_id, path) for image_id, path in train_entries] + [("test", image_id, path) for image_id, path in test_entries]
    records: list[ImageRecord] = []
    file_hashes: dict[str, list[str]] = defaultdict(list)
    phone_counts: Counter[str] = Counter()
    metadata_formats: Counter[str] = Counter()
    image_sizes: list[int] = []
    for split, image_id, image_path in all_entries:
        annotation_path = image_path.with_suffix(".dat")
        if not image_path.is_file():
            issues.error(f"Missing official image: {image_path.relative_to(root).as_posix()}")
            continue
        if not annotation_path.is_file():
            issues.error(f"Missing annotation: {annotation_path.relative_to(root).as_posix()}")
            continue
        try:
            puzzle, phone, metadata_resolution = parse_annotation(annotation_path, image_id)
        except (OSError, UnicodeError, ValueError) as exc:
            issues.error(f"Invalid annotation for {image_id}: {exc}")
            continue
        try:
            with Image.open(image_path) as image:
                if image.format != "JPEG":
                    raise ValueError(f"expected JPEG, found {image.format}")
                image.load()
                width, height = image.size
                oriented_width, oriented_height = ImageOps.exif_transpose(image).size
                if width <= 0 or height <= 0:
                    raise ValueError("invalid image dimensions")
        except Exception as exc:  # Pillow raises several decoder-specific errors.
            issues.error(f"Unreadable or malformed JPEG for {image_id}: {exc}")
            continue
        image_hash = sha256_file(image_path)
        annotation_hash = sha256_file(annotation_path)
        file_hashes[image_hash].append(image_id)
        image_size = image_path.stat().st_size
        image_sizes.append(image_size)
        phone_counts[phone] += 1
        metadata_formats[metadata_resolution] += 1
        record = ImageRecord(
            image_id=image_id,
            relative_image=image_path.relative_to(root).as_posix(),
            relative_annotation=annotation_path.relative_to(root).as_posix(),
            split=split,
            puzzle=puzzle,
            phone=phone,
            metadata_resolution=metadata_resolution,
            width=width,
            height=height,
            oriented_width=oriented_width,
            oriented_height=oriented_height,
            image_bytes=image_size,
            image_sha256=image_hash,
            annotation_sha256=annotation_hash,
        )
        meta_dims = parse_metadata_resolution(metadata_resolution)
        if meta_dims is None:
            issues.warning(f"Unparseable metadata resolution for {image_id}")
            record.flags.add("metadata_resolution_unparseable")
        elif meta_dims != (width, height):
            issues.warning(f"Metadata/JPEG dimension mismatch for {image_id}: {meta_dims[0]}x{meta_dims[1]} vs {width}x{height}")
            record.flags.add("metadata_resolution_mismatch")
        records.append(record)

    listed_ids = {image_id for _, image_id, _ in all_entries}
    discovered_ids = {
        path.stem
        for split in ("train", "test")
        for path in (root / f"v2_{split}").glob("image*.jpg")
        if path.is_file()
    }
    unlisted_ids = discovered_ids - listed_ids
    if unlisted_ids:
        issues.warning(f"Ignoring {len(unlisted_ids)} image(s) not listed in official V2 descriptors")
    unlisted_annotations = {
        path.stem
        for split in ("train", "test")
        for path in (root / f"v2_{split}").glob("image*.dat")
        if path.is_file()
    } - listed_ids
    if unlisted_annotations:
        issues.warning(f"Ignoring {len(unlisted_annotations)} annotation file(s) not listed in official V2 descriptors")

    outlines = read_outline_csv(root / "outlines_sorted.csv", issues)
    record_by_id = {record.image_id: record for record in records}
    v2_ids = set(record_by_id)
    extra_outline_ids = set(outlines) - v2_ids
    if extra_outline_ids:
        issues.warning(f"Outline CSV contains {len(extra_outline_ids)} rows outside official V2 splits")
    for image_id, record in record_by_id.items():
        points = outlines.get(image_id)
        if points is not None:
            validate_outline(record, points, issues)
        else:
            record.flags.add("missing_outline")
            if image_id == EXPECTED_MISSING_OUTLINE:
                issues.warning("Expected outline is absent for image103")
                record.notes.add("expected_missing_outline")
            else:
                issues.error(f"Unexpected missing outline for {image_id}")
    if EXPECTED_MISSING_OUTLINE not in record_by_id:
        issues.error("Expected missing-outline image image103 is absent from V2 records")
    if sum(record.outline is not None for record in records) != 199:
        issues.error("Expected 199 outline annotations among the 200 official V2 images")

    for digest, image_ids in file_hashes.items():
        if len(image_ids) > 1:
            issues.warning(f"Exact duplicate image bytes for IDs: {','.join(sorted(image_ids, key=natural_image_key))}")

    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[record.puzzle].append(record)
    distinct_puzzles = len(groups)
    cross_groups = {puzzle for puzzle, group in groups.items() if {r.split for r in group} == {"train", "test"}}
    overlap_train = [r for group in groups.values() for r in group if r.split == "train" and any(g.split == "test" for g in group)]
    dev_only_train = [r for group in groups.values() for r in group if r.split == "train" and all(g.split == "train" for g in group)]
    test_rows = [r for r in records if r.split == "test"]
    test_puzzles = {r.puzzle for r in test_rows}
    if distinct_puzzles != 76:
        issues.error(f"Expected 76 distinct exact puzzle boards, found {distinct_puzzles}")
    if len(cross_groups) != EXPECTED_CROSS_SPLIT_GROUPS:
        issues.error(f"Expected 15 cross-split puzzle groups, found {len(cross_groups)}")
    if len(overlap_train) != EXPECTED_OVERLAP_TRAIN:
        issues.error(f"Expected 94 overlap-embargo train images, found {len(overlap_train)}")
    if len(dev_only_train) != EXPECTED_DEV_ONLY_TRAIN:
        issues.error(f"Expected 66 train_dev_only_no_fit images, found {len(dev_only_train)}")

    manifest_rows: list[dict[str, str]] = []
    for record in sorted(records, key=lambda item: natural_image_key(item.image_id)):
        puzzle_id = hashlib.sha256(record.puzzle.encode("ascii")).hexdigest()
        group = groups[record.puzzle]
        in_test = record.puzzle in test_puzzles
        crosses = {item.split for item in group} == {"train", "test"}
        if record.split == "test":
            policy = "official_test_reserved"
        elif in_test:
            policy = "train_overlap_embargo"
        else:
            policy = "train_dev_only_no_fit"
        if crosses:
            issues.policy(f"{record.image_id}: train/test shared puzzle group; policy={policy}")
        for flag in record.flags:
            if flag == "missing_outline" and record.image_id == EXPECTED_MISSING_OUTLINE:
                continue
        point_fields: dict[str, str] = {}
        for index in range(1, 5):
            point = record.outline[index - 1] if record.outline else (None, None)
            point_fields[f"p{index}_x"] = "" if point[0] is None else format(point[0], ".6f").rstrip("0").rstrip(".")
            point_fields[f"p{index}_y"] = "" if point[1] is None else format(point[1], ".6f").rstrip("0").rstrip(".")
        meta_dims = parse_metadata_resolution(record.metadata_resolution)
        if meta_dims is None:
            resolution_status = "unparseable"
        else:
            resolution_status = "match" if meta_dims == (record.width, record.height) else "mismatch"
        flags = sorted(record.flags)
        severity = "warning" if flags else "pass"
        manifest_rows.append({
            "image_id": record.image_id,
            "image_path": record.relative_image,
            "annotation_path": record.relative_annotation,
            "official_split": record.split,
            "puzzle_id": puzzle_id,
            "puzzle_group_size": str(len(group)),
            "puzzle_in_official_test": str(in_test).lower(),
            "crosses_official_split": str(crosses).lower(),
            "policy_bucket": policy,
            "has_outline": str(record.outline is not None).lower(),
            **point_fields,
            "actual_image_width": str(record.width),
            "actual_image_height": str(record.height),
            "metadata_resolution_raw": record.metadata_resolution,
            "resolution_status": resolution_status,
            "image_sha256": record.image_sha256,
            "annotation_sha256": record.annotation_sha256,
            "validation_status": severity,
            "validation_flags": ";".join(flags),
            "notes": ";".join(sorted(record.notes)),
        })

    source_files: dict[str, dict[str, Any]] = {}
    for filename in ["v2_train.tar.bz2", "v2_test.tar.bz2"]:
        archive = datasets_dir / filename
        if archive.is_file():
            blob_sha = git_blob_sha1(archive)
            if blob_sha != EXPECTED_GIT_BLOBS[filename]:
                issues.error(f"Git blob checksum mismatch for {filename}")
            source_files[filename] = {
                "bytes": archive.stat().st_size,
                "sha256": sha256_file(archive),
                "git_blob_sha1": blob_sha,
                "expected_git_blob_sha1": EXPECTED_GIT_BLOBS[filename],
            }
            split = "train" if filename == "v2_train.tar.bz2" else "test"
            expected_ids = train_ids if split == "train" else test_ids
            validate_archive_members(archive, split, expected_ids, root, issues)
        else:
            issues.error(f"Missing official source archive {archive}; provide it before validation")
    for relative in ["datasets/v2_train.desc", "datasets/v2_test.desc", "outlines_sorted.csv"]:
        path = root / relative
        if path.is_file():
            blob_sha = git_blob_sha1(path)
            if blob_sha != EXPECTED_TEXT_GIT_BLOBS[relative]:
                issues.error(f"Pinned Git blob checksum mismatch for {relative}")
            source_files[relative] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "git_blob_sha1": blob_sha,
                "expected_git_blob_sha1": EXPECTED_TEXT_GIT_BLOBS[relative],
            }

    summary = {
        "schema_version": 1,
        "source_repository": SOURCE_REPOSITORY,
        "source_commit": SOURCE_COMMIT,
        "source_tree": SOURCE_TREE,
        "retrieval_date": args.retrieval_date,
        "license": "CC BY 4.0 (dataset and images); MIT (repository code)",
        "official_split_counts": dict(Counter(record.split for record in records)),
        "official_v2_records": len(records),
        "distinct_exact_puzzle_boards": distinct_puzzles,
        "cross_split_puzzle_groups": len(cross_groups),
        "train_overlap_embargo_records": len(overlap_train),
        "train_dev_only_no_fit_records": len(dev_only_train),
        "official_test_reserved_records": len(test_rows),
        "outline_coverage": sum(record.outline is not None for record in records),
        "image_sha256_duplicates": [ids for ids in file_hashes.values() if len(ids) > 1],
        "phone_model_counts": dict(sorted(phone_counts.items())),
        "metadata_resolution_counts": dict(sorted(metadata_formats.items())),
        "image_size_bytes": {
            "minimum": min(image_sizes) if image_sizes else None,
            "median": median(image_sizes) if image_sizes else None,
            "maximum": max(image_sizes) if image_sizes else None,
        },
        "source_files": source_files,
        "validation": {
            "error_count": len(issues.errors),
            "warning_count": len(issues.warnings),
            "policy_finding_count": len(issues.policies),
            "errors": issues.errors,
            "warnings": issues.warnings,
            "policy_findings": issues.policies,
        },
        "privacy_note": "Puzzle strings and raw annotations are intentionally omitted. puzzle_id is a fingerprint, not anonymization.",
    }
    return manifest_rows, summary, issues


def atomic_write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def write_qa_sheets(root: Path, qa_dir: Path, rows: list[dict[str, str]]) -> None:
    records_by_split: dict[str, list[ImageRecord]] = defaultdict(list)
    for row in rows:
        image_path = root / row["image_path"]
        points = None
        if row["has_outline"] == "true":
            points = tuple((float(row[f"p{i}_x"]), float(row[f"p{i}_y"])) for i in range(1, 5))
        with Image.open(image_path) as source:
            oriented_width, oriented_height = ImageOps.exif_transpose(source).size
        records_by_split[row["official_split"]].append(ImageRecord(
            image_id=row["image_id"],
            relative_image=row["image_path"],
            relative_annotation=row["annotation_path"],
            split=row["official_split"],
            puzzle="",
            phone="",
            metadata_resolution=row["metadata_resolution_raw"],
            width=int(row["actual_image_width"]),
            height=int(row["actual_image_height"]),
            oriented_width=oriented_width,
            oriented_height=oriented_height,
            image_bytes=image_path.stat().st_size,
            image_sha256=row["image_sha256"],
            annotation_sha256=row["annotation_sha256"],
            outline=points,
        ))
    for split, records in records_by_split.items():
        if split == "train":
            output = qa_dir / "train-grid-corner-qa.jpg"
            title = "TRAIN GRID-CORNER ANNOTATION QA — NO MODEL FITTING OR TUNING"
        else:
            output = qa_dir / "test-grid-corner-annotation-only.jpg"
            title = "OFFICIAL TEST — ANNOTATION ALIGNMENT QA ONLY — NOT MODEL DEVELOPMENT"
        make_contact_sheet(records, root, output, title)
    if records_by_split:
        print(f"Wrote annotation-only corner QA material under {qa_dir}")


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    try:
        manifest_relative_path = args.manifest.resolve().relative_to(project_root).as_posix()
    except ValueError:
        print("ERROR: manifest output path must be inside the project root to keep provenance portable.", file=sys.stderr)
        return 2
    rows, summary, issues = build_and_validate(args)
    write_qa_sheets(args.dataset_root.resolve(), args.qa_dir, rows)
    if issues.errors:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"ERROR: validation found {len(issues.errors)} error(s); no manifest or provenance file written.", file=sys.stderr)
        return 2
    atomic_write_csv(args.manifest, rows)
    summary["manifest_sha256"] = sha256_file(args.manifest)
    summary["manifest_path"] = manifest_relative_path
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    args.provenance.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Generated manifest, provenance, and local annotation-only corner QA sheets.")
    print("Human visual confirmation is still required; automated geometry checks are not visual QA.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
