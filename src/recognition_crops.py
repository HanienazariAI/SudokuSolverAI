"""Deterministic Stage 5B Train/Validation subset and oracle crop cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.geometry import edge_to_opencv_homography

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/synthetic/full-dataset-v1"
OUTPUT = ROOT / "artifacts/stage5b"
SEED = 20261124
SOURCE_HASH = "60eaf2fcda40fe123f425288bd26fca841f5023136178dda340f00c4a2e19056"
FONT_MANIFEST_HASH = "00fdf3df3449c85c116919032b927e6082d9af1418aa9b999b7903a9186048f3"
DATASET_HASH = "2d5b451d9244af490122cba199c6bc4c553b865c4fb3b3b940c1b96bfcaded38"
FONTS = ("roboto", "liberation_serif", "dejavu_sans_mono")
VARIANTS = ("v00_clean", "v01_rotation", "v02_perspective",
            "v03_illumination", "v04_quality", "v05_composite")
VERSION = "oracle-gray42-v1"
SUBSET_PATH = ROOT / "metadata/manifests/stage5b-benchmark-puzzles.csv"


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def rank(row: dict) -> str:
    record = {"namespace": "stage5b-subset-v1", "schema_version": 1,
              "seed": SEED, "split": row["split"], "puzzle_id": row["puzzle_id"]}
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def quotas(counts: Counter, total: int) -> dict:
    """Largest remainder with exact integer remainders and numeric clue tie-break."""
    population = sum(counts.values())
    result = {key: total * count // population for key, count in counts.items()}
    order = sorted(counts, key=lambda key: (-(total * counts[key] % population), int(key)))
    for key in order[:total - sum(result.values())]:
        result[key] += 1
    return result


def select_subset(source: list[dict], fonts: dict[str, str], targets_by_split=None) -> list[dict]:
    selected = []
    targets_by_split = targets_by_split or (("train", (22, 21, 21)), ("validation", (11, 11, 10)))
    for split, targets in targets_by_split:
        for font, target in zip(FONTS, targets):
            pool = [r for r in source if r["split"] == split and fonts[r["puzzle_id"]] == font]
            allocation = quotas(Counter(r["clue_count"] for r in pool), target)
            for clues, count in sorted(allocation.items(), key=lambda item: int(item[0])):
                group = sorted((r for r in pool if r["clue_count"] == clues),
                               key=lambda row: (rank(row), row["puzzle_id"]))
                for row in group[:count]:
                    selected.append({"puzzle_id": row["puzzle_id"], "split": split,
                                     "font_id": font, "clue_count": clues, "seed": SEED,
                                     "selection_sha256": rank(row)})
        # Rare clue counts can round to zero. A deterministic same-font replacement
        # reserves one puzzle for each clue count actually present in this split.
        split_pool = [r for r in source if r["split"] == split]
        for clues in sorted({r["clue_count"] for r in split_pool}, key=int):
            current = [r for r in selected if r["split"] == split]
            counts = Counter(r["clue_count"] for r in current)
            if counts[clues]:
                continue
            candidates = sorted((r for r in split_pool if r["clue_count"] == clues),
                                key=lambda r: (rank(r), r["puzzle_id"]))
            for candidate in candidates:
                font = fonts[candidate["puzzle_id"]]
                donors = [r for r in current if r["font_id"] == font and counts[r["clue_count"]] > 1]
                if not donors:
                    continue
                donor = max(donors, key=lambda r: (counts[r["clue_count"]], r["selection_sha256"], r["puzzle_id"]))
                selected.remove(donor)
                selected.append({"puzzle_id": candidate["puzzle_id"], "split": split, "font_id": font,
                                 "clue_count": clues, "seed": SEED, "selection_sha256": rank(candidate)})
                break
            else:
                raise ValueError("font quotas cannot accommodate observed clue coverage")
    return sorted(selected, key=lambda row: (row["split"], row["font_id"], row["selection_sha256"]))


def rectification_matrix(quad: np.ndarray) -> np.ndarray:
    """Map source edge quad to [0,42]², then convert both frames to pixel centers."""
    q = np.asarray(quad, dtype=np.float64)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError("crop quad must be finite 4x2")
    edges = np.roll(q, -1, axis=0) - q
    nxt = np.roll(edges, -1, axis=0)
    if np.any(edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0] <= 1e-8):
        raise ValueError("crop quad must have TL/TR/BR/BL convex winding")
    dst = np.array([[0, 0], [42, 0], [42, 42], [0, 42]], dtype=np.float32)
    return edge_to_opencv_homography(cv2.getPerspectiveTransform(q.astype(np.float32), dst))


def rectify_gray42(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Inference-compatible pixel-only function. One INTER_LINEAR warp, no glyph metadata."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("expected grayscale uint8 image")
    q = np.asarray(quad)
    if np.any(q < 0) or np.any(q[:, 0] > gray.shape[1]) or np.any(q[:, 1] > gray.shape[0]):
        raise ValueError("crop quad outside image")
    return cv2.warpPerspective(gray, rectification_matrix(q), (42, 42),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def annotation_crops(gray: np.ndarray, annotation: dict) -> tuple[np.ndarray, np.ndarray]:
    if annotation["split"] not in ("train", "validation"):
        raise ValueError("Stage 5B excludes Test")
    policy = annotation["renderer"]["crop_policy"]
    if policy["version"] != "inner-cell-crop-v2" or policy["inset_px"] != 4:
        raise ValueError("expected approved 4 px policy")
    cells = annotation["geometry"]["cells"]
    if len(cells) != 81 or len(annotation["puzzle"]) != 81:
        raise ValueError("expected 81 cells and labels")
    labels = []
    crops = []
    for i, cell in enumerate(cells):
        row, column = divmod(i, 9)
        label = int(annotation["puzzle"][i])
        if (cell["row"], cell["column"]) != (row + 1, column + 1):
            raise ValueError("cells must be row-major")
        if cell["label"] != label or cell["is_blank"] != (label == 0):
            raise ValueError("annotation label mismatch")
        crops.append(rectify_gray42(gray, cell["inner_crop_quad_final_px"]))
        labels.append(label)
    return np.stack(crops), np.asarray(labels, dtype=np.uint8)


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def prepare() -> dict:
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_path = ROOT / "metadata/manifests/sudoku-2000-selection.csv"
    if file_hash(source_path) != SOURCE_HASH or file_hash(DATASET / "dataset-manifest.jsonl") != DATASET_HASH:
        raise ValueError("frozen source manifest hash mismatch")
    source = read_csv(source_path)
    font_manifest = ROOT / "metadata/manifests/sudoku-2000-font-assignments.csv"
    if file_hash(font_manifest) != FONT_MANIFEST_HASH:
        raise ValueError("font assignment manifest hash mismatch")
    fonts = {r["puzzle_id"]: r["font_id"] for r in read_csv(font_manifest)}
    chosen = select_subset(source, fonts)
    if len(chosen) != 96 or len({r["puzzle_id"] for r in chosen}) != 96:
        raise ValueError("expected 96 distinct puzzles")
    from io import StringIO
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(chosen[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(chosen)
    payload = buffer.getvalue().encode()
    if SUBSET_PATH.exists() and SUBSET_PATH.read_bytes() != payload:
        raise ValueError("existing subset manifest differs")
    SUBSET_PATH.write_bytes(payload)
    subset_hashes = {}
    for split in ("train", "validation"):
        split_path = SUBSET_PATH.with_name(f"stage5b-benchmark-{split}.csv")
        split_buffer = StringIO(newline="")
        split_writer = csv.DictWriter(split_buffer, fieldnames=list(chosen[0]), lineterminator="\n")
        split_writer.writeheader()
        split_writer.writerows(row for row in chosen if row["split"] == split)
        split_payload = split_buffer.getvalue().encode()
        if split_path.exists() and split_path.read_bytes() != split_payload:
            raise ValueError("existing split manifest differs")
        split_path.write_bytes(split_payload)
        subset_hashes[split] = file_hash(split_path)
    ids = {r["puzzle_id"] for r in chosen}
    # Only aggregate metadata is read here. Test image/annotation paths are never opened.
    with (DATASET / "dataset-manifest.jsonl").open(encoding="utf-8") as stream:
        records = [r for r in map(json.loads, stream) if r["puzzle_id"] in ids]
    records.sort(key=lambda r: (r["split"], r["puzzle_id"], VARIANTS.index(r["variant_id"])))
    config = {"version": VERSION, "dataset_manifest_sha256": DATASET_HASH,
              "subset_manifest_sha256": file_hash(SUBSET_PATH), "interpolation": "cv2.INTER_LINEAR",
              "grayscale": "Pillow.convert(L)", "size": [42, 42], "seed": SEED}
    existing = OUTPUT / "cache-complete.json"
    if existing.exists():
        report = json.loads(existing.read_text())
        if report["config"] != config or any(file_hash(OUTPUT / name) != digest for name, digest in report["files"].items()):
            raise ValueError("cache integrity/configuration mismatch")
        report["subset_manifest_sha256_by_split"] = subset_hashes
        atomic_json(existing, report)
        return report
    timings = {}
    summary = {}
    for split in ("train", "validation"):
        split_records = [r for r in records if r["split"] == split]
        expected = 64 if split == "train" else 32
        if len(split_records) != expected * 6:
            raise ValueError("incomplete variant group")
        for pid in {r["puzzle_id"] for r in split_records}:
            if [r["variant_id"] for r in split_records if r["puzzle_id"] == pid] != list(VARIANTS):
                raise ValueError("missing/duplicate variant")
        n = len(split_records)
        x = np.lib.format.open_memmap(OUTPUT / f"{split}-x.npy", mode="w+", dtype=np.uint8, shape=(n, 81, 42, 42))
        y = np.lib.format.open_memmap(OUTPUT / f"{split}-y.npy", mode="w+", dtype=np.uint8, shape=(n, 81))
        started = time.perf_counter()
        first_elapsed = None
        for i, record in enumerate(split_records):
            image_path, ann_path = DATASET / record["image_path"], DATASET / record["annotation_path"]
            if file_hash(image_path) != record["image_sha256"] or file_hash(ann_path) != record["annotation_sha256"]:
                raise ValueError("selected source pair hash mismatch")
            ann = json.loads(ann_path.read_text(encoding="utf-8"))
            if (ann["puzzle_id"], ann["split"], ann["variant_id"]) != (record["puzzle_id"], split, record["variant_id"]):
                raise ValueError("pair identity mismatch")
            if ann["renderer"]["font"]["font_id"] != fonts[ann["puzzle_id"]]:
                raise ValueError("font mismatch")
            with Image.open(image_path) as im:
                gray = np.asarray(im.convert("L"))
            x[i], y[i] = annotation_crops(gray, ann)
            if i == 5:
                first_elapsed = time.perf_counter() - started
        x.flush()
        y.flush()
        timings[split] = {"seconds": time.perf_counter() - started, "first_6_boards_seconds": first_elapsed}
        start = time.perf_counter()
        loaded = np.load(OUTPUT / f"{split}-x.npy", mmap_mode="r")
        checksum = int(loaded.sum(dtype=np.uint64))
        timings[split]["cache_scan_seconds"] = time.perf_counter() - start
        summary[split] = {"puzzles": expected, "images": n, "crops": n * 81,
                          "pixel_sum": checksum, "classes": {str(k): int((y == k).sum()) for k in range(10)}}
        (OUTPUT / f"{split}-boards.json").write_text(json.dumps(split_records, indent=2), encoding="utf-8")
        del x, y, loaded
    source_map = {r["puzzle_id"]: r for r in source}
    selection_summary = {}
    for split in ("train", "validation"):
        rows = [r for r in chosen if r["split"] == split]
        selection_summary[split] = {
            "fonts": dict(Counter(r["font_id"] for r in rows)),
            "clues": dict(sorted(Counter(r["clue_count"] for r in rows).items())),
            "unrepresented_pool_clues": sorted({r["clue_count"] for r in source if r["split"] == split} - {r["clue_count"] for r in rows}),
            "puzzle_digit_counts": dict(sorted(Counter("".join(source_map[r["puzzle_id"]]["puzzle"] for r in rows)).items())),
            "id_list_sha256": hashlib.sha256(("\n".join(sorted(r["puzzle_id"] for r in rows)) + "\n").encode()).hexdigest(),
        }
    make_contacts()
    make_contacts("validation")
    names = [f"{s}-{kind}" for s in ("train", "validation") for kind in ("x.npy", "y.npy", "boards.json")]
    report = {"config": config, "selection": selection_summary, "cache": summary, "timings": timings,
              "subset_manifest_sha256_by_split": subset_hashes,
              "files": {name: file_hash(OUTPUT / name) for name in names},
              "cache_bytes": sum((OUTPUT / name).stat().st_size for name in names)}
    atomic_json(existing, report)
    return report


def make_contacts(split: str = "train") -> None:
    if split not in ("train", "validation"):
        raise ValueError("contact sheet supports Train and Validation only")
    x, y = np.load(OUTPUT / f"{split}-x.npy", mmap_mode="r"), np.load(OUTPUT / f"{split}-y.npy", mmap_mode="r")
    boards = json.loads((OUTPUT / f"{split}-boards.json").read_text())
    sheet = Image.new("RGB", (980, 18 * 96), "white")
    draw = ImageDraw.Draw(sheet)
    for f, font in enumerate(FONTS):
        for v, variant in enumerate(VARIANTS):
            row = f * 6 + v
            draw.text((4, row * 96 + 4), f"{font} / {variant}", fill="black")
            for digit in range(10):
                candidates = [(i, j) for i, r in enumerate(boards) if r["font_id"] == font and r["variant_id"] == variant
                              for j in range(81) if int(y[i, j]) == digit]
                i, j = candidates[0]
                tile = Image.fromarray(x[i, j]).resize((64, 64), Image.Resampling.NEAREST).convert("RGB")
                sheet.paste(tile, (260 + digit * 70, row * 96 + 24))
                draw.text((260 + digit * 70, row * 96 + 10), str(digit), fill="black")
    filename = "crop-contact-sheet.png" if split == "train" else "validation-crop-contact-sheet.png"
    sheet.save(OUTPUT / filename)
    for i, font in enumerate(FONTS):
        sheet.crop((0, i * 576, sheet.width, (i + 1) * 576)).save(
            OUTPUT / f"{split}-{font}-crops.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(prepare(), indent=2))


if __name__ == "__main__":
    main()
