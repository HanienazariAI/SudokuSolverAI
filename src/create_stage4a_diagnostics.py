"""Create a tiny, Git-ignored font-comparison set for Stage 4A review."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from src.render_clean import FONT_SPECS, MANIFEST_SHA256, render_clean, save_render


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT_ROOT / "metadata" / "manifests" / "sudoku-2000-selection.csv"
OUTPUT = PROJECT_ROOT / "artifacts" / "stage-4a-diagnostics"


def choose_diagnostic_puzzle() -> tuple[str, str, str]:
    """Pick the first Train puzzle showing every clue class 1–9."""
    actual_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if actual_hash != MANIFEST_SHA256:
        raise ValueError(f"Selection-manifest SHA-256 mismatch: {actual_hash}")
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"puzzle_id", "puzzle", "split"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"Selection manifest lacks columns: {sorted(required)}")
        for row in reader:
            puzzle = row["puzzle"]
            if row["split"] == "train" and set(puzzle) >= set("123456789"):
                return row["puzzle_id"], puzzle, row["split"]
    raise RuntimeError("No Train puzzle containing all nine clue digits was found")


def main() -> None:
    puzzle_id, puzzle, split = choose_diagnostic_puzzle()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for font_id in FONT_SPECS:
        image, annotation = render_clean(
            puzzle_id=puzzle_id,
            puzzle=puzzle,
            split=split,
            font_id=font_id,
            image_relpath=f"artifacts/stage-4a-diagnostics/{puzzle_id}__v00_clean__{font_id}.png",
        )
        name = f"{puzzle_id}__v00_clean__{font_id}"
        save_render(image, annotation, OUTPUT / f"{name}.png", OUTPUT / f"{name}.json")
    print(f"Diagnostic puzzle: {puzzle_id} ({split}; all clue digits 1-9 are present)")
    print(f"Rendered {len(FONT_SPECS)} clean font comparisons to {OUTPUT}")


if __name__ == "__main__":
    main()
