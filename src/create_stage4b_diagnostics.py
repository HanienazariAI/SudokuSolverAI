"""Create six ignored Train-only Stage 4B visual diagnostics and a contact sheet."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from src.font_assignment import assign_fonts, load_selection_manifest
from src.render_augmentations import VARIANTS, render_variant
from src.render_clean import FONT_SPECS, MANIFEST_SHA256, save_render


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = PROJECT_ROOT / "metadata" / "manifests" / "sudoku-2000-selection.csv"
ASSIGNMENT_MANIFEST = PROJECT_ROOT / "metadata" / "manifests" / "sudoku-2000-font-assignments.csv"
OUTPUT = PROJECT_ROOT / "artifacts" / "stage-4b-diagnostics"


def choose_diagnostic_row(rows: list[dict[str, str]]) -> dict[str, str]:
    for row in rows:
        if row["split"] == "train" and set(row["puzzle"]) >= set("123456789"):
            return row
    raise RuntimeError("No Train puzzle containing all nine clue digits was found")


def main() -> None:
    rows = load_selection_manifest(SOURCE_MANIFEST)
    puzzle_row = choose_diagnostic_row(rows)
    assigned = assign_fonts(rows)
    assignment = next(item for item in assigned if item.puzzle_id == puzzle_row["puzzle_id"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    images: list[tuple[str, Image.Image, dict[str, object]]] = []
    for variant in VARIANTS:
        image, annotation = render_variant(
            puzzle_id=puzzle_row["puzzle_id"], puzzle=puzzle_row["puzzle"],
            split=puzzle_row["split"], font_id=assignment.font_id, variant_id=variant,
            image_relpath=f"artifacts/stage-4b-diagnostics/{puzzle_row['puzzle_id']}__{variant}__{assignment.font_id}.png",
        )
        name = f"{puzzle_row['puzzle_id']}__{variant}__{assignment.font_id}"
        save_render(image, annotation, OUTPUT / f"{name}.png", OUTPUT / f"{name}.json")
        images.append((variant, image.copy(), annotation))

    tile_w, tile_h, header_h = 512, 540, 28
    sheet = Image.new("RGB", (tile_w * 3, tile_h * 2), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    for index, (variant, image, _) in enumerate(images):
        x, y = (index % 3) * tile_w, (index // 3) * tile_h
        draw.text((x + 8, y + 6), f"{variant} | {assignment.font_id}", fill=(0, 0, 0))
        sheet.paste(image, (x, y + header_h))
    contact_path = OUTPUT / f"{puzzle_row['puzzle_id']}__all-six-contact-sheet.png"
    sheet.save(contact_path, format="PNG", optimize=False, compress_level=9)

    report = {
        "source_selection_manifest_sha256": hashlib.sha256(SOURCE_MANIFEST.read_bytes()).hexdigest(),
        "expected_source_manifest_sha256": MANIFEST_SHA256,
        "puzzle_id": puzzle_row["puzzle_id"],
        "split": puzzle_row["split"],
        "font_id": assignment.font_id,
        "variant_ids": list(VARIANTS),
        "rendered_variant_images": len(images),
        "contact_sheet": contact_path.name,
        "image_sha256": {variant: annotation["image"]["sha256"] for variant, _, annotation in images},
        "assignment_manifest": str(ASSIGNMENT_MANIFEST.relative_to(PROJECT_ROOT)),
        "assignment_manifest_sha256": hashlib.sha256(ASSIGNMENT_MANIFEST.read_bytes()).hexdigest(),
        "font_binary_sha256": FONT_SPECS[assignment.font_id].sha256,
        "warning": "Visual diagnostics only; not Pilot or model-evaluation data.",
    }
    (OUTPUT / "diagnostic-run.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Train puzzle: {puzzle_row['puzzle_id']} ({puzzle_row['split']})")
    print(f"Assigned font: {assignment.font_id}")
    print(f"Rendered images: {len(images)} variants; contact sheet: {contact_path}")
    print(f"Outputs: {OUTPUT}")


if __name__ == "__main__":
    main()
