# SudokuVision v1.1 release engineering

## Geometry

The release first calls the existing v2 detector with its original configuration. A successful standard detection passes through the original 512×512 frame (450×450 board, 50×50 cells, four-pixel inset). A standard status of ambiguous, uncertain or invalid ends geometry selection.

Adaptive Grid Recovery is independently implemented for `not_found` only. It tests at most 16 enclosed convex contour proposals on a working image bounded to a 1,536-pixel long edge. Each proposal is mapped into a 471×471 working mask with nominal outer lines at 10 and 460. Long directional openings remove most printed digits. A line band needs at least 62% interior occupancy and must be at most 14 pixels wide. All ten lines on each axis are required with pitch between 34 and 66 normalized pixels. The two outer bands on each axis must land within eight pixels of their expected position and have at least 80% support. At least 90 of 100 crossing windows must show ink in both directions. Each line needs eight crossings and all four corner crossings must be observed. Multiple supported enclosures are rejected.

The fitted intersections are mapped back to source pixel-edge coordinates. The grid must be finite, ordered, interior to the image and consistently convex across all 81 cells. The global fit uses all 100 intersections. With RMS up to two pixels in the 512×512 canonical frame, the standard extraction function can use corners derived from that fit. Above two pixels, `observed_local_grid` gives each cell its own source quad. Its 4-pixel inset is computed in the 50×50 cell frame and mapped back to the original display-oriented pixels. Each crop is sampled once into the existing 42×42 input. The preview independently maps the same source cell quads to 50×50 display tiles. A local preview has no global transform field. Geometry uses the visible grid only and receives no OCR logits or Sudoku answers.

This recovery covers specific cases of uneven spacing. It expects near-axis straight lines after outer rectification. Missing borders, severe curvature, clutter and incomplete crossings can still make a usable photograph fail. The acceptance run below measures a controlled deformation of a known board.

## Orientation and evidence

The preview endpoint validates the input, applies EXIF once and then rotates by 0, 90, 180 or 270 degrees clockwise via a Pillow transpose. Its PNG thumbnail uses the same canonical orientation as the full-resolution recognition input. Recognition resubmits the original file and selected angle, strips inherited metadata before encoding the canonical PNG, and records the original and canonical SHA-256 values, dimension changes and the combined raw-to-canonical edge transform. The upload file remains intact. Only the server-generated canonical preview allows orientation confirmation in Smart AI. The required review of all 81 cells remains a separate step. Cancellation and selection guards prevent late responses from reattaching stale evidence.

Snapshots use the existing sealed JSON writer. Each snapshot records the detector outcome, recovery evidence, source quads, crop asset hashes and the final machine transcript. No cache substitutes for recognition in the smoke procedure. The [release manifest](../metadata/manifests/recognition-group-ink-ocr-gridfix-v2.1.json) links to the parent recognition record and verifies the main runtime source and dependency files. Historical model and evidence hashes remain unchanged.

## Reproduce the release check

With the production backend and frontend listening on 8765 and 3000, run:

```sh
.venv/stage5/bin/python -B -m tests.smoke_product_release \
  --backend-pid "$(lsof -t -iTCP:8765 -sTCP:LISTEN)" \
  --frontend-pid "$(lsof -t -iTCP:3000 -sTCP:LISTEN)"
```

The check generates controlled tilted, rotated and rejection cases from the bundled synthetic Train sample, declares the original annotation as ground truth, runs live SVM and EasyOCR, verifies both preview and snapshot integrity and independently validates the solved grid. Passing this check establishes runtime behavior for the supplied fixtures. Independent photographic accuracy for v1.1 is still unmeasured.

## Measured macOS acceptance run

On the target Apple Silicon MacBook Air with 8 GB RAM, the live run used one bundled synthetic puzzle, two controlled derivatives and four rejection inputs. The ground truth was the original label file before model output was read. Cell correctness counts all 81 cells, including blanks.

| Input | Geometry | Correct cells | Review flags | Unflagged errors | EasyOCR calls | Recognition | Worker peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bundled Train PNG, cold start | Standard | 81/81 | 0 | 0 | 5 | 2.101 s | 407.6 MiB |
| Controlled tilt and uneven spacing | Observed local grid | 81/81 | 0 | 0 | 5 | 0.221 s | 415.0 MiB |
| Controlled rotation, corrected 90° clockwise | Standard | 81/81 | 0 | 0 | 5 | 0.166 s | 416.1 MiB |

All three previews and snapshots passed integrity checks and all three solutions passed independent grid validation. The local case had 100 supported crossings and a global fit residual of approximately 9.12 canonical pixels. White, unrelated and incomplete inputs returned `not_found`. The two-board input returned `ambiguous`. All four returned no machine grid.

The exact macOS admission threshold is 1,610,612,736 bytes (1.5 GiB). Available memory at the start of the three runs was 3,095.3, 2,845.5 and 2,845.5 MiB. Pressure stayed normal in that series. System swap usage was 487.6 MiB before and after the run. Sampled backend and frontend tree peak RSS was 508.3 MiB and 98.0 MiB, reaching 606.3 MiB combined. Process RSS can include shared pages. A separate real attempt under 1.18 GiB of available memory and warning pressure returned HTTP 503. Successful runs resumed once normal pressure and sufficient memory returned. The release preserves the existing runtime memory rejection and concurrency controls. These measurements describe the target laptop and the supplied small images.
