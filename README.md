# SudokuVision-Solver | iWISE 2026 Challenge 11

SudokuVision-Solver is a CPU-based computer vision and machine learning application for printed Sudoku puzzles. Smart AI detects the board, extracts 81 cells, reads the clues, and opens an editable review grid. Confirm all 81 cells, including blanks, before solving. Classic mode provides playable puzzles with three difficulty levels. The app records solutions and shows the verified reasoning behind each placement.

## Problem and key features

A solver needs an accurate transcript before it can apply Sudoku rules. Camera angle, uneven cell spacing and ambiguous digits make transcription error-prone. Smart AI separates orientation, recognition, review and solving. It shows the geometry used, the rectified board and evidence for each cell. Classic mode, saved solutions and verified explanations work without an uploaded image.

## How it works

Release v1.1 uses `recognition-group-ink-ocr-gridfix-v2.1` with the existing v2 detector as its primary path. OpenCV locates and rectifies the grid. Only geometrically validated contours suppress overlapping proposals. The app extracts 42 × 42 cell crops with a four-pixel inset and applies preprocessing B. Histogram of Oriented Gradients (HOG) features feed a trained 10-class LinearSVC (`C=1`, the 256-puzzle selection). The model scores are uncalibrated margins.

The CPU EasyOCR English recognition model examines raw grayscale crops selected by the fixed ink, low-margin, and Sudoku-conflict rules. Group-based Fusion evaluates proposals simultaneously and flags unresolved conflict components for review. Users can inspect the rectified image, cell crops, model outputs, and reasons for review, then correct the grid. The solver uses Minimum Remaining Values (MRV) to search for a solution and checks uniqueness plus row, column, box, and clue constraints. The explanation shows naked singles, hidden singles, and labeled search choices, with legal candidates and the related cells.

The backend uses Python, NumPy, OpenCV, scikit-image, scikit-learn, Pillow, EasyOCR and PyTorch. The frontend uses Next.js, React and TypeScript.

### Image-to-solution pipeline

```mermaid
flowchart TD
    A["Upload image"] --> B["Preview EXIF orientation and confirm quarter-turn"]
    B --> C["Standard OpenCV grid detection"]
    C -->|Detected| D["Standard homography and 81 crops"]
    C -->|Not found| E["Adaptive Grid Recovery"]
    C -->|Ambiguous or uncertain| X["Reject image"]
    E -->|Observed grid| F["Verified global fit or 81 local quads"]
    E -->|Insufficient evidence| X
    D --> G["Preprocessing B, HOG and SVM"]
    F --> G
    G --> H["Selective EasyOCR and Group-based Fusion"]
    H --> I["Review and confirm all 81 cells"]
    I --> J["MRV and backtracking"]
    J --> K["Verified solution and explanations"]
```

[Geometry, orientation and validation](docs/product-v1.1.md) documents the two paths and the evidence recorded for each request.

## Installation

Use Python 3.11.0, Node.js 22.20.0, npm and Git. The instructions cover Apple Silicon macOS and the original Windows setup. Run commands from the repository root. The product starts from a Git checkout or an extracted release archive.

### macOS (Apple Silicon)

```sh
python3.11 -m venv .venv/stage5
.venv/stage5/bin/python -m pip install -r requirements-stage5.txt
npm ci --prefix frontend --no-audit --no-fund
NEXT_TELEMETRY_DISABLED=1 npm --prefix frontend run build
```

The macOS PyTorch and torchvision wheels use the same release numbers as the Windows CPU wheels. EasyOCR uses `gpu=False`. Dependency pins, model hashes and recognition policy are checked at startup.

### Windows (PowerShell)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
python -m venv .venv/stage5
New-Item -ItemType Directory -Force .venv/runtime-temp | Out-Null
. ./artifacts/migration/use-project.ps1
./.venv/stage5/Scripts/python.exe -m pip install -r requirements-stage5.txt
npm ci --prefix frontend --no-audit --no-fund
$env:NEXT_TELEMETRY_DISABLED = '1'
npm --prefix frontend run build
```

### Runtime weights

The trained SVM is at `artifacts/stage5c/svm-C1.0.joblib`. Its SHA-256 is `90df9a6eb3b65c1a057df961e4a7706f655f35657f6940d528c748a2efc9464b`.

When `artifacts/stage5b/easyocr-weights/english_g2.pth` is absent, download and extract the [official EasyOCR English recognition asset](https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip) into that directory. The extracted file must have SHA-256 `e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8`. Verify with `shasum -a 256 artifacts/stage5b/easyocr-weights/english_g2.pth` on macOS or `Get-FileHash artifacts/stage5b/easyocr-weights/english_g2.pth -Algorithm SHA256` in PowerShell. Automatic model downloads are disabled. Upstream assets retain their rights. See [Third-party notices](THIRD_PARTY/NOTICES.md).

## Run locally

On macOS, use two terminals at the repository root. In the first:

```sh
mkdir -p .tools/easyocr
export EASYOCR_MODULE_PATH="$PWD/.tools/easyocr"
export SUDOKU_RECOGNITION_ARCHITECTURE=group
.venv/stage5/bin/python -B -u -m src.stage7_final_api --port 8765
```

When the backend prints `STAGE7 READY`, start the frontend in the second terminal:

```sh
export NEXT_TELEMETRY_DISABLED=1
export SUDOKU_MODEL_URL=http://127.0.0.1:8765/api/v1/sudoku
node ./frontend/node_modules/next/dist/bin/next start ./frontend -p 3000 -H 127.0.0.1
```

On Windows, start the backend from PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
. ./artifacts/migration/use-project.ps1
$env:SUDOKU_RECOGNITION_ARCHITECTURE = 'group'
./.venv/stage5/Scripts/python.exe -B -u -m src.stage7_final_api --port 8765
```

In a second PowerShell terminal at the repository root:

```powershell
$env:NEXT_TELEMETRY_DISABLED = '1'
$env:SUDOKU_MODEL_URL = 'http://127.0.0.1:8765/api/v1/sudoku'
node ./frontend/node_modules/next/dist/bin/next start ./frontend -p 3000 -H 127.0.0.1
```

Open [the local app](http://127.0.0.1:3000). Check the backend at [the health endpoint](http://127.0.0.1:8765/api/v1/sudoku/health). The health endpoint verifies startup readiness. The recognition worker loads the models on its first eligible request and reuses them for subsequent uploads. Keep the servers on loopback.

### macOS demonstration memory

The final API starts image recognition on macOS with **1.5 GiB of available memory and normal kernel memory pressure**. It protects a 768 MiB system reserve and caps the recognition worker at 2 GiB. The request budget also accounts for available headroom and the existing worker's resident models. Recognition uses one persistent worker, allows one computation at a time, and asks the macOS allocator to reclaim unused blocks after image processing. Critical pressure, sustained warning pressure and the worker limit can stop a request. The API returns a retryable HTTP 503 when memory is insufficient. Train and research entry points keep their original limits. The final API uses its original 3 GiB preflight and 2 GiB reserve outside macOS or when the Darwin pressure reading is unavailable. Windows also caps system Commit at 85%.

The preflight uses `psutil.virtual_memory().available` (free plus inactive memory on macOS) and the pressure level from `kern.memorystatus_vm_pressure_level`. macOS can reclaim some cached pages and compress others. Validation tracked file-backed and purgeable pages, physical compressor use and swap-outs with `vm_stat`, plus system swap occupancy. These counters describe overlapping parts of the system, so the preflight uses the available-memory estimate directly. See the [psutil macOS implementation](https://github.com/giampaolo/psutil/blob/release-7.0.0/psutil/_psosx.py) and [Apple's pressure-level mapping](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_memorystatus_notify.c).

The v1.0 release was tested on a MacBook Air with an Apple M3, 8 GiB of RAM and macOS 14.6, PowerPoint, Chrome and VS Code were open for two consecutive five-request series. The bundled Train image and a 12 MP JPEG rendering of the same board each completed five image-to-solution requests through the published API routes, including five EasyOCR calls per image. All ten solutions preserved the confirmed clues. Each series reused one recognition worker. Memory pressure stayed normal with zero swap growth. The sampled peak was 415 MiB for the recognition worker on the Train PNG and 709 MiB on the 12 MP JPEG. With the API parent, solver and frontend included, peak summed RSS was 655 MiB and 1,029 MiB, respectively. RSS can include shared pages.

At 1 GiB the cold worker would have only 256 MiB above the 768 MiB reserve, below the measured recognition peak. Under added memory load, a 12 MP request still completed with 1.59 GiB available at admission, then a later request received HTTP 503 when macOS reported warning pressure. Requests resumed once pressure returned to normal. For a live demonstration, complete one upload with the presentation applications already open. Use the bundled Train image under `examples/synthetic/` for the supplied repeatable example.

## Use Smart AI

1. Upload a JPEG, PNG or WebP up to 5 MB, or choose **Try sample image**.
2. Check the preview and use **90° left** or **90° right** if needed. Select **Confirm direction & recognize**.
3. Review the detected board and cell evidence, including the blanks and flagged cells. Edit any incorrect cell.
4. Confirm all 81 cells, then select **Solve Puzzle**. View the verified solution and its explanation.

## Lightweight checks

```sh
.venv/stage5/bin/python -B -m unittest -q tests.test_final_gridfix_product tests.test_grid_valid_dedup tests.test_group_product_integration tests.test_group_api_readiness tests.test_stage7 tests.test_solution_explanation tests.test_input_compatibility tests.test_product_geometry_orientation
node --test frontend/tests/*.test.mjs
```

On Windows use `./.venv/stage5/Scripts/python.exe` for the Python command. For a live smoke test, upload the provided Train image from `examples/synthetic/`, inspect the rectified board and cell evidence, review all 81 cells, then solve. The **Try sample image** button uses the verified development photo when installed and the bundled Train example otherwise.

## Data, training and reproduction

SudokuVision-12K contains 2,000 source puzzles with six variants each and a puzzle-grouped split of 9,600 Train, 1,200 Validation and 1,200 Test images. The 12,000 boards contain 972,000 labeled cell positions (81 per board). All six variants of each base puzzle stay in one split to prevent variant leakage. Rendering uses Pillow, OpenCV, audited fonts and fixed seed and split manifests. Training crops use the same four-pixel inset and 42 × 42 dimensions. The project compared SVM, custom CNN checkpoints and EasyOCR. The 256- and 1,600-puzzle SVM variants each read 13 of 18 real development boards exactly before backup fusion, so the smaller SVM-B remains primary. The archive retains Direct-block CSR64, dense/CSR equivalence checks and bounded training tools.

The repository includes compact manifests and one unchanged Train image/annotation pair. Normal play, image upload and solving require no dataset installation. Restore the following from the research archive for historical reproduction:

| Resource | Location |
| --- | --- |
| Kyubyong Park's Sudoku 1M numerical puzzles | `data/raw/sudoku.csv` |
| SudokuVision-12K images, annotations and frozen run metadata | `data/synthetic/full-dataset-v1/`, including `dataset-manifest.jsonl`, `run-config.json` and `run-summary.json` |
| Exact audited fonts and notices | `.venv/font-audit-resources/verified/` and `.venv/font-audit-resources/stage5d1/` |
| Stage 5C plans, caches and HOG/label arrays | `artifacts/stage5c/`, including `plan.json`, `cache-*.json`, `hog-*.json`, `train-hog.npy`, `train-y.npy`, `validation-hog.npy` and `validation-y.npy` |
| Official iCoSys Sudoku Dataset V2 by Wicht and Hennebert, for historical evaluation | `data/external/icosys-v2/`, including `v2_train.tar.bz2`, `v2_test.tar.bz2`, `datasets/v2_train.desc`, `datasets/v2_test.desc` and `outlines_sorted.csv` |
| Owner-provided Stage 5D photos, reference annotations and diagnostics | `data/processed/stage5d-real-v1/`, `artifacts/stage5d-real-reference-v1/`, `metadata/manifests/stage5d-real-freeze-v1.json` and `data/synthetic/stage5d2-diagnostic-v1/` |

For historical rendering in a separate research checkout, install `requirements.txt` in a renderer venv, restore the original audited fonts and use `python -m src.generate_synthetic_dataset --confirm-full-generation`. For the original Stage 5C SVM training sequence, use the Stage 5 environment and restore its input artifacts first:

```sh
python -m src.stage5c_experiments plan
python -m src.stage5c_experiments cache --authorized-local-run
python -m src.stage5c_experiments features --authorized-local-run
python -m src.stage5c_experiments svm --authorized-local-run
```

Use a separate research checkout and keep archived outputs intact. Each stage applies its original resource, integrity and resume requirements. See [publication and source attribution](docs/checkpoint-publication-notices.md) and [the data manifest directory](metadata/manifests/).

## Scientific results and known limits

The [official Stage 8 report](docs/stage8-final-evaluation-report.md) evaluated `recognition-ink-ocr-v1`. Its automatic and oracle synthetic Test runs each had 1,200/1,200 exact transcripts and answers. On iCoSys real photos, the automatic run obtained 23/40 usable geometries and 1/40 exact board and answer. Oracle obtained 1/40 exact board and 2/40 correct answers. Failures remain in the denominators. The 40 real photos represent 28 exact puzzle groups. Reference orientation and approximate outlines complicate interpretation.

The Group v1 development and protection runs obtained 1,200/1,200 exact Validation boards, 657/684 exact diagnostics, 14/18 exact paper development boards with six errors (six independent puzzles), and 0/2 exact monitor boards with 31 errors. The final geometry repair preserved all 18 prior photo geometries and recovered one display-photo geometry. The final revision has no independent held-out score. See [the post-evaluation addendum](docs/stage8-post-evaluation-addendum.md).

Faint borders, moiré, curved paper and wrong contour proposals remain challenging. Unflagged cells can contain recognition errors. The v1.1 recovery handles bounded cases with observable, near-axis internal lines in an outer-rectified frame. Severe curvature, occlusion, lens distortion and arbitrary orientation remain outside the release scope. Future work includes evaluation on independently sourced photos and coverage of more complex grid geometry. The deployed architecture uses mandatory review of all 81 cells.

## Project layout and provenance

- `src/` contains generation, geometry, HOG, training, OCR, Fusion, inference, API, MRV and explanation code.
- `frontend/` contains the Next.js application, static assets and package lockfile.
- `tests/` and `frontend/tests/` contain regression tests.
- `metadata/manifests/` contains data provenance and the recognition records.
- `artifacts/` contains runtime weights and selected verification evidence and figures.
- `examples/synthetic/`, `docs/` and `THIRD_PARTY/` contain the Train sample, scientific reports and upstream credits.

`SOURCE-MANIFEST.json` records SHA-256 values from the original transfer archive. For the portable release, recognition records use portable evidence paths and updated checksums for the startup compatibility code. Detector, model weights, recognition policy, scientific evidence and experiment metrics retain their original contents. The published frontend and backend check the same manifest identities. Preserve the original contributor and source attribution when redistributing this project.

## Scientific references and attribution

- SudokuVision data and font sources are recorded in [publication and source attribution](docs/checkpoint-publication-notices.md).
- Wicht and Hennebert's iCoSys Sudoku Dataset V2 is used in the historical evaluation under the provenance and attribution recorded in [the official Stage 8 report](docs/stage8-final-evaluation-report.md).
- The implementation uses OpenCV for projective geometry, scikit-image for HOG, scikit-learn's LinearSVC and EasyOCR for its selective backup stage. [Project license](LICENSE) · [Third-party notices](THIRD_PARTY/NOTICES.md)
