# Stage 8 — Final Held-out Evaluation: audited final report

2026-12-10, Asia/Tehran. Status: **saved-result technical audit PASS; final owner acceptance pending**.
All reported inference was performed locally by the owner. This review read existing outputs,
replayed deterministic crop/decision calculations and verified stored solutions; it did not
rerun Detector, SVM, EasyOCR or Solver searches. No model selection, tuning or post-Test repair
was performed. Original campaign evidence remains unchanged.

## Principal finding

The frozen system achieved exact transcription and the correct reference solution on all
1,200 synthetic Test images. On the 40 official real photographs, automatic geometry returned
23 usable boards, and only **1/40** images had both exact transcription and the correct solution.
Reference-outline-assisted Oracle recognition also transcribed only **1/40** exactly, while
returning **2/40** correct solutions. These results support strong performance within the
approved synthetic generator domain, not reliable autonomous recognition of arbitrary real photos.

The iCoSys Oracle comparison includes a documented semantic-orientation/ordering confound
on sideways images and approximate reference outlines. It is not a clean isolated digit-classifier
benchmark or a guaranteed geometric upper bound. Registered scores are retained unchanged.

## 1. Locked experiment, provenance and integrity

The accepted engine is `recognition-ink-ocr-v1`: existing classical Detector, direct 42×42
grayscale extraction with four-pixel inset and the accepted pixel-edge convention,
HOG + SVM-256 C=1, preprocessing B, selective raw-crop EasyOCR, the fixed three-route
policy without centering, sequential conflict/replacement/review rules. Gaussian and Median
filters remain excluded. Opaque-PNG compatibility remains enabled outside the frozen engine.
All 81 cells, including unflagged cells and blanks, require explicit confirmation in the product.

| Identity | SHA-256 |
| --- | --- |
| Recognition freeze file | `d89fd746c34880c835502a663686eb5dad2cbc5c0679a3d4961f171a666c41d3` |
| Stage8 plan | `8946e876baa35165e1645067cda1a33b74c36c29a606763b5627d22423293282` |
| Synthetic full manifest | `2d5b451d9244af490122cba199c6bc4c553b865c4fb3b3b940c1b96bfcaded38` |
| iCoSys manifest | `83dd84cddbefb1117b12cfdfd7f55db9206fba56d3c861d643403e1f95e9a5f5` |
| SVM weights | `90df9a6eb3b65c1a057df961e4a7706f655f35657f6940d528c748a2efc9464b` |
| EasyOCR weights | `e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8` |

The read-only frozen verifier passed source, model and dependency identities. The accepted
freeze records the exact policy, dependency versions and source hashes; it is authoritative,
rather than a newly reconstructed configuration. Evaluation code and reference manifests are
also pinned by the Stage8 plan. JSON validation uses the accepted versioned hash format.

Pinned dependency versions:

```json
{
  "easyocr": "1.7.2",
  "numpy": "2.4.6",
  "opencv-python-headless": "4.13.0.92",
  "pillow": "10.4.0",
  "psutil": "7.0.0",
  "scikit-image": "0.26.0",
  "scikit-learn": "1.7.2",
  "torch": "2.9.1+cpu"
}
```

| Audit item | Verified count |
| --- | --- |
| automatic_pixel_replays | 99063 |
| crop_arrays | 2463 |
| input_pairs | 1240 |
| oracle_pixel_replays | 100440 |
| parsed_OCR_records | 14094 |
| solver_record_references | 3676 |
| stage_records | 2480 |
| svm_score_values | 1995030 |
| verified_unique_solution_references | 3643 |


All 1,240 expected image/annotation pairs and completion inventory hashes passed. There are
2,480 complete Automatic/Oracle records; 2,463 crop arrays (1,223 Automatic and 1,240 Oracle).
The 17 missing automatic arrays correspond exactly to rejected real-photo geometry, not lost files.
All 1,995,030 stored SVM score values were finite and consistent with prediction argmax;
14,094 stored OCR records were reparsed and frozen routing/fusion reproduced. Pixel replays
checked 99,063 automatic and 100,440 oracle crops without rerunning detection.
All labels, branch identities, model/input/array hashes, output inventory hashes and report
metrics agreed. No missing, duplicate, inconsistent, truncated or partial case was found.
There were 2,664 distinct validated Solver-cache files;
3,643 unique-solution record references passed independent Sudoku-constraint/given-preservation
checks (reference reuse means these are not 3,643 independent puzzles).

Each cohort has one successful PASS attempt and one model-worker start. No safety stop,
campaign interruption or actual resumed partial run was recorded. Resume remains implemented,
but an uninterrupted run is not empirical proof of interruption recovery. No successful inference
was repeated for this audit. One Oracle raw-grid Solver timeout (image166) is a retained task outcome,
not an interrupted campaign. CPU-only PyTorch `pin_memory` warnings appeared 2,400 times in
the synthetic log and 63 times in the real log. PowerShell rendered stderr with a
`NativeCommandError` wrapper; no Python traceback or safety-gate stop occurred and both
completion inventories passed. The warning has no accelerator-memory benefit on CPU.

## 2. Cohorts, independence and scoring definitions

Synthetic Test contains 1,200 images of 200 unseen base puzzles, with six variants each.
It uses the same generator and three approved font families as training. iCoSys contains
40 official Test images but only **28 exact puzzle-string groups**. Six groups repeat within
Test. Historical iCoSys Train/Test contains 15 shared puzzle groups: 94 Train photos remain
embargoed; 26/40 Test photos belong to those historically shared groups. The other 66 source
Train photos remain diagnostic-only, not fitting data. No exact-content overlap was found
with synthetic training/validation, known Stage5D/monitor-development references or audited
Stage7 user-board records. Earlier annotation QA exposure is disclosed; this is a holdout
from fitting/selection, not a claim that nobody ever viewed the photos. EasyOCR pretraining
contents cannot independently be proven disjoint from all web images. Exact-string checks
do not rule out Sudoku isomorphisms or common publication/capture dependence.

Automatic inference receives image bytes only; reference labels/corners are read downstream,
after automatic persistence. Oracle uses synthetic annotation quadrilaterals or historical
iCoSys outlines in a separate branch. References never enter Detector or classifier inputs.
No human correction or fabricated human confirmation is counted. Oracle is reference-assisted,
not automatic product success.

All-input cell accuracy includes 81 unavailable predictions for every rejected image.
Unavailable (`-1`) is not blank (`0`). Digit/Blank Accuracy use true-digit/true-blank support.
Exact Board Accuracy requires all 81 values correct. Macro-F1 is the arithmetic mean of
F1 for fixed classes 0–9; each F1 is 2TP/(2TP+FP+FN), with zero for undefined classes.
Balanced Accuracy averages recall over classes with true support. Invalid/unavailable
predictions count as false negatives, not an extra equally weighted class. These two averages
are not single numerator/denominator accuracies. Raw score margins are not calibrated confidence.

Solver Solve Success means a returned, independently valid unique solution. Exact Solution
Accuracy additionally requires equality to the reference solution. Strict end-to-end success
requires exact input transcription AND a correct unique solution; answer-only success is
reported separately. Every denominator below retains geometry and recognition failures.

## 3. Final Ink-OCR recognition: four distinct panels

| Panel | Cell Accuracy | Digit Accuracy | Blank Accuracy | Macro-F1 | Balanced Accuracy | Exact Board Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Synthetic Test — Automatic | 97,200/97,200 (100.00%) | 40,566/40,566 (100.00%) | 56,634/56,634 (100.00%) | 100.00% | 100.00% | 1,200/1,200 (100.00%) |
| Synthetic Test — Oracle | 97,200/97,200 (100.00%) | 40,566/40,566 (100.00%) | 56,634/56,634 (100.00%) | 100.00% | 100.00% | 1,200/1,200 (100.00%) |
| iCoSys Test — Automatic | 1,619/3,240 (49.97%) | 439/1,156 (37.98%) | 1,180/2,084 (56.62%) | 53.13% | 39.87% | 1/40 (2.50%) |
| iCoSys Test — Oracle | 2,443/3,240 (75.40%) | 525/1,156 (45.42%) | 1,918/2,084 (92.03%) | 54.87% | 50.23% | 1/40 (2.50%) |


All synthetic panel denominators are 97,200 cells, 40,566 digits and 56,634 blanks; real panel denominators are 3,240 cells, 1,156 digits and 2,084 blanks.


![Automatic/Oracle and synthetic/real comparison](../artifacts/stage8-final-review/figures/01-performance-comparison.png)


| Panel | Total incorrect/unavailable | Unavailable | Digit→blank | Digit→wrong digit | Blank→digit | Review cells | Flagged known errors | Unflagged errors | Known-error review coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic Test — Automatic | 0 | 0 | 0 | 0 | 0 | 14 | 0 | 0 | N/A (no support) |
| Synthetic Test — Oracle | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | N/A (no support) |
| iCoSys Test — Automatic | 1621 | 1377 | 128 | 101 | 15 | 1627 | 175 | 69 | 175/244 (71.72%) |
| iCoSys Test — Oracle | 797 | 0 | 415 | 216 | 166 | 1069 | 490 | 307 | 490/797 (61.48%) |


Real automatic review counts include 1,377 unavailable cells requiring whole-board rejection/review,
plus 250 actual flagged transcribed cells: 175 errors and 75 correct cells. Real Oracle flags
1,069 cells: 490 errors and 579 correct cells. Synthetic flags (14 Automatic, 6 Oracle) are
all extra warnings on correct cells. Absence of a flag is not an accuracy guarantee.

![Error distribution](../artifacts/stage8-final-review/figures/04-error-distribution.png)

Confusion matrices retain the unavailable column; exact counts are in
[confusion-counts.csv](../artifacts/stage8-final-review/confusion-counts.csv), with class
TP/FP/FN/recall/F1 in [per-class.csv](../artifacts/stage8-final-review/per-class.csv).

![Final Ink-OCR confusion](../artifacts/stage8-final-review/figures/02-confusion-ink_ocr.png)

## 4. Component analysis: primary SVM and selective EasyOCR

| SVM panel | Cell | Digit | Blank | Macro-F1 | Balanced | Exact board | Digit→blank | Digit→digit | Blank→digit | Ink corrected SVM errors | Ink newly wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic Test — Automatic | 97,200/97,200 (100.00%) | 40,566/40,566 (100.00%) | 56,634/56,634 (100.00%) | 100.00% | 100.00% | 1,200/1,200 (100.00%) | 0 | 0 | 0 | 0 | 0 |
| Synthetic Test — Oracle | 97,200/97,200 (100.00%) | 40,566/40,566 (100.00%) | 56,634/56,634 (100.00%) | 100.00% | 100.00% | 1,200/1,200 (100.00%) | 0 | 0 | 0 | 0 | 0 |
| iCoSys Test — Automatic | 1,536/3,240 (47.41%) | 341/1,156 (29.50%) | 1,195/2,084 (57.34%) | 45.91% | 32.34% | 0/40 (0.00%) | 268 | 59 | 0 | 98 | 15 |
| iCoSys Test — Oracle | 2,403/3,240 (74.17%) | 320/1,156 (27.68%) | 2,083/2,084 (99.95%) | 45.48% | 35.08% | 0/40 (0.00%) | 751 | 85 | 1 | 205 | 165 |


On real Automatic crops Ink-OCR corrects 98 SVM mistakes but introduces 15, a net gain of 83
cells and one exact board. On Oracle crops it corrects 205 but introduces 165, a net gain of
40 cells and one exact board. This demonstrates selective complementary value and also
real regressions; it does not establish that cascade replacement is universally beneficial.
On synthetic Test both components already have perfect SVM transcription, and fusion leaves it intact.

EasyOCR below is evaluated **only on routed/called cells**, not on unqueried cells or complete
boards. Branch-specific query populations differ; do not rank these values as a fair standalone
full-dataset SVM-versus-EasyOCR comparison. No missing call is guessed as blank.

| Called-only EasyOCR | Cell | Digit | Blank | Macro-F1 fixed10 | Balanced supported | Errors | Invalid outputs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic Test — Automatic | 5,986/6,000 (99.77%) | 5,986/6,000 (99.77%) | N/A (no support) | 89.90% | 99.78% | 14 | 14 |
| Synthetic Test — Oracle | 5,994/6,000 (99.90%) | 5,994/6,000 (99.90%) | N/A (no support) | 89.96% | 99.90% | 6 | 6 |
| iCoSys Test — Automatic | 213/458 (46.51%) | 201/406 (49.51%) | 12/52 (23.08%) | 52.10% | 45.90% | 245 | 123 |
| iCoSys Test — Oracle | 655/1,636 (40.04%) | 366/946 (38.69%) | 289/690 (41.88%) | 42.15% | 39.14% | 981 | 324 |


Synthetic queries contain only true digits, so blank accuracy is undefined and fixed-ten
Macro-F1 has a 90% ceiling even for perfect digit recognition. Invalid outputs count as errors
without treating `-1` as an eleventh equally weighted class. Real Automatic queries include
406 digits/52 blanks; Oracle queries include 946 digits/690 blanks. The same-called-cell
SVM/Ink/EasyOCR metrics are retained in `supplement.json` for matched comparisons.
Raw text, confidence and rejection evidence remain in original checkpoints; no multidigit output
was silently truncated to one digit. EasyOCR confidence is not directly comparable to an SVM score.

![SVM confusion](../artifacts/stage8-final-review/figures/02-confusion-svm.png)
![EasyOCR called-only confusion](../artifacts/stage8-final-review/figures/02-confusion-easyocr_called.png)

## 5. Geometry and Automatic versus Oracle

| Cohort | Detection return success | Geometry failure | Quad N | Mean IoU | Min IoU | Mean raw corner px | Max raw corner px | Mean canonical px | Max canonical px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| synthetic-test | 1,200/1,200 (100.00%) | 0/1,200 (0.00%) | 1200 | 0.997472 | 0.993916 | 0.6967 | 1.7421 | 0.6967 | 1.7738 |
| icosys-test | 23/40 (57.50%) | 17/40 (42.50%) | 23 | 0.974761 | 0.959731 | 4.3498 | 7.1063 | 4.2176 | 7.8618 |


Synthetic: detected 1,200/1,200; no uncertain/ambiguous/not-found outcome. iCoSys:
detected 23/40, not_found 16/40 (40%), uncertain 1/40 (2.5%), ambiguous 0/40.
Oracle does not run Detector: a 100% reference-crop availability rate is not a detection success rate.
At 50 canonical pixels per cell, mean/max corner error is 0.01393/0.03548 cells for synthetic,
0.08435/0.15724 cells for returned iCoSys quads. Max-corner ≤1/2/4px occurs in
832/1,200, 1,200/1,200, 1,200/1,200 synthetic returns and 2/23, 4/23, 8/23 real returns.

All 23 returned real target regions were visually inspected against the intended board;
**zero wrong-board selections were observed (0/23 reviewed; 0/40 all-input observed errors)**.
This is Work's visual board-region judgment, not fabricated owner confirmation, pixel-precise
geometry certification or proof of general detector correctness. The 17 non-selections remain
failures, not successful target selections. No returned quad triggered the IoU<0.5 proxy.
All 40 real inputs were inspected through the four saved contact sheets; returned boards were
also reviewed at enlarged overlay scale. Both synthetic contact pages were inspected, covering
18 representatives across all three fonts and six variants; no obvious target-selection or
clipping problem was observed at that viewing scale. This is representative visual QA, not
manual examination of every synthetic glyph. Original QA and derived review pages are retained.

IoU and corner errors are conditional on returned quads. Synthetic geometry has analytic
reference coordinates. Real historical outlines have approximate precision, so numerical
deviation is relative to that reference, not absolute subpixel truth. A global homography
does not correct curved paper or certify digit clipping/internal line placement. Stored crop
ordering and deterministic replay passed; that does not prove semantic orientation is correct.

Among the same 23 automatic-available images, Automatic correctly transcribes 1,619/1,863
cells (86.90%), 439/668 digits (65.72%) and 1,180/1,195 blanks (98.74%). Oracle on those
same images gets 1,454/1,863 cells (78.05%), 357/668 digits (53.44%) and 1,097/1,195 blanks
(91.80%). Automatic has 1/23 exact boards; matched Oracle has 0/23. Thus the global Oracle
gain largely includes making the other 17 images available; it cannot be assigned solely
to improved geometry, and the reference-outline path is not a universal upper bound.

**Orientation confound:** images1024 and1041 are visibly sideways. In image1041, the registered
reference starts R1C1=2, whereas the physical image-top-left crop contains a sideways6.
The current image-top corner ordering and canonical reference order are not semantically
aligned there. A visual-only rotated mosaic illustrates this; predictions were not rotated,
reordered, rerun, removed or rescored. This is a missing orientation capability in the
registered canonical-output task and a confound for interpreting every Oracle discrepancy
as isolated glyph-recognition failure. It is not evidence that the official clue matrix is wrong.

![Geometry](../artifacts/stage8-final-review/figures/07-geometry.png)

## 6. Solver and end-to-end outcomes

| Panel | Unique/Solve success | Conflicts | Invalid format | No solution | Multiple | Timeout | Not transcribed | Solver error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synthetic Test — Automatic | 1,200/1,200 (100.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) |
| Synthetic Test — Oracle | 1,200/1,200 (100.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) | 0/1,200 (0.00%) |
| iCoSys Test — Automatic | 1/40 (2.50%) | 10/40 (25.00%) | 0/40 (0.00%) | 4/40 (10.00%) | 8/40 (20.00%) | 0/40 (0.00%) | 17/40 (42.50%) | 0/40 (0.00%) |
| iCoSys Test — Oracle | 2/40 (5.00%) | 17/40 (42.50%) | 0/40 (0.00%) | 5/40 (12.50%) | 15/40 (37.50%) | 1/40 (2.50%) | 0/40 (0.00%) | 0/40 (0.00%) |

| Panel | Exact reference answer/all inputs | Exact answer/reference eligible | Correct answer/returned unique | Strict exact-transcript + answer |
| --- | --- | --- | --- | --- |
| Synthetic Test — Automatic | 1,200/1,200 (100.00%) | 1,200/1,200 (100.00%) | 1,200/1,200 (100.00%) | 1,200/1,200 (100.00%) |
| Synthetic Test — Oracle | 1,200/1,200 (100.00%) | 1,200/1,200 (100.00%) | 1,200/1,200 (100.00%) | 1,200/1,200 (100.00%) |
| iCoSys Test — Automatic | 1/40 (2.50%) | 1/40 (2.50%) | 1/1 (100.00%) | 1/40 (2.50%) |
| iCoSys Test — Oracle | 2/40 (5.00%) | 2/40 (5.00%) | 2/2 (100.00%) | 1/40 (2.50%) |


Invalid-or-conflicting board rate is 0/1,200 in either synthetic branch, 10/40 (25%) real
Automatic and 17/40 (42.5%) real Oracle. Unique reference solutions exist for all 1,240 input
records. The synthetic derived solutions also match the accepted source solutions. iCoSys
DAT supplies clues, not official completed grids: reference answers are derived by the bounded
MRV Solver, with stored uniqueness status and independent constraints/given-preservation checks.
This is not a third-party independent proof of uniqueness. No new Solver search was run in review.

The automatic real solution is image211. Oracle's correct answers are image208 and image1088.
Image1088 Oracle has three **added digits in true blanks** (R3C3=4, R6C5=6, R6C6=3) that happen
to agree with the reference solution. Its answer is correct while its input transcription is not.
This is why Oracle answer-level success is 2/40 but strict end-to-end success remains 1/40.
Solver consistency cannot certify OCR. Neither Oracle nor raw offline solving bypasses the
live product's full-board user-confirmation requirement. Assisted success and human correction
time were not measured or simulated in Stage8.

![Solver outcomes](../artifacts/stage8-final-review/figures/05-solver-outcomes.png)
![Answer versus strict success](../artifacts/stage8-final-review/figures/08-answer-vs-strict-success.png)

## 7. Variants, fonts, severity and uncertainty

| Synthetic stratum | Images | Automatic exact | Oracle exact |
| --- | --- | --- | --- |
| dejavu_sans_mono | 396 | 396/396 (100%) | 396/396 (100%) |
| liberation_serif | 402 | 402/402 (100%) | 402/402 (100%) |
| roboto | 402 | 402/402 (100%) | 402/402 (100%) |
| v00_clean | 200 | 200/200 (100%) | 200/200 (100%) |
| v01_rotation | 200 | 200/200 (100%) | 200/200 (100%) |
| v02_perspective | 200 | 200/200 (100%) | 200/200 (100%) |
| v03_illumination | 200 | 200/200 (100%) | 200/200 (100%) |
| v04_quality | 200 | 200/200 (100%) | 200/200 (100%) |
| v05_composite | 200 | 200/200 (100%) | 200/200 (100%) |


All populated preregistered severity bins also have 100% cell and exact-board accuracy in
both branches; bin-specific counts are in [synthetic-strata.csv](../artifacts/stage8-final-review/synthetic-strata.csv).
Bins may overlap across parameters and must not be summed as independent samples. Registered
cutpoints are absolute rotation1/2degrees, blur1/3 and2/3px, noise1/255 and2/255, JPEG80/90,
brightness deviation.05/.10, gradient.05/.10 and composite.483333/.616667. Higher JPEG quality
means less degradation. These bounded generator ranges do not demonstrate robustness to
arbitrary difficult capture, unseen fonts or display moiré. Real source photos lack validated
font/severity annotations; no speculative real-font or severity labels are invented.

Uncertainty uses 2,000 percentile bootstrap resamples of complete exact-puzzle clusters,
seed20261210: 200 synthetic groups and28real groups. The estimand remains image-weighted,
while resampling respects repeated images. It does not assume81cells,6variants or40real photos
are independent. It cannot remove unobserved source/isomorphism/capture dependencies.

| Panel | Exact Board 95% cluster CI | Cell Accuracy 95% cluster CI | Exact reference answer 95% cluster CI |
| --- | --- | --- | --- |
| Synthetic Test — Automatic | 100.00%–100.00% | 100.00%–100.00% | 100.00%–100.00% |
| Synthetic Test — Oracle | 100.00%–100.00% | 100.00%–100.00% | 100.00%–100.00% |
| iCoSys Test — Automatic | 0.00%–8.82% | 37.34%–67.30% | 0.00%–8.82% |
| iCoSys Test — Oracle | 0.00%–8.70% | 71.31%–80.69% | 0.00%–13.89% |


The real Detection Success cluster interval is43.90%–75.02%. The paired Automatic-minus-Oracle
exact-board difference is0percentage points,95% cluster interval−7.15to+7.50points;
Automatic-only exact1, Oracle-only exact1, neither38, both0. This is not evidence of equivalence.
Synthetic bootstrap intervals degenerate to100% because every observed group succeeds; they
do not prove a100% population rate. No tiny cell-level p-values or independent-cell confidence
claims are used. All recognition-metric intervals are exported in `cluster-intervals.csv`.

![Variant comparison](../artifacts/stage8-final-review/figures/03-variants.png)

## 8. Visual case evidence and error attribution

| Case | Stored and visually checked evidence | Interpretation |
| --- | --- | --- |
| image211 | Automatic exact/correct unique answer; Oracle R5C1 truth8→3 and multiple solutions | Reference-outline extraction is not always better; exact glyph loss is not proven without masks. |
| image208 | Visible target; Automatic not_found; Oracle exact/correct unique answer | A geometry return failure, not evidence that a classifier alone cannot read this board. |
| image1088 | Automatic3errors/no_solution; Oracle3errors/correct unique answer | False clues can accidentally agree with the final solution; correct answer does not imply correct OCR. |
| image1041 | Sideways board; canonical matrix versus image-top crop mismatch | Orientation and ordering confound glyph-level interpretation; no posthoc repair or rescoring. |

Blur, color casts, colored digits, uneven illumination, folds and sideways glyphs are visible
in the real QA. These are observational associations, not controlled causal attribution to
individual factors. Returned quads generally surround the correct board, yet small errors can
still affect digit crops. It is not defensible to assign every error to geometry or every remaining
Oracle error to the digit classifier. The numeric error ledger includes all known discrepancies
and unavailable cells; weak cases are not removed.

Visual evidence: [all40 input contacts](../artifacts/stage8-final-v1/icosys-test/qa/contact-01.png),
[returned-board overlays](../artifacts/stage8-final-review/visual-review/detected-01.png),
[image211](../artifacts/stage8-final-v1/icosys-test/qa/ico-image211.png),
[image208](../artifacts/stage8-final-v1/icosys-test/qa/ico-image208.png),
[image1088](../artifacts/stage8-final-v1/icosys-test/qa/ico-image1088.png),
[orientation illustration](../artifacts/stage8-final-review/visual-review/orientation-1041.png).
See `visual-review.json` for exact inspection scope. Source images/evidence remain local;
this review does not grant redistribution rights.

## 9. Measured computation and resource scope

| Cohort | Actual campaign wall | Peak worker RSS | Peak worker Private | Min sampled system free | Max sampled Commit ratio |
| --- | --- | --- | --- | --- | --- |
| synthetic-test | 1100.855s | 386.77MiB | 520.74MiB | 5.837GiB | 39.91% |
| icosys-test | 102.633s | 398.14MiB | 530.64MiB | 4.842GiB | 40.14% |


Combined campaign wall time is1,203.488s (20m03.49s), including both branches, reference/raw
Solver work, checkpoint/report I/O and QA. It is not the sum of pure model inference only.
The synthetic campaign took18m20.86s; real took1m42.63s. Sampling interval is0.1s, so short
peaks can be missed. Worker-tree peaks exclude the supervisor, separate Solver processes,
browser and frontend: these are not total application RAM. Both runs retained the2GiB system
reserve and stayed below85%Commit; no resource gate was disabled. CPU execution uses the
recorded thread configuration; CPU utilization percentage was not instrumented.

Cold automatic model load was25.184s synthetic and18.356s real (one cold observation each).
First complete automatic phases were26.722s and20.288s. Do not treat these as stable cold-start
percentiles. Warm automatic complete phases, excluding the cold request and failed geometry,
were Median/P95=0.214/0.260s (n1,199) synthetic and0.642/1.107s (n22) real.

The following all-input engine-plus-raw-Solver times include cold start and fast failures;
they exclude browser/network/human confirmation and reference-solution derivation. They include
phase checkpoint overhead. Faster rejection does not mean successful recognition.

| Panel | N | Median | P95 |
| --- | --- | --- | --- |
| Synthetic Test — Automatic | 1200 | 0.340458s | 0.388440s |
| Synthetic Test — Oracle | 1200 | 0.290109s | 0.315549s |
| iCoSys Test — Automatic | 40 | 0.519485s | 1.219149s |
| iCoSys Test — Oracle | 40 | 1.125212s | 1.550637s |


| Cohort | Stage | N | Median | P95 |
| --- | --- | --- | --- | --- |
| synthetic-test | automatic_decode | 1200 | 0.004127s | 0.005589s |
| synthetic-test | automatic_detect | 1200 | 0.012618s | 0.013929s |
| synthetic-test | automatic_extract | 1200 | 0.017441s | 0.019274s |
| synthetic-test | automatic_preprocessing | 1200 | 0.004085s | 0.004575s |
| synthetic-test | automatic_hog | 1200 | 0.039642s | 0.046187s |
| synthetic-test | automatic_svm | 1200 | 0.000403s | 0.000468s |
| synthetic-test | automatic_routing_and_pixel | 1200 | 0.010750s | 0.013074s |
| synthetic-test | automatic_selective_easyocr | 1200 | 0.068500s | 0.078462s |
| synthetic-test | automatic_fusion | 1200 | 0.000476s | 0.000661s |
| synthetic-test | oracle_selective_easyocr | 1200 | 0.068800s | 0.077503s |
| icosys-test | automatic_decode | 40 | 0.002822s | 0.046537s |
| icosys-test | automatic_detect | 40 | 0.028991s | 0.054054s |
| icosys-test | automatic_extract | 23 | 0.018436s | 0.023634s |
| icosys-test | automatic_preprocessing | 23 | 0.004620s | 0.005101s |
| icosys-test | automatic_hog | 23 | 0.044438s | 0.056457s |
| icosys-test | automatic_svm | 23 | 0.000400s | 0.000439s |
| icosys-test | automatic_routing_and_pixel | 23 | 0.010549s | 0.016140s |
| icosys-test | automatic_selective_easyocr | 23 | 0.283162s | 0.509019s |
| icosys-test | automatic_fusion | 23 | 0.002181s | 0.004688s |
| icosys-test | oracle_selective_easyocr | 40 | 0.960920s | 1.324695s |


Stage distributions are recorded observations, not independent controlled microbenchmarks.
Their medians/P95 cannot be added to reconstruct a total percentile. Decode/Detector use all
inputs; recognition/extraction use available inputs only; selective OCR cost depends on query count.
Oracle phase time includes reference-crop work; Automatic complete phase includes decode,
Detector and extraction. No offline-fusion-only time is advertised as real system latency.
All stored timing summaries, including model access and branch phase totals, are exported in
[timing-summary.csv](../artifacts/stage8-final-review/timing-summary.csv).


| Panel | Logical EasyOCR queries | Actual calls | Reused calls |
| --- | --- | --- | --- |
| Synthetic Test — Automatic | 6000 | 6000 | 0 |
| Synthetic Test — Oracle | 6000 | 6000 | 0 |
| iCoSys Test — Automatic | 458 | 458 | 0 |
| iCoSys Test — Oracle | 1636 | 1636 | 0 |


Total actual EasyOCR calls:14,094. No byte-identical branch reuse occurred in these campaigns.
The maximum possible all-cell total was200,880 across two branches; selective execution
did not query unselected cells. Worker/image/score cache identities prevent incompatible resume.

![Processing-time distribution](../artifacts/stage8-final-review/figures/06-processing-time.png)

## 10. Scientific conclusion and acceptance recommendation

**Strengths:** reproducible puzzle-level synthetic holdout; frozen sources/weights and raw
evidence; explicit separation of detection, transcription, reference assistance and solving;
perfect observed in-domain synthetic transcription; inexpensive warm processing; selective
OCR recovers some SVM mistakes; returned solutions independently preserve the supplied clues.

**Remaining weaknesses:** poor official real-photo detection and canonical transcription,
missing semantic-orientation handling, domain/font/capture shift, approximate Oracle geometry,
sequential cascade conflict dependence, new cascade false digits, and unflagged errors. Display
moiré remains a known development limitation; filter experiments did not justify production adoption.

**Reliable claim:**100% observed exact boards on this1,200-image/200-puzzle synthetic Test
under the accepted generator/font/severity distribution. This does not imply100% on new real
images or unseen fonts. Correctly supplied/confirmed puzzles can be validated and solved,
but this Test does not measure a completed human-assisted workflow or user correction burden.

**Unsafe claim:**robust autonomous real-photo Sudoku solving, a guaranteed-correct cascade,
calibrated confidence, perfect Oracle glyph recognition, or40independent real puzzles.
All81cells require user review; geometry rejection must not silently proceed as success.
Solvability is not evidence of correct OCR. Unflagged cells still require checking.

**Stage8 recommendation:**accept the completed, reproducible registered evaluation and its
technical integrity **with the explicit interpretation limitations above**. Do not equate that
acceptance with passing a general real-photo product-accuracy target. A pure classifier-only
interpretation of iCoSys Oracle is not acceptable because of orientation/reference-geometry
confounds. No weak result is excluded and no post-Test configuration is selected. Owner formal
acceptance remains pending. Any future improvement requires separately authorized development
and a new held-out evaluation; these Test results must not become tuning data disguised as final evidence.

## 11. Reproduction and deliverable inventory

Original immutable evidence: `artifacts/stage8-final-v1/plan.json`, cohort `report.json`,
`completion.json`, `attempts/`, `cases/`, `solver-cache/`, resource logs and `qa/`.
Original campaign directory:8,925 files,800,586,802bytes (763.50MiB), including inputs' derived
evidence but not the source datasets. Figure exports:30files,2,577,813bytes (2.46MiB).
Derived review: `artifacts/stage8-final-review/audit.json`, `supplement.json`,
`cases.csv`, `cell-errors.csv`, `models.csv`, `geometry.csv`, `per-class.csv`,
`confusion-counts.csv`, `synthetic-strata.csv`, `cluster-intervals.csv`,
`timings.csv`, `timing-summary.csv`, `visual-review.json` and `figures/`.
Ten scientific figures are provided as PNG, SVG and PDF; plots were visually inspected.

`audit_saved.py` documents the saved-only verification; `supplement.py` derives matched counts;
`make_figures.py` and `write_reports.py` regenerate presentation artifacts only. No command to
repeat inference is needed. The plotting stack is isolated under the review artifact directory;
no model-virtual-environment dependency was changed. `plotting-environment.json` records its
versions; wheel downloads were checked against official PyPI SHA256 metadata. A failed initial
package-index connection is preserved as tooling evidence, not an evaluation failure.

The report/evidence inventory is sealed separately in `review-manifest.json`. Active branch:
`experiment/ocr-improvement`. Stable main/tag remain at
`206de39b956ee63079cf860d4af720ce72d5602f`. No Git staging, commit or push, frontend change,
training, Test-based tuning, source-model change or dataset modification was performed.
