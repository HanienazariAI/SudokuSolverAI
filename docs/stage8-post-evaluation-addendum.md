# Stage8 acceptance and post-evaluation orientation/Detector addendum

2026-12-10, Asia/Tehran. **Stage8 formally accepted by the owner for completeness,
technical validation and reproducibility, with the serious real-photo performance limitation
explicitly accepted.** This supersedes the earlier report's historical pending-acceptance status.
It does not certify reliable autonomous real-photo recognition.

This addendum is a post-evaluation, reference-assisted diagnosis of saved predictions and
existing evidence. It does not replace any official score, reference, report, completion file,
architecture or product behavior. No Detector/OCR/Solver inference or search was run.
The accepted recognition freeze remains `recognition-ink-ocr-v1`.

## 1. Orientation: observed cases and exact diagnostic definition

All40 saved real-photo contact entries were reviewed, including source orientation and returned
rectifications. **Two images (2/40=5%) have a confirmed quarter-turn mismatch with the registered
reference: image1024 and image1041.** Both were successfully detected. In both, a visual90°
counterclockwise rotation of the saved crop mosaic aligns the visible clue layout/glyphs with
the canonical reference. Source and extracted boards share that sideways orientation; the
homography normalizes the quadrilateral but does not estimate semantic digit orientation.
No additional90/180/270° mismatch was observed in the other38images. This is review evidence,
not an automated orientation capability or proof of perfect alignment in every other cell.

The diagnostic computes `np.rot90(P,k)` on each stored9×9 prediction matrix for k=0,1,2,3,
corresponding to0°,90°,180°,270° counterclockwise, and compares it with the unchanged reference.
It changes cell positions only: **already misread sideways glyphs remain misread**. Visual rotation
of mosaics is for inspection only; no rotated pixels were submitted to a model.
SVM and final Ink-OCR are both included in the exported504rows: (23Automatic+40Oracle)×2models×4angles.
No Automatic matrix is invented for the17failed geometries.

The following are correct-cell counts out of81 for the two confirmed cases. Selecting the
best angle by reference is an Oracle diagnosis, never an automatic product score. Ties are
explicit in JSON; the summary convention picks0,90,180,270in that order.

| Image | Branch | Model | 0° | 90° CCW | 180° | 270° CCW |
| --- | --- | --- | --- | --- | --- | --- |
| ico-image1024 | automatic | ink_ocr | 56 | 57 | 56 | 57 |
| ico-image1024 | automatic | svm | 57 | 59 | 57 | 57 |
| ico-image1024 | oracle | ink_ocr | 51 | 53 | 52 | 52 |
| ico-image1024 | oracle | svm | 57 | 59 | 57 | 57 |
| ico-image1041 | automatic | ink_ocr | 50 | 54 | 52 | 52 |
| ico-image1041 | automatic | svm | 53 | 54 | 53 | 53 |
| ico-image1041 | oracle | ink_ocr | 47 | 52 | 49 | 50 |
| ico-image1041 | oracle | svm | 52 | 54 | 52 | 53 |


For both branches and both models, the tie-broken per-image best angle is nonzero only for
these two images. image1024 Automatic Ink-OCR ties90°and270°; its matrix scores alone do not
uniquely establish orientation. The visible digit layout resolves90°CCW. SVM/Oracle evidence
and the visual mosaics independently support the same orientation. Rotational agreement is
not used to correct the product.

[Private visual evidence archived separately; not redistributed.]
[Private visual evidence archived separately; not redistributed.]

For completeness, applying ONE fixed rotation to every available Ink-OCR prediction matrix
gives the following correct-cell counts. Automatic uses only the same23available images;
Oracle uses all40. These are different denominators, not a paired branch comparison.

| Branch | N images / cells | 0° | 90° CCW | 180° | 270° CCW |
| --- | --- | --- | --- | --- | --- |
| automatic | 23 / 1863 | 1619 | 962 | 1127 | 969 |
| oracle | 40 / 3240 | 2443 | 1675 | 1770 | 1700 |


Choosing the reference-best rotation separately for each image increases Automatic Ink-OCR
from1,619to1,624/1,863 available cells (86.90%→87.17%), and Oracle from2,443to2,450/3,240
(75.40%→75.62%). Retaining all40images in the Automatic denominator gives49.97%→50.12%,
including the unchanged1,377unavailable cells. **Exact-board counts do not improve:** Automatic
stays1/40all-input (1/23available), Oracle stays1/40. SVM improves by only3Automatic and4Oracle
cells under the same posthoc rule. No posthoc Solver run or revised solution metric is produced.

This small gain does not establish that physical orientation correction before recognition
would have little value: matrix permutation cannot repair the original glyph-classification
errors caused by orientation. That counterfactual cannot be measured from these stored labels
alone. Conversely, orientation is not a sufficient explanation for the broad real-photo failures.

## 2. Seventeen Detector failures: observed outcomes versus causal evidence

All17source images were visually reviewed in enlarged montages. None has the quarter-turn
mismatch identified above. All target regions are visibly present; a genuinely missing outer
border is not established by this inspection. Modest skew/perspective, folds and imperfect lines
are descriptive observations, not controlled causal experiments.

| Group | Count | What is established | What remains unknown |
| --- | --- | --- | --- |
| Conservative boundary-support rejection |1: image1073|One valid contour candidate; border_support=3<4, touches_frame=false, cap=false. Stored reason `border_inferred_frame_touch_or_candidate_cap` resolves specifically to border support. |Whether a true border was physically missing; the rejection is not proof of missing image information. |
| Softness/lighting observations |14: image114,120,126,176,193,25,31,32,34,35,39,50,51,73|Visible softness/blur and thin/low-contrast lines, with uneven lighting/color casts. All return `not_found/insufficient_grid_evidence`. |The exact proposal-generation or grid-test failure is not saved. Blur/lighting are plausible contributors, not proven exclusive causes. |
| Fold/shadow observation |1: image1009|Fold/curvature and shadow; upright visible target;1quad checked,0supported candidates. |Which grid condition rejected it; a complete-looking border does not ensure the detector measures sufficient support. |
| Scene-structure observation |1: image208|Nearby second grid/text and uneven paper/illumination;10quads checked,0supported candidates. Oracle recognition was exact. |Whether border strength, topology, perspective or another threshold caused rejection. Nearby grids are not evidence of wrong-board selection, since no board was returned. |

Thus only **one specific rejection trigger is recoverable**; exact causal attribution remains
unknown for16not-found images. Three of those (image120,39,73) have0checked quads; the other13
have1–10checked quads but0supported candidates. `checked_candidates=0` does not prove that no
raw contour was generated: earlier geometric filtering is not logged per proposal. Failed
constraint evidence cannot be reconstructed without a new Detector run, which was not performed.
No candidate cap overflow, ambiguous result, model error or memory stop explains these17cases.

Per-image status, saved reason, counts, visual observations and uncertainty are in
[detector-failures.csv](../artifacts/stage8-posthoc-orientation/detector-failures.csv).
Review montages: [page1](../artifacts/stage8-posthoc-orientation/failures-1.png),
[page2](../artifacts/stage8-posthoc-orientation/failures-2.png),
[page3](../artifacts/stage8-posthoc-orientation/failures-3.png).

## 3. Unrotated, paired comparison on the same23images

These are the23images for which Automatic returned usable geometry, without excluding
difficult orientation cases. Both branches use exactly the same reference labels:1,863cells,
668digits,1,195blanks,23boards. These conditional results do not replace all40-image scores.

| Branch | Model | Cell Accuracy | Digit Accuracy | Blank Accuracy | Macro-F1 | Balanced Accuracy | Exact Board |
| --- | --- | --- | --- | --- | --- | --- | --- |
| automatic | ink_ocr | 1619/1863 (86.90%) | 439/668 (65.72%) | 1180/1195 (98.74%) | 74.10% | 69.05% | 1/23 (4.35%) |
| automatic | svm | 1536/1863 (82.45%) | 341/668 (51.05%) | 1195/1195 (100.00%) | 65.98% | 55.99% | 0/23 (0.00%) |
| oracle | ink_ocr | 1454/1863 (78.05%) | 357/668 (53.44%) | 1097/1195 (91.80%) | 61.72% | 57.57% | 0/23 (0.00%) |
| oracle | svm | 1431/1863 (76.81%) | 237/668 (35.48%) | 1194/1195 (99.92%) | 53.53% | 42.19% | 0/23 (0.00%) |


On matched available images, Automatic final transcription is better than reference-outline
Oracle transcription; the higher40-image Oracle cell accuracy is not a fair estimate of the
geometric benefit because it additionally makes17rejected images available. Real Oracle
outlines are approximate, not guaranteed optimal cell boundaries. Both paths retain the
orientation confound on the two sideways images. This comparison therefore does not prove
that arbitrary detected geometry is superior to accurate manual geometry.

## 4. Closure, preservation and approved next boundary

Official Stage8 reports, completions, scores, model/architecture identities and predictions remain
unchanged. The existing final-review manifest is preserved. This addendum records the owner's
acceptance and the specifically requested post-evaluation analysis; it is not model tuning,
architecture selection or a revised held-out benchmark. The preserved primary real Automatic
results remain1/40exact boards,1/40reference answers and23/40detected images.

Outputs: [analysis.json](../artifacts/stage8-posthoc-orientation/analysis.json),
[all rotation comparisons](../artifacts/stage8-posthoc-orientation/rotation-by-image.csv),
failure CSV and visual evidence. `analyze_saved.py` documents the arithmetic; it imports no
Detector, classifier or Solver execution function. Official input/branch JSON hashes are checked
on read. The separate posthoc manifest records hashes without modifying official evidence.

The original [technical report](stage8-final-evaluation-report.md) and
[Persian summary](stage8-final-summary-fa.md) remain the official score record. Their original
pending-acceptance wording is superseded by the owner's acceptance recorded at the top here.
No training, inference, threshold/Detector/frontend change, Git stage, commit or push occurred.
Stage8 evaluation is closed with its accepted limitations. Documentation and competition-release
preparation await the owner's next authorization.
