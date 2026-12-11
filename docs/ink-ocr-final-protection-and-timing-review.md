# ink-ocr: final protective and live-timing review

2026-12-08 /17 Azar1405. Saved-output analysis only. **Recommendation for owner
approval, not formal architecture freeze or Stage7 implementation authorization.**
Branch: `experiment/ocr-improvement`. Main/tag remain
`206de39b956ee63079cf860d4af720ce72d5602f`. No inference/training was run by Work.

## 1. Independent integrity findings

Evidence: `artifacts/ink-ocr-final-review-20261208/audit.py`, `audit.json`,
`integrity.json`, `audit.log`. The audit validates actual source crop bytes,
parent/model/configuration/source hashes, saved scores and labels, cell identities,
OCR parsing, deterministic routing and replacement/review decisions independently
of the experiment's own PASS flag. It recomputes metrics with sklearn from saved
predictions. No predictor, detector, training or experiment runner is invoked.

Protected:1884 unique case records,152604 predictions,9502 OCR cell records;
1200 Validation/97200 cells and684 diagnostic/55404 cells. All completion links,
baseline score classes/argmax/finiteness, source bytes and OCR input hashes match.
All9502 calls were new selective inference; **zero existing-cache reuses**. No
unrouted cells were sent to OCR. No missing, duplicate, partial outputs or active lock.

Timing:54 records=18photos×3repeats,339 measured selected OCR calls. One warmup
board,5 additional calls. Live SVM scores equal saved baseline exactly (maximum
absolute difference0); every prediction, route, review decision and cascade result
matches the previous saved offline ink-ocr output. Original model pins remain unchanged.

### Serialization defect found, not silently waived

In18/54 timing files, the generic `payload()` reader cannot recompute the stored
payload hash after ordinary JSON loading. `timed_board` constructs `ocr_cells` with
integer keys. Hashing sorts them numerically, JSON writes them as strings, and the
reader sorts strings lexicographically. This changes hash input order for mixed
one-/two-digit indices. Protection records do not use this layout and are unaffected.

For all18 affected files, restoring **only** the original integer type of those
keys reproduces both (a) the exact recorded SHA256 linked from completion and (b)
the exact original serialized PNG-independent JSON bytes. All54 timing payloads
are thus verified under their actual writer representation; numeric outputs are
not corrupted. Actual file-byte SHA256 values are preserved in the independent
integrity inventory. The exact affected file list is in `audit.json`.

This is a real format/reload/resume defect, not a pin_memory warning. Do not label
the generic round-trip hash check PASS. Recommendation: after separate approval,
normalize these map keys to strings **before sealing** in a new operational version,
add a mixed-index round-trip test, and preserve historical outputs unchanged. A
small read-only legacy adapter or derived verification sidecar can retain old
integer-key verification. No model inference or timing rerun is needed. The pinned
candidate/experiment source has NOT been edited during this audit.

## 2. Protective metrics (all predictions, including reviewed cells)

Percentages; raw automatic metrics, no user corrections.

| Metric | Validation baseline | Validation ink-ocr | Diagnostic baseline | Diagnostic ink-ocr |
|---|---:|---:|---:|---:|
| Exact boards |1200/1200|1200/1200|657/684|657/684|
| Exact Board Accuracy |100%|100%|96.0526%|96.0526%|
| Cell Accuracy |100%|100%|99.8303%|99.8682%|
| MacroF1, fixed10classes |100%|100%|99.6815%|99.7258%|
| Balanced Accuracy |100%|100%|99.6340%|99.7156%|
| Digit Accuracy |100%|100%|99.5941%|99.6848%|
| Total errors |0|0|94|73|
| Digit→blank |0|0|27|6|
| Blank→digit |0|0|0|0|
| Digit→wrong digit |0|0|67|67|

Fixed/new errors:Validation0/0;diagnostic21/0. Lost/gained exact boards:0/0 in
each cohort. Thus **all prior raw performance is preserved**, every previously
exact case retained, and21 diagnostic false blanks corrected. No change in board
accuracy is claimed: the corrected cells belonged to boards with other errors.
Invalid OCR responses retain baseline with review; they are not coerced into clues.

Validation all six variants200cases each remain zero-error. Diagnostic improvements
are entirely in `board-corner`:84→63 errors; `crop-translation` stays10 errors.
Clean360,blur54,contrast54,shadow54,JPEG54 remain zero-error. This does not establish
robustness to arbitrary distortions or severe conditions outside the fixed protocol.

## 3. Review burden and residual risk

| Quantity | Validation | Diagnostic |
|---|---:|---:|
| Review cells |2|125|
| Review boards |2|28|
| Remaining wrong cells flagged |0/0|71/73 (97.26%)|
| Remaining wrong cells not flagged |0|2|
| Extra warnings on correct cells |2|54|
| Wrong boards with some warning |0|27/27|
| Correct boards with warning |2|1|
| Boards with no warning |1198|656|
| Exact boards with no warning |1198/1198|656/656|
| OCR requested/new/reused |6000/6000/0|3502/3502/0|

Two individually unflagged errors are diagnostic case
`35f57816c9b031fb45b7a0e8df8c2a90a07bf80dddd809c85a0c9d2d8473ccf4`,
index32 (r4c6),2→4; and
`43e88caa8e1a49aace348176d2ba11a1b3ade1bb2facdfbf55244d71ad850f0f`,
index36 (r5c1),5→3. Both boards have other warnings. Therefore asking users to check
only highlighted cells is insufficient; the proposed release requires confirmation
of **all81 cells**, using flags to prioritize review rather than certify other cells.

Raw and selective results must stay separate:656/656 unreviewed diagnostic boards
is selective observed performance, not100% overall accuracy. Real development remains
14/18 exact,1452/1458 correct cells,6 errors,25review cells across10photos; only8/18
are both exact and without review. All13 original baseline-exact photos are retained.

Validation has200 independent puzzle groups, diagnostic60, real only6 with3photos
each. The repeated54 timing measurements do not create54 independent real puzzles.
Per-puzzle paired raw board differences are zero on both protective cohorts; no
board-level superiority or universal equivalence is established. All these datasets
are development/selection evidence; Test/iCoSys remain closed and no final holdout
claim is made. No thresholds were changed after viewing protection.

## 4. Measured live latency and resources

One model construction observation: **5.937612s** (SVM plus EasyOCR construction).
One warmup board:0.259027s. Warmup excluded from54 distributions. Modules/Python
startup before explicit construction are covered by supervisor wall, not this cold
construction measurement. Production should retain loaded models between requests.

| Component | Median ms | P95 ms |
|---|---:|---:|
| B preprocessing |5.072|7.075|
| HOG |43.902|51.542|
| SVM decision |0.400|0.494|
| Pixel evidence and routing |16.633|19.296|
| Selective EasyOCR |65.478|180.348|
| Fusion/conflict/review decisions |0.458|2.812|
| **Total warm OCR board** |**133.448**|**248.870**|

These are measured totals, not sums of component quantiles. Input-array disk load
is separate (Median2.258ms,P952.859ms). No OCR output cache used in live timing.
**Photograph decode/EXIF, Grid Detection, perspective/cell extraction, API/network,
Solver and rendering are NOT included**. There is no newly measured full
photograph-to-solution latency; adding separately measured medians would not establish it.
The real18photos/6puzzles are a small, reused development sample; P95 is descriptive.

| Job | Actual total wall | Peak tree RSS MiB | Peak tree Private MiB | Min free GiB | Max Commit |
|---|---:|---:|---:|---:|---:|
| Protected |475.724s (7m55.7s)|454.39|533.61|4.729|42.28%|
| Live timing |20.218s|420.51|520.05|4.775|41.30%|

Both sessions exit0, no safety stop. Two CPU threads; sampled0.2s worker-tree peaks
exclude the parent and can miss instantaneous peaks. Do not interpret wall time as
measured CPU utilization. Limits2GiB process-tree/2GiB system reserve/Commit<85% held.
Protected outputs36,406,781bytes; timing2,211,275bytes including resource session.
Only logged warning type is CPU-only pin_memory unavailability; this is informational,
with no observed numeric effect. No dependency change is warranted.

## 5. Recommended acceptance boundary and exact operational candidate

**Scientific protection passed. Recommend accepting ink-ocr as the recognition
architecture for a reviewable system**, conditional on owner approval and resolving
the small serialization/reload issue before freezing the final operational code.
No threshold/model/Detector update or additional experiment is needed for this decision.
It is not evidence for a fully autonomous error-free recognizer.

Retain the exact candidate at
`artifacts/ink-ocr-candidate-v1/candidate.json`, SHA256
`d4779cc214c9f79bf347b53f248334e397d8050af3954d7a16e3a7c82ddc767f`.
Do not edit its `candidate_not_final` field or rewrite executed evidence. After
approval, create a separate operational configuration referencing this candidate
and corrected serialization implementation; preserve the experiment identity.

* Fixed SVM256,C1,900-feature HOG, B preprocessing. SVM SHA256
  `90df9a6eb3b65c1a057df961e4a7706f655f35657f6940d528c748a2efc9464b`.
* Englishg2 EasyOCR1.7.2 CPU/raw-A gray42; weight SHA256
  `e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8`.
* Crop-v2,4px/42x42, original geometry contract and Detector unchanged.
* P95 linear proxy drop30, central `[3:39]`, area>=3; no centering/resizing.
* Three-route union: blank-with-ink, five lowest nonblank top-two gaps (row-major
  ties), Sudoku conflicts. No absolute confidence threshold or score mixing.
* Valid single1–9 OCR can replace only ink-supported predicted blank; row-major,
  reject new conflicts. Invalid/multidigit/unresolved disagreement requests review;
  remaining conflicts request review. Nonblank labels never automatically replaced.
* Raw/calibrated distinction unchanged. Confirm all81 cells before solve; preserve
  baseline and every machine/user-derived state separately.

## 6. Stage7 proposal delta (not implemented)

Build on `stage-7-implementation-proposal.md`, adapting its original SVM-only adapter
to this approved-for-consideration ink-ocr candidate. Preserve the existing Next.js
frontend; its path/API expectations are still required before integration. No redesign.

1. **Recognition adapter**: existing Detector→crop-v2→SVM-B→selective raw-A OCR→fusion.
   Reference coordinates/labels never enter inference. Return Detector statuses
   success/uncertain/ambiguous/failure; insufficient geometry cannot create a zero grid.
   Keep SVM baseline grid and machine cascade grid, replaced-cell provenance, all
   margins/OCR text/rejection reasons and review flags. Warm-load model resources.
2. **Review and validation**: editable81 cells/crop previews, highlight flags but
   require confirmation of all cells. Separate raw recognition, user-confirmed grid
   and server-derived edits. Validate9x9 integer0..9, reject bool/floats/unknowns;
   highlight all duplicate row/column/box clues and block solving until resolved.
   A valid/uniquely solvable grid is not proof of correct OCR. No solver-based OCR repair.
3. **Existing MRV wrapper**: reuse `profile_sudoku.count_solutions` capped at2.
   Add a bounded wrapper under separately approved operational budgets; distinguish
   invalid clues, no solution, unique, multiple and timeout. A timeout is not a
   no-solution proof. Never expose the first of multiple solutions as a unique answer.
4. **Rendering**: user-confirmed nonzero givens black; only uniquely solved additions
   green. Keep raw photograph untouched, use inverse geometry for optional additions.
   Machine recognition and manually corrected success remain distinct in evaluation.
5. **API adapter**: proposed `POST /api/v1/sudoku/recognize` accepts image only;
   returns immutable recognition_id, candidate/model/config hashes, display geometry,
   SVM/cascade grids,81 cell records, review flags and named timing scopes.
   Proposed `POST /api/v1/sudoku/solve` takes recognition_id, confirmed9x9 grid and
   user_confirmed; return explicit outcome, verified solution only when unique,
   derived given/filled masks and semantic black/green roles. Map these semantics
   to the existing frontend through a thin adapter after inspecting its actual calls.
6. **Acceptance**: lightweight tests for schema/round-trip hashing, review gating,
   no guess coercion, conflicting/unsatisfiable/unique/multiple/timeout puzzles,
   clue preservation, colors, immutable provenance and error states. End-to-end
   development smoke tests only after authorization. Freeze system before any
   separately authorized finalTest evaluation; no tuning on that result.

Priority with18–19Azar buffer: narrow hash fix and operational config; backend
recognition/review/MRV adapter; existing frontend integration; then failure handling,
regression/demo/docs. No new training, geometric refinement or research campaign.
Await owner approval for operational freeze, limited fix and Stage7 implementation.

## Audit limits and unchanged artifacts

The saved-output audit took55.076s;11442 new output JSON files were individually
hashed and verified, plus candidate/source pins. One audit helper initially needed
Windows path normalization; another exposed the real serialization defect, which
was then diagnosed without altering the writer or saved data. No experiment was rerun.
The audit reconstructs pixels/decisions from saved sources and arithmetic; it does
not re-infer OCR to claim bitwise model replay. Original Pilot, frozen datasets,
models, checkpoints, main/tag, backup, Detector and frontend remain unchanged.
No new tests/experiments, training, finalTest access, staging, commit or push.
