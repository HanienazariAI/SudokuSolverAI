"""Select and split a reproducible 2,000-puzzle manifest from the verified CSV."""

from __future__ import annotations

import csv
import hashlib
import heapq
import sys
from collections import Counter, defaultdict
from pathlib import Path

from profile_sudoku import clues_match, puzzle_constraints_valid, sha256_file, sudoku_solution_valid


SEED = 20261104
EXPECTED_SOURCE_SHA256 = "5a77d5392c19c783db68961e000c17fda246f1e362655dc9675f3e7cd4f57bd6"
EXPECTED_SOURCE_RECORDS = 1_000_000
SAMPLE_SIZE = 2_000
SPLIT_ORDER = ("train", "validation", "test")
SPLIT_TARGETS = {"train": 1_600, "validation": 200, "test": 200}
EXPECTED_SELECTION_QUOTAS = {
    29: 0,
    30: 1,
    31: 16,
    32: 122,
    33: 528,
    34: 910,
    35: 398,
    36: 25,
    37: 0,
}

# Exact 80/10/10 apportionment by clue count. Tie remainders are assigned
# deterministically so the column totals are exactly 1,600 / 200 / 200.
SPLIT_QUOTAS = {
    29: {"train": 0, "validation": 0, "test": 0},
    30: {"train": 1, "validation": 0, "test": 0},
    31: {"train": 13, "validation": 1, "test": 2},
    32: {"train": 98, "validation": 12, "test": 12},
    33: {"train": 422, "validation": 53, "test": 53},
    34: {"train": 728, "validation": 91, "test": 91},
    35: {"train": 318, "validation": 40, "test": 40},
    36: {"train": 20, "validation": 3, "test": 2},
    37: {"train": 0, "validation": 0, "test": 0},
}

MANIFEST_FIELDS = [
    "puzzle_id",
    "puzzle",
    "solution",
    "clue_count",
    "split",
    "seed",
    "selection_rank_sha256",
    "split_rank_sha256",
]


def largest_remainder_quotas(counts: Counter[int], sample_size: int) -> dict[int, int]:
    population = sum(counts.values())
    if population == 0 or sample_size > population:
        raise ValueError("Invalid population or sample size.")
    quotas: dict[int, int] = {}
    remainders: list[tuple[int, int]] = []
    assigned = 0
    for stratum in sorted(counts):
        numerator = counts[stratum] * sample_size
        quota, remainder = divmod(numerator, population)
        quotas[stratum] = quota
        assigned += quota
        remainders.append((remainder, stratum))
    for _, stratum in sorted(remainders, key=lambda item: (-item[0], item[1]))[: sample_size - assigned]:
        quotas[stratum] += 1
    if sum(quotas.values()) != sample_size:
        raise AssertionError("Largest-remainder quotas do not sum to the requested sample size.")
    return quotas


def selection_rank(puzzle: str) -> str:
    material = f"iWISE-C11|selection|seed={SEED}|{puzzle}".encode("ascii")
    return hashlib.sha256(material).hexdigest()


def split_rank(puzzle: str) -> str:
    material = f"iWISE-C11|split|seed={SEED}|{puzzle}".encode("ascii")
    return hashlib.sha256(material).hexdigest()


def scan_source(csv_path: Path) -> tuple[Counter[int], int]:
    clue_counts: Counter[int] = Counter()
    records = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header != ["quizzes", "solutions"]:
            raise ValueError(f"Unexpected CSV header: {header!r}")
        for row_number, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Record {row_number} has {len(row)} fields; expected exactly two.")
            puzzle, solution = row
            if len(puzzle) != 81 or any(ch not in "0123456789" for ch in puzzle):
                raise ValueError(f"Malformed puzzle at CSV record {row_number}.")
            if len(solution) != 81 or any(ch not in "123456789" for ch in solution):
                raise ValueError(f"Malformed solution at CSV record {row_number}.")
            clues = 81 - puzzle.count("0")
            clue_counts[clues] += 1
            records += 1
    return clue_counts, records


def max_heap_entry(puzzle: str, solution: str) -> tuple[int, bytes, str, str, str, str]:
    rank = selection_rank(puzzle)
    puzzle_id = hashlib.sha256(puzzle.encode("ascii")).hexdigest()
    reverse_id = bytes(255 - byte for byte in puzzle_id.encode("ascii"))
    return (-int(rank, 16), reverse_id, puzzle_id, puzzle, solution, rank)


def keep_lowest_ranked(
    csv_path: Path, quotas: dict[int, int]
) -> dict[int, list[dict[str, str | int]]]:
    heaps: dict[int, list[tuple[int, bytes, str, str, str, str]]] = {
        clue_count: [] for clue_count in quotas
    }
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["quizzes", "solutions"]:
            raise ValueError("CSV header changed between passes.")
        for row_number, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"Record {row_number} has {len(row)} fields on selection pass.")
            puzzle, solution = row
            clue_count = 81 - puzzle.count("0")
            quota = quotas.get(clue_count, 0)
            if quota == 0:
                continue
            heap = heaps[clue_count]
            entry = max_heap_entry(puzzle, solution)
            score = -entry[0]
            if len(heap) < quota:
                heapq.heappush(heap, entry)
            else:
                worst_score = -heap[0][0]
                worst_id = heap[0][2]
                if (score, entry[2]) < (worst_score, worst_id):
                    heapq.heapreplace(heap, entry)

    selected: dict[int, list[dict[str, str | int]]] = defaultdict(list)
    for clue_count, heap in heaps.items():
        rows = [
            {
                "puzzle_id": entry[2],
                "puzzle": entry[3],
                "solution": entry[4],
                "clue_count": clue_count,
                "selection_rank_sha256": entry[5],
            }
            for entry in heap
        ]
        rows.sort(key=lambda item: (str(item["selection_rank_sha256"]), str(item["puzzle_id"])))
        if len(rows) != quotas[clue_count]:
            raise AssertionError(f"Selected {len(rows)} puzzles from stratum {clue_count}; expected {quotas[clue_count]}.")
        selected[clue_count] = rows
    return selected


def assign_splits(selected: dict[int, list[dict[str, str | int]]]) -> None:
    for clue_count, rows in selected.items():
        split_quotas = SPLIT_QUOTAS[clue_count]
        if sum(split_quotas.values()) != len(rows):
            raise AssertionError(f"Split quotas do not match selected stratum {clue_count}.")
        ranked = sorted(rows, key=lambda row: (split_rank(str(row["puzzle"])), str(row["puzzle_id"])))
        cursor = 0
        for split in SPLIT_ORDER:
            end = cursor + split_quotas[split]
            for row in ranked[cursor:end]:
                row["split"] = split
                row["split_rank_sha256"] = split_rank(str(row["puzzle"]))
            cursor = end
        if cursor != len(ranked):
            raise AssertionError(f"Not all selected puzzles in stratum {clue_count} received a split.")


def validate_and_count(
    selected: dict[int, list[dict[str, str | int]]]
) -> tuple[Counter[int], dict[str, Counter[int]], dict[int, dict[str, int]]]:
    rows = [row for clue_count in sorted(selected) for row in selected[clue_count]]
    ids = [str(row["puzzle_id"]) for row in rows]
    puzzles = [str(row["puzzle"]) for row in rows]
    if len(rows) != SAMPLE_SIZE:
        raise AssertionError(f"Manifest has {len(rows)} puzzles; expected {SAMPLE_SIZE}.")
    if len(set(ids)) != SAMPLE_SIZE or len(set(puzzles)) != SAMPLE_SIZE:
        raise AssertionError("Selected puzzle IDs or puzzle strings are not unique.")

    split_ids = {split: set() for split in SPLIT_ORDER}
    split_counts: Counter[str] = Counter()
    cell_counts: Counter[int] = Counter()
    cells_by_split = {split: Counter() for split in SPLIT_ORDER}
    clue_by_split: dict[int, Counter[str]] = {clue_count: Counter() for clue_count in selected}

    for row in rows:
        puzzle = str(row["puzzle"])
        solution = str(row["solution"])
        puzzle_id = str(row["puzzle_id"])
        clue_count = int(row["clue_count"])
        split = str(row["split"])
        if hashlib.sha256(puzzle.encode("ascii")).hexdigest() != puzzle_id:
            raise AssertionError("Puzzle ID does not match its puzzle string.")
        if 81 - puzzle.count("0") != clue_count:
            raise AssertionError("Recorded clue count does not match puzzle string.")
        if not puzzle_constraints_valid(puzzle):
            raise AssertionError(f"Puzzle {puzzle_id} has conflicting givens.")
        if not sudoku_solution_valid(solution) or not clues_match(puzzle, solution):
            raise AssertionError(f"Puzzle/solution pair {puzzle_id} failed Stage 1 validation checks.")
        if split not in SPLIT_ORDER:
            raise AssertionError(f"Unknown split: {split}")
        split_ids[split].add(puzzle_id)
        split_counts[split] += 1
        clue_by_split[clue_count][split] += 1
        for character in puzzle:
            label = int(character)
            cell_counts[label] += 1
            cells_by_split[split][label] += 1

    if any(split_ids[left] & split_ids[right] for index, left in enumerate(SPLIT_ORDER) for right in SPLIT_ORDER[index + 1 :]):
        raise AssertionError("Puzzle IDs overlap between splits.")
    if dict(split_counts) != SPLIT_TARGETS:
        raise AssertionError(f"Split totals differ from approved targets: {dict(split_counts)}")
    if sum(cell_counts.values()) != SAMPLE_SIZE * 81:
        raise AssertionError("Cell-class counts do not sum to 2,000 × 81.")
    for clue_count, rows_in_stratum in selected.items():
        expected = SPLIT_QUOTAS[clue_count]
        actual = {split: clue_by_split[clue_count][split] for split in SPLIT_ORDER}
        if actual != expected:
            raise AssertionError(f"Stratum {clue_count} split counts {actual} != {expected}.")
    return cell_counts, cells_by_split, {clue: dict(counter) for clue, counter in clue_by_split.items()}


def write_manifest(path: Path, selected: dict[int, list[dict[str, str | int]]]) -> str:
    rows = [row for clue_count in sorted(selected) for row in selected[clue_count]]
    split_order = {split: index for index, split in enumerate(SPLIT_ORDER)}
    rows.sort(
        key=lambda row: (
            int(row["clue_count"]),
            split_order[str(row["split"])],
            str(row["selection_rank_sha256"]),
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "seed": SEED})
    return sha256_file(path)


def write_report(
    path: Path,
    source_path: Path,
    source_sha: str,
    source_counts: Counter[int],
    quotas: dict[int, int],
    cell_counts: Counter[int],
    cells_by_split: dict[str, Counter[int]],
    manifest_path: Path,
    manifest_sha: str,
) -> None:
    total_cells = SAMPLE_SIZE * 81
    lines = [
        "# Reproducible 2,000-puzzle selection and split",
        "",
        "## Method",
        "",
        f"- Source: `data/raw/{source_path.name}`; SHA-256 `{source_sha}`.",
        f"- Sample size: {SAMPLE_SIZE:,}; seed: `{SEED}`.",
        "- Quotas: largest remainder using the verified full-dataset clue-count frequencies.",
        "- Within each clue-count group: ascending SHA-256 rank of `iWISE-C11|selection|seed=20261104|<puzzle>`.",
        "- Split assignment: ascending SHA-256 rank of `iWISE-C11|split|seed=20261104|<puzzle>` within each clue-count group, then the fixed quotas below.",
        "- Split targets: train 1,600; validation 200; test 200. Assignment is made per base puzzle before any rendering.",
        "",
        "## Exact selection quotas",
        "",
        "| Clues | Source puzzles | Source share | Selected |",
        "|---:|---:|---:|---:|",
    ]
    source_total = sum(source_counts.values())
    for clue_count in sorted(source_counts):
        lines.append(
            f"| {clue_count} | {source_counts[clue_count]:,} | "
            f"{100 * source_counts[clue_count] / source_total:.4f}% | {quotas[clue_count]:,} |"
        )
    lines.extend(
        [
            f"| **Total** | **{source_total:,}** | **100.0000%** | **{sum(quotas.values()):,}** |",
            "",
            "## Split distribution by clue count",
            "",
            "| Clues | Train | Validation | Test | Total |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for clue_count in sorted(quotas):
        split_quota = SPLIT_QUOTAS[clue_count]
        lines.append(
            f"| {clue_count} | {split_quota['train']:,} | {split_quota['validation']:,} | "
            f"{split_quota['test']:,} | {quotas[clue_count]:,} |"
        )
    lines.append(
        f"| **Total** | **{SPLIT_TARGETS['train']:,}** | **{SPLIT_TARGETS['validation']:,}** | **{SPLIT_TARGETS['test']:,}** | **{SAMPLE_SIZE:,}** |"
    )
    lines.extend(
        [
            "",
            "The split quotas use integer apportionment close to 80/10/10 in each stratum, with tie choices fixed to make the overall totals exact. Small strata necessarily have larger percentage deviations.",
            "",
            "## Cell-class distribution across selected base puzzles",
            "",
            f"There are {total_cells:,} labeled cells across the 2,000 selected puzzles. Five rendered views would multiply these counts by five without changing the percentages; rendering has not been performed.",
            "",
            "| Class | Train count | Train % | Validation count | Validation % | Test count | Test % | Total count | Total % |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    split_sizes = {"train": 1_600 * 81, "validation": 200 * 81, "test": 200 * 81}
    for label in range(10):
        train_n = cells_by_split["train"][label]
        validation_n = cells_by_split["validation"][label]
        test_n = cells_by_split["test"][label]
        lines.append(
            f"| {'Blank (0)' if label == 0 else label} | {train_n:,} | {100*train_n/split_sizes['train']:.4f}% | "
            f"{validation_n:,} | {100*validation_n/split_sizes['validation']:.4f}% | "
            f"{test_n:,} | {100*test_n/split_sizes['test']:.4f}% | "
            f"{cell_counts[label]:,} | {100*cell_counts[label]/total_cells:.4f}% |"
        )
    blank_share = 100 * cell_counts[0] / total_cells
    lines.extend(
        [
            "",
            f"Blank cells are {blank_share:.4f}% of selected base cells. This is a measured label frequency, not a correction for class imbalance. Any class weights used for training must be calculated from Train cells only; Validation and Test are reserved for evaluation.",
            "",
            "## Manifest and validation",
            "",
            f"- Manifest: `{manifest_path.as_posix()}`",
            f"- Manifest SHA-256: `{manifest_sha}`",
            f"- Rows: {SAMPLE_SIZE:,}; selected IDs unique: **yes**; puzzle strings unique: **yes**.",
            f"- Split counts: train {SPLIT_TARGETS['train']:,}, validation {SPLIT_TARGETS['validation']:,}, test {SPLIT_TARGETS['test']:,}.",
            "- Split ID sets are pairwise disjoint; each manifest row has one split assigned at the base-puzzle level.",
            "- Each selected puzzle and solution passed the existing Sudoku validity and clue-match checks.",
            "- The original CSV was read only. No images have been generated.",
            "",
            "The manifest contains `puzzle_id`, puzzle and solution strings, clue count, split, seed, and the deterministic selection/split hash ranks. The compact manifest is tracked at `metadata/manifests/`; the 1-million-row source CSV and temporary working data remain excluded from Git.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    csv_path = project_root / "data" / "raw" / "sudoku.csv"
    manifest_path = project_root / "metadata" / "manifests" / "sudoku-2000-selection.csv"
    report_path = project_root / "docs" / "sudoku-2000-selection.md"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {csv_path}")
    source_sha_before = sha256_file(csv_path)
    if source_sha_before != EXPECTED_SOURCE_SHA256:
        raise ValueError("CSV checksum differs from the Stage 1 verified source; selection stopped.")

    source_counts, source_records = scan_source(csv_path)
    if source_records != EXPECTED_SOURCE_RECORDS:
        raise ValueError(f"Expected {EXPECTED_SOURCE_RECORDS:,} records, found {source_records:,}.")
    quotas = largest_remainder_quotas(source_counts, SAMPLE_SIZE)
    if quotas != EXPECTED_SELECTION_QUOTAS:
        raise ValueError(f"Computed quotas differ from the approved source profile: {quotas}")
    print(f"Source verified; computed largest-remainder quotas: {quotas}", flush=True)

    selected = keep_lowest_ranked(csv_path, quotas)
    assign_splits(selected)
    cell_counts, cells_by_split, split_counts = validate_and_count(selected)
    manifest_sha = write_manifest(manifest_path, selected)
    source_sha_after = sha256_file(csv_path)
    if source_sha_after != source_sha_before:
        raise AssertionError("Source CSV checksum changed during selection.")
    write_report(
        path=report_path,
        source_path=csv_path,
        source_sha=source_sha_before,
        source_counts=source_counts,
        quotas=quotas,
        cell_counts=cell_counts,
        cells_by_split=cells_by_split,
        manifest_path=manifest_path.relative_to(project_root),
        manifest_sha=manifest_sha,
    )
    print(f"Manifest saved: {manifest_path}", flush=True)
    print(f"Report saved: {report_path}", flush=True)
    print(f"Cell-class counts (0-9): {dict(sorted(cell_counts.items()))}", flush=True)
    print(f"Manifest SHA-256: {manifest_sha}", flush=True)
    print(f"Source unchanged: {source_sha_after == source_sha_before}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Selection failed: {error}", file=sys.stderr)
        raise
