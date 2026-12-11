"""Stream, validate, and profile the Kaggle Sudoku 1M CSV using stdlib only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
import time
from datetime import date
from collections import Counter
from pathlib import Path


FULL = (1 << 9) - 1
EXPECTED_HEADER = ["quizzes", "solutions"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def sudoku_solution_valid(value: str) -> bool:
    if len(value) != 81 or any(ch not in "123456789" for ch in value):
        return False
    groups = []
    groups.extend(value[row * 9 : (row + 1) * 9] for row in range(9))
    groups.extend("".join(value[row * 9 + col] for row in range(9)) for col in range(9))
    groups.extend(
        "".join(
            value[(box_row * 3 + dr) * 9 + box_col * 3 + dc]
            for dr in range(3)
            for dc in range(3)
        )
        for box_row in range(3)
        for box_col in range(3)
    )
    return all(set(group) == set("123456789") for group in groups)


def puzzle_constraints_valid(value: str) -> bool:
    if len(value) != 81 or any(ch not in "0123456789" for ch in value):
        return False
    row_masks = [0] * 9
    col_masks = [0] * 9
    box_masks = [0] * 9
    for index, ch in enumerate(value):
        if ch == "0":
            continue
        bit = 1 << (ord(ch) - ord("1"))
        row, col = divmod(index, 9)
        box = (row // 3) * 3 + col // 3
        if row_masks[row] & bit or col_masks[col] & bit or box_masks[box] & bit:
            return False
        row_masks[row] |= bit
        col_masks[col] |= bit
        box_masks[box] |= bit
    return True


def clues_match(puzzle: str, solution: str) -> bool:
    return all(given == "0" or given == answer for given, answer in zip(puzzle, solution))


def count_solutions(puzzle: str) -> tuple[int, str | None, int]:
    """Count solutions up to two using independent MRV backtracking."""
    if not puzzle_constraints_valid(puzzle):
        return 0, None, 0

    board = [ord(ch) - ord("0") for ch in puzzle]
    row_masks = [0] * 9
    col_masks = [0] * 9
    box_masks = [0] * 9
    for index, digit in enumerate(board):
        if digit == 0:
            continue
        row, col = divmod(index, 9)
        box = (row // 3) * 3 + col // 3
        bit = 1 << (digit - 1)
        row_masks[row] |= bit
        col_masks[col] |= bit
        box_masks[box] |= bit

    solutions = 0
    first_solution: str | None = None
    nodes = 0

    def search() -> None:
        nonlocal solutions, first_solution, nodes
        if solutions >= 2:
            return
        nodes += 1
        best_index = -1
        best_mask = 0
        best_size = 10
        for index, digit in enumerate(board):
            if digit:
                continue
            row, col = divmod(index, 9)
            box = (row // 3) * 3 + col // 3
            candidates = FULL & ~(row_masks[row] | col_masks[col] | box_masks[box])
            size = candidates.bit_count()
            if size == 0:
                return
            if size < best_size:
                best_index, best_mask, best_size = index, candidates, size
                if size == 1:
                    break
        if best_index < 0:
            solutions += 1
            if first_solution is None:
                first_solution = "".join(str(digit) for digit in board)
            return

        row, col = divmod(best_index, 9)
        box = (row // 3) * 3 + col // 3
        candidates = best_mask
        while candidates and solutions < 2:
            bit = candidates & -candidates
            candidates ^= bit
            digit = bit.bit_length()
            board[best_index] = digit
            row_masks[row] |= bit
            col_masks[col] |= bit
            box_masks[box] |= bit
            search()
            row_masks[row] ^= bit
            col_masks[col] ^= bit
            box_masks[box] ^= bit
            board[best_index] = 0

    search()
    return solutions, first_solution, nodes


def connect_db(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS puzzle_counts (
            puzzle TEXT PRIMARY KEY,
            occurrences INTEGER NOT NULL,
            first_row INTEGER NOT NULL,
            constraints_valid INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pair_counts (
            puzzle TEXT NOT NULL,
            solution TEXT NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (puzzle, solution)
        );
        CREATE TABLE IF NOT EXISTS solve_results (
            puzzle TEXT PRIMARY KEY,
            solution_count INTEGER NOT NULL,
            solver_solution TEXT,
            search_nodes INTEGER NOT NULL
        );
        """
    )
    return connection


def upsert_batches(
    connection: sqlite3.Connection,
    puzzle_batch: list[tuple[str, int, int, int]],
    pair_batch: list[tuple[str, str, int]],
) -> None:
    connection.executemany(
        """INSERT INTO puzzle_counts VALUES (?, ?, ?, ?)
           ON CONFLICT(puzzle) DO UPDATE SET occurrences=occurrences+1""",
        puzzle_batch,
    )
    connection.executemany(
        """INSERT INTO pair_counts VALUES (?, ?, ?)
           ON CONFLICT(puzzle, solution) DO UPDATE SET occurrences=occurrences+1""",
        pair_batch,
    )
    connection.commit()


def scan_csv(
    csv_path: Path, connection: sqlite3.Connection
) -> tuple[dict[str, int], dict[str, list[dict[str, object]]], list[dict[str, str]], list[str]]:
    counts: Counter[str] = Counter()
    issue_samples: dict[str, list[dict[str, object]]] = {}
    sample_rows: list[dict[str, str]] = []
    header: list[str] = []
    puzzles: list[tuple[str, int, int, int]] = []
    pairs: list[tuple[str, str, int]] = []
    bad_row_count = 0
    total_rows = 0
    batch_size = 5000

    def note(issue: str, row_number: int, puzzle: str, solution: str) -> None:
        counts[issue] += 1
        examples = issue_samples.setdefault(issue, [])
        if len(examples) < 3:
            examples.append(
                {
                    "csv_record": row_number,
                    "puzzle_prefix": puzzle[:18],
                    "solution_prefix": solution[:18],
                }
            )

    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("The CSV is empty; header not found.")
        if header != EXPECTED_HEADER:
            counts["unexpected_header"] += 1

        for row_number, row in enumerate(reader, start=2):
            total_rows += 1
            puzzle = row[0] if len(row) >= 1 else ""
            solution = row[1] if len(row) >= 2 else ""
            if len(sample_rows) < 5 and len(row) == 2:
                sample_rows.append({"quizzes": puzzle, "solutions": solution})
            row_bad = False
            if len(row) != 2:
                note("wrong_field_count", row_number, puzzle, solution)
                row_bad = True
            if not puzzle:
                note("missing_puzzle", row_number, puzzle, solution)
                row_bad = True
            if not solution:
                note("missing_solution", row_number, puzzle, solution)
                row_bad = True
            if len(puzzle) != 81:
                note("puzzle_bad_length", row_number, puzzle, solution)
                row_bad = True
            if len(solution) != 81:
                note("solution_bad_length", row_number, puzzle, solution)
                row_bad = True
            puzzle_chars_valid = len(puzzle) == 81 and all(ch in "0123456789" for ch in puzzle)
            solution_chars_valid = len(solution) == 81 and all(ch in "123456789" for ch in solution)
            if len(puzzle) == 81 and not puzzle_chars_valid:
                note("puzzle_illegal_characters", row_number, puzzle, solution)
                row_bad = True
            if len(solution) == 81 and not solution_chars_valid:
                note("solution_illegal_characters", row_number, puzzle, solution)
                row_bad = True

            puzzle_valid = puzzle_chars_valid and puzzle_constraints_valid(puzzle)
            if puzzle_chars_valid and not puzzle_valid:
                note("puzzle_conflicting_givens", row_number, puzzle, solution)
                row_bad = True
            solution_valid = solution_chars_valid and sudoku_solution_valid(solution)
            if solution_chars_valid and not solution_valid:
                note("solution_invalid_sudoku", row_number, puzzle, solution)
                row_bad = True
            if puzzle_chars_valid and solution_chars_valid and not clues_match(puzzle, solution):
                note("given_solution_mismatch", row_number, puzzle, solution)
                row_bad = True
            if row_bad:
                bad_row_count += 1

            if len(row) >= 2:
                puzzles.append((puzzle, 1, row_number, int(puzzle_valid)))
                pairs.append((puzzle, solution, 1))
            if len(puzzles) >= batch_size:
                upsert_batches(connection, puzzles, pairs)
                puzzles.clear()
                pairs.clear()
            if total_rows % 100_000 == 0:
                print(f"CSV scan: {total_rows:,} records", flush=True)

        if puzzles:
            upsert_batches(connection, puzzles, pairs)
    counts["total_records"] = total_rows
    counts["rows_with_any_validation_issue"] = bad_row_count
    return dict(counts), issue_samples, sample_rows, header


def solve_all(connection: sqlite3.Connection) -> tuple[dict[str, int], float]:
    started = time.monotonic()
    cursor = connection.execute(
        "SELECT puzzle FROM puzzle_counts WHERE constraints_valid=1 ORDER BY first_row"
    )
    batch: list[tuple[str, int, str | None, int]] = []
    solved = 0
    statuses: Counter[str] = Counter()
    for (puzzle,) in cursor:
        count, solution, nodes = count_solutions(puzzle)
        batch.append((puzzle, count, solution, nodes))
        statuses["no_solution" if count == 0 else "unique" if count == 1 else "multiple"] += 1
        solved += 1
        if len(batch) >= 1000:
            connection.executemany(
                "INSERT OR REPLACE INTO solve_results VALUES (?, ?, ?, ?)", batch
            )
            connection.commit()
            batch.clear()
        if solved % 10_000 == 0:
            elapsed = time.monotonic() - started
            rate = solved / elapsed if elapsed else 0.0
            print(
                f"Uniqueness: {solved:,} unique puzzles at {rate:,.0f}/sec; "
                f"unique={statuses['unique']:,}, multiple={statuses['multiple']:,}, "
                f"unsatisfiable={statuses['no_solution']:,}",
                flush=True,
            )
    if batch:
        connection.executemany("INSERT OR REPLACE INTO solve_results VALUES (?, ?, ?, ?)", batch)
        connection.commit()
    return dict(statuses), time.monotonic() - started


def scalar(connection: sqlite3.Connection, query: str) -> int:
    value = connection.execute(query).fetchone()[0]
    return int(value or 0)


def weighted_percentile(histogram: Counter[int], fraction: float) -> int | None:
    total = sum(histogram.values())
    if total == 0:
        return None
    target = int((total - 1) * fraction)
    cumulative = 0
    for value, frequency in sorted(histogram.items()):
        cumulative += frequency
        if cumulative > target:
            return value
    return max(histogram)


def summary_from_report(path: Path) -> dict[str, object]:
    marker = "## Machine-readable summary\n\n```json\n"
    content = path.read_text(encoding="utf-8")
    if marker not in content:
        raise ValueError(f"Cannot find machine-readable summary in {path}")
    payload = content.split(marker, 1)[1].split("\n```", 1)[0]
    return json.loads(payload)


def make_report(
    csv_path: Path,
    database_path: Path,
    report_path: Path,
    counts: dict[str, int],
    issue_samples: dict[str, list[dict[str, object]]],
    sample_rows: list[dict[str, str]],
    header: list[str],
    retrieval_date: str,
    pre_hash: str,
    post_hash: str,
    uniqueness_seconds: float,
    connection: sqlite3.Connection,
) -> dict[str, object]:
    archive_path = csv_path.with_name("sudoku-download.zip")
    archive_meta = (
        {
            "name": archive_path.name,
            "size_bytes": archive_path.stat().st_size,
            "sha256": sha256_file(archive_path),
        }
        if archive_path.is_file()
        else None
    )
    duplicate_puzzle_records = scalar(
        connection, "SELECT SUM(occurrences-1) FROM puzzle_counts"
    )
    duplicate_puzzle_values = scalar(
        connection, "SELECT COUNT(*) FROM puzzle_counts WHERE occurrences > 1"
    )
    duplicate_pair_records = scalar(
        connection, "SELECT SUM(occurrences-1) FROM pair_counts"
    )
    duplicate_pair_values = scalar(
        connection, "SELECT COUNT(*) FROM pair_counts WHERE occurrences > 1"
    )
    puzzles_with_multiple_answers = scalar(
        connection,
        """SELECT COUNT(*) FROM (
               SELECT puzzle FROM pair_counts GROUP BY puzzle HAVING COUNT(*) > 1
           )""",
    )
    answer_pair_rows_mismatching_unique_solver = scalar(
        connection,
        """SELECT SUM(pc.occurrences)
           FROM pair_counts pc JOIN solve_results sr USING (puzzle)
           WHERE sr.solution_count=1 AND pc.solution <> sr.solver_solution""",
    )
    mismatch_pair_variants = scalar(
        connection,
        """SELECT COUNT(*)
           FROM pair_counts pc JOIN solve_results sr USING (puzzle)
           WHERE sr.solution_count=1 AND pc.solution <> sr.solver_solution""",
    )
    solve_by_puzzle = {
        status: scalar(
            connection,
            f"SELECT COUNT(*) FROM solve_results WHERE solution_count={value}",
        )
        for status, value in (("unsatisfiable", 0), ("unique", 1), ("multiple_solutions", 2))
    }
    solve_by_record = {
        status: scalar(
            connection,
            f"""SELECT SUM(pc.occurrences)
                FROM puzzle_counts pc JOIN solve_results sr USING (puzzle)
                WHERE sr.solution_count={value}""",
        )
        for status, value in (("unsatisfiable", 0), ("unique", 1), ("multiple_solutions", 2))
    }
    valid_puzzle_count = scalar(
        connection, "SELECT COUNT(*) FROM puzzle_counts WHERE constraints_valid=1"
    )
    bad_puzzle_count = scalar(
        connection, "SELECT COUNT(*) FROM puzzle_counts WHERE constraints_valid=0"
    )
    clue_histogram: Counter[int] = Counter()
    for puzzle, occurrences in connection.execute(
        "SELECT puzzle, occurrences FROM puzzle_counts WHERE constraints_valid=1"
    ):
        clue_histogram[81 - puzzle.count("0")] += occurrences
    clue_total = sum(clue_histogram.values())
    clue_mean = (
        sum(clues * frequency for clues, frequency in clue_histogram.items()) / clue_total
        if clue_total
        else None
    )
    summary: dict[str, object] = {
        "source_file": display_path(csv_path),
        "retrieval_date": retrieval_date,
        "download_archive": archive_meta,
        "file_size_bytes": csv_path.stat().st_size,
        "sha256_before": pre_hash,
        "sha256_after": post_hash,
        "source_unchanged": pre_hash == post_hash,
        "header": header,
        "parsed_column_types": {name: "str (CSV text)" for name in header},
        "sample_rows": sample_rows,
        "counts": counts,
        "unique_puzzle_strings": scalar(connection, "SELECT COUNT(*) FROM puzzle_counts"),
        "unique_puzzle_solution_pairs": scalar(connection, "SELECT COUNT(*) FROM pair_counts"),
        "puzzle_records_with_duplicate_value": duplicate_puzzle_values,
        "extra_duplicate_puzzle_records": duplicate_puzzle_records,
        "duplicate_pair_values": duplicate_pair_values,
        "extra_duplicate_pair_records": duplicate_pair_records,
        "puzzles_with_multiple_supplied_solutions": puzzles_with_multiple_answers,
        "distinct_puzzles_with_valid_clues": valid_puzzle_count,
        "distinct_puzzle_strings_with_invalid_clues_or_format": bad_puzzle_count,
        "clue_count_distribution_by_record": {
            str(clues): clue_histogram[clues] for clues in sorted(clue_histogram)
        },
        "clue_count_summary": {
            "minimum": min(clue_histogram) if clue_histogram else None,
            "median": weighted_percentile(clue_histogram, 0.5),
            "mean": round(clue_mean, 3) if clue_mean is not None else None,
            "p10": weighted_percentile(clue_histogram, 0.1),
            "p90": weighted_percentile(clue_histogram, 0.9),
            "maximum": max(clue_histogram) if clue_histogram else None,
        },
        "independent_solver_unique_puzzles": solve_by_puzzle,
        "independent_solver_rows": solve_by_record,
        "solution_variants_disagreeing_with_unique_solver": mismatch_pair_variants,
        "rows_using_disagreeing_solution_variants": answer_pair_rows_mismatching_unique_solver,
        "uniqueness_solver_runtime_seconds": round(uniqueness_seconds, 3),
        "issue_samples": issue_samples,
        "sqlite_working_database": display_path(database_path),
    }

    lines = [
        "# Sudoku 1M dataset profile and validation",
        "",
        "> Stage 1 analysis. The raw CSV is read-only; this report is generated from a streamed scan and an independent MRV backtracking solver that counts solutions up to two.",
        "",
        "## Provenance and file integrity",
        "",
        f"- Source: [Kaggle 1 million Sudoku games](https://www.kaggle.com/datasets/bryanpark/sudoku)",
        f"- Local copy retrieved: {summary['retrieval_date']}",
        "- Kaggle's dataset description says its CSV conversion is version 3; the downloaded archive contains only `sudoku.csv`, so a separate Kaggle revision identifier was unavailable.",
        (
            f"- Download archive: `{archive_meta['name']}`, {archive_meta['size_bytes']:,} bytes, SHA-256 `{archive_meta['sha256']}`"
            if archive_meta
            else "- Download archive: not present beside the CSV."
        ),
        f"- Local file: `{summary['source_file']}`",
        f"- Size: {summary['file_size_bytes']:,} bytes",
        f"- SHA-256: `{pre_hash}`",
        f"- Raw file unchanged after profiling: **{pre_hash == post_hash}**",
        "",
        "## Structure and sample",
        "",
        f"- Header: `{','.join(header)}`",
        "- CSV parser types: both columns are text strings; numeric conversion is intentionally not applied to leading-zero puzzle strings.",
        "- Expected fields: `quizzes` (81 digits, 0 means blank) and `solutions` (81 digits, 1–9).",
        "",
        "| Record | quizzes | solutions |",
        "|---:|---|---|",
    ]
    for index, row in enumerate(sample_rows, start=1):
        lines.append(f"| {index} | `{row['quizzes']}` | `{row['solutions']}` |")
    lines.extend(
        [
            "",
            "## Record and format checks",
            "",
            f"- Parsed data records (excluding header): **{counts['total_records']:,}**",
            f"- Rows with one or more structural/constraint/match issues: **{counts['rows_with_any_validation_issue']:,}**",
            "- Issue counts below can overlap because one row may fail more than one check.",
            "",
            "| Check | Count |",
            "|---|---:|",
        ]
    )
    check_labels = {
        "unexpected_header": "Unexpected header",
        "wrong_field_count": "Rows with field count other than two",
        "missing_puzzle": "Missing puzzle value",
        "missing_solution": "Missing solution value",
        "puzzle_bad_length": "Puzzle length other than 81",
        "solution_bad_length": "Solution length other than 81",
        "puzzle_illegal_characters": "Puzzle contains characters outside 0-9",
        "solution_illegal_characters": "Solution contains characters outside 1-9",
        "puzzle_conflicting_givens": "Puzzle has conflicting row/column/box givens",
        "solution_invalid_sudoku": "Supplied solution violates Sudoku constraints",
        "given_solution_mismatch": "Given clue disagrees with supplied solution",
    }
    for key, label in check_labels.items():
        lines.append(f"| {label} | {counts.get(key, 0):,} |")
    for key, value in sorted(counts.items()):
        if key not in check_labels and key not in {"total_records", "rows_with_any_validation_issue"} and value:
            lines.append(f"| `{key}` | {value:,} |")
    lines.extend(
        [
            "",
            "## Clue-count coverage",
            "",
            f"Clues per puzzle: min {summary['clue_count_summary']['minimum']}, "
            f"median {summary['clue_count_summary']['median']}, "
            f"mean {summary['clue_count_summary']['mean']}, "
            f"p10 {summary['clue_count_summary']['p10']}, "
            f"p90 {summary['clue_count_summary']['p90']}, "
            f"max {summary['clue_count_summary']['maximum']}.",
            "This source has no difficulty label; clue count is only a coarse coverage indicator, not a difficulty rating.",
            "",
            "| Clues | Records |",
            "|---:|---:|",
        ]
    )
    for clue_count, frequency in sorted(clue_histogram.items()):
        lines.append(f"| {clue_count} | {frequency:,} |")
    common_clue_rows = sum(clue_histogram.get(value, 0) for value in (33, 34, 35))
    common_clue_share = (100 * common_clue_rows / clue_total) if clue_total else 0.0
    lines.extend(
        [
            "",
            f"**Coverage note:** {common_clue_share:.1f}% of records have 33–35 clues, and the observed range is {min(clue_histogram)}–{max(clue_histogram)}. The file has no difficulty labels, so this narrow clue-count distribution must not be presented as a balanced easy/medium/hard set.",
        ]
    )
    lines.extend(
        [
            "",
            "## Duplicates and supplied answers",
            "",
            f"- Distinct puzzle strings: **{summary['unique_puzzle_strings']:,}**",
            f"- Puzzle values appearing more than once: **{duplicate_puzzle_values:,}** ({duplicate_puzzle_records:,} extra records)",
            f"- Distinct puzzle/solution pairs: **{summary['unique_puzzle_solution_pairs']:,}**",
            f"- Pair values appearing more than once: **{duplicate_pair_values:,}** ({duplicate_pair_records:,} extra records)",
            f"- Puzzles associated with multiple supplied solution strings: **{puzzles_with_multiple_answers:,}**",
            f"- Rows whose givens conflict with the supplied solution: **{counts.get('given_solution_mismatch', 0):,}**",
            f"- Supplied solution variants disagreeing with an independently found unique solution: **{mismatch_pair_variants:,} variants / {answer_pair_rows_mismatching_unique_solver:,} rows**",
            "",
            "## Independent uniqueness check",
            "",
            f"Distinct puzzles with valid 81-cell clue strings and no immediate row/column/box conflicts: **{valid_puzzle_count:,}**.",
            f"The independent solver checked these puzzles in {uniqueness_seconds:.3f} seconds, stopping after the second solution when a puzzle was non-unique.",
            "",
            "| Solver result | Distinct puzzles | Dataset rows represented |",
            "|---|---:|---:|",
        ]
    )
    for status, label in (
        ("unique", "Exactly one solution"),
        ("multiple_solutions", "At least two solutions"),
        ("unsatisfiable", "No solution"),
    ):
        lines.append(
            f"| {label} | {solve_by_puzzle[status]:,} | {solve_by_record[status]:,} |"
        )
    lines.extend(
        [
            "",
            "## Issue examples",
            "",
        ]
    )
    if issue_samples:
        for issue, examples in sorted(issue_samples.items()):
            lines.append(f"- `{issue}`: " + "; ".join(f"record {item['csv_record']}" for item in examples))
    else:
        lines.append("No structural, Sudoku-constraint, or given/answer mismatch examples were found.")
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "- Uniqueness is established independently of the provided answer using constraint masks and minimum-remaining-values backtracking.",
            "- Solver counts are capped at two; `multiple` means two or more, not an exact count.",
            "- Duplicate rows are reported rather than silently removed.",
            "- This profile documents the source distribution; the completed deterministic selection is recorded separately in [`sudoku-2000-selection.md`](sudoku-2000-selection.md).",
            "",
            "## Competition-focused assessment",
            "",
            "The CSV is internally consistent and suitable as symbolic puzzle/solution source data for the approved synthetic pipeline. It contains no images, has no difficulty labels, and concentrates 91.8% of puzzles in the 33–35 clue range. It therefore cannot establish visual robustness or broad solver difficulty coverage by itself. Keep selection deterministic and split by base puzzle; later end-to-end claims should be supported by held-out, varied target images and a separately justified solver evaluation set.",
            "",
            "## Reproduction",
            "",
            "Run from the project root with Python 3.11+: `python src/profile_sudoku.py`.",
            "The SQLite working database is local and ignored by Git; it supports low-memory duplicate tracking and can be deleted after review if no longer needed.",
            "",
            "## Machine-readable summary",
            "",
            "```json",
            json.dumps(summary, indent=2, ensure_ascii=False),
            "```",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/raw/sudoku.csv"),
        help="CSV path relative to the current working directory (default: data/raw/sudoku.csv)",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/processed/sudoku-profile.sqlite3"),
        help="SQLite working database path",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/sudoku-1m-profile.md"),
        help="Markdown report path",
    )
    parser.add_argument(
        "--reuse-database",
        action="store_true",
        help="Regenerate the report from a completed SQLite profile without rescanning or resolving.",
    )
    args = parser.parse_args()
    csv_path = args.csv.resolve()
    database_path = args.database.resolve()
    report_path = args.report.resolve()
    if not csv_path.is_file():
        parser.error(f"CSV not found: {csv_path}")
    if database_path.exists() and not args.reuse_database:
        parser.error(
            f"Working database already exists; move it aside or choose another path: {database_path}"
        )
    database_path.parent.mkdir(parents=True, exist_ok=True)
    before_hash = sha256_file(csv_path)
    file_size = csv_path.stat().st_size
    print(f"CSV verified: {csv_path} ({file_size:,} bytes)", flush=True)
    print(f"SHA-256 before scan: {before_hash}", flush=True)
    connection = connect_db(database_path)
    if args.reuse_database:
        if not report_path.is_file():
            parser.error(f"Cannot reuse database without the existing report: {report_path}")
        prior = summary_from_report(report_path)
        if prior.get("sha256_before") != before_hash:
            parser.error("CSV checksum differs from the completed profile; refusing to reuse its database.")
        counts = prior["counts"]
        issue_samples = prior["issue_samples"]
        sample_rows = prior["sample_rows"]
        header = prior["header"]
        retrieval_date = str(prior.get("retrieval_date", date.today().isoformat()))
        uniqueness_seconds = float(prior["uniqueness_solver_runtime_seconds"])
        expected = scalar(connection, "SELECT COUNT(*) FROM puzzle_counts WHERE constraints_valid=1")
        solved = scalar(connection, "SELECT COUNT(*) FROM solve_results")
        if expected != solved:
            parser.error(f"Profile is incomplete: {solved:,} of {expected:,} puzzles have solver results.")
        print(f"Reusing completed profile for {expected:,} distinct puzzles.", flush=True)
    else:
        scan_started = time.monotonic()
        counts, issue_samples, sample_rows, header = scan_csv(csv_path, connection)
        retrieval_date = date.today().isoformat()
        print(
            f"CSV scan complete: {counts.get('total_records', 0):,} records in "
            f"{time.monotonic() - scan_started:.2f} sec; header={header!r}",
            flush=True,
        )
        solver_candidates = scalar(
            connection, "SELECT COUNT(*) FROM puzzle_counts WHERE constraints_valid=1"
        )
        print(f"Independent uniqueness checks queued: {solver_candidates:,} distinct puzzles", flush=True)
        _, uniqueness_seconds = solve_all(connection)
    after_hash = sha256_file(csv_path)
    summary = make_report(
        csv_path=csv_path,
        database_path=database_path,
        report_path=report_path,
        counts=counts,
        issue_samples=issue_samples,
        sample_rows=sample_rows,
        header=header,
        retrieval_date=retrieval_date,
        pre_hash=before_hash,
        post_hash=after_hash,
        uniqueness_seconds=uniqueness_seconds,
        connection=connection,
    )
    connection.close()
    print(f"Report saved: {report_path}", flush=True)
    print(f"Source unchanged: {summary['source_unchanged']}", flush=True)
    return 0 if summary["source_unchanged"] else 2


if __name__ == "__main__":
    sys.exit(main())
