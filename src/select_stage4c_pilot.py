"""Deterministic family-balanced Stage 4C Pilot puzzle selection."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from src.font_assignment import FONT_ASSIGNMENT_VERSION, FONT_ORDER, assign_fonts, load_selection_manifest, validate_assignments
from src.prepare_stage4c_parameters import (
    ASSIGNMENT_MANIFEST,
    OUTPUT_MANIFEST as PARAMETER_MANIFEST,
    SOURCE_MANIFEST,
    verify_assignment_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SELECTION_OUTPUT = PROJECT_ROOT / "metadata/manifests/sudoku-pilot-100-selection.csv"
REPORT_OUTPUT = PROJECT_ROOT / "docs/stage-4c-pilot-selection-report.md"
SOURCE_SHA256 = "60eaf2fcda40fe123f425288bd26fca841f5023136178dda340f00c4a2e19056"
PARAMETER_SHA256 = "38dc0a88a07e10dbc2a085d684d84c341e91d6abc0e09e845286152d6a3d3c9a"
PILOT_SEED = 20261112
SELECTION_SCHEMA_NAME = "sudoku-pilot-selection-tiebreak"
SELECTION_SCHEMA_VERSION = 1
SELECTION_NAMESPACE = "pilot-selection-tiebreak-v1"
FONT_QUOTAS = {"roboto": 34, "liberation_serif": 33, "dejavu_sans_mono": 33}
FAMILY_ORDER = ("puzzle_composition", "geometry", "illumination", "quality", "composite_control")
SCALAR_EDGES = (Fraction(0), Fraction(1, 20), Fraction(1, 3), Fraction(2, 3), Fraction(19, 20), Fraction(1))
RADIAL_EDGES = tuple(Fraction(i, 5) for i in range(6))
SECTOR_COUNT = 8


@dataclass(frozen=True)
class Component:
    feature_id: str
    family: str
    bins: tuple[str, ...]
    objective_bins: tuple[str, ...] | None = None

    @property
    def denominator_bins(self) -> tuple[str, ...]:
        return self.objective_bins if self.objective_bins is not None else self.bins


@dataclass(frozen=True)
class CoverageUnit:
    component_id: str
    family: str
    layer: int
    bins: tuple[str, ...]

    @property
    def unit_id(self) -> str:
        return f"coverage.{self.component_id}.layer{self.layer}"


@dataclass
class Candidate:
    puzzle_id: str
    font_id: str
    clue_count: int
    puzzle: str
    rank_sha256: str
    feature_bins: dict[str, str | None]


def scalar5(value: float, low: float, high: float) -> str:
    if not math.isfinite(value) or not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ValueError("Scalar binning requires finite value and increasing finite bounds")
    u = (float(value) - float(low)) / (float(high) - float(low))
    if u < 0 or u > 1:
        raise ValueError(f"Value {value} outside [{low}, {high}]")
    for index, upper in enumerate(SCALAR_EDGES[1:]):
        if u < float(upper) or (index == 4 and u <= float(upper)):
            return f"b{index}"
    raise AssertionError("Scalar value was not assigned to a bin")


def radial5(radius: float, radius_cap: float) -> str:
    if radius_cap <= 0 or radius < -1e-12 or radius > radius_cap + 1e-9:
        raise ValueError("Invalid radius or radius cap")
    q = min(1.0, max(0.0, float(radius) / float(radius_cap)) ** 2)
    for index, upper in enumerate(RADIAL_EDGES[1:]):
        if q < float(upper) or (index == 4 and q <= float(upper)):
            return f"b{index}"
    raise AssertionError("Radius was not assigned to a bin")


def angle8(angle_degrees: float) -> str:
    if not math.isfinite(angle_degrees):
        raise ValueError("Angle must be finite")
    wrapped = float(angle_degrees) % 360.0
    return f"s{min(7, int(math.floor(wrapped / 45.0)))}"


def grouped_jpeg_v04(quality: int) -> str:
    if not 75 <= int(quality) <= 95:
        raise ValueError("v04 JPEG quality must be in 75..95")
    return f"b{min(4, (int(quality) - 75) * 5 // 21)}"


def conditional_jpeg_v05(quality: int, low: int) -> str:
    if not low <= quality <= 95 or not 85 <= low <= 91:
        raise ValueError("Invalid conditional v05 JPEG quality support")
    return scalar5(float(quality - low), 0.0, float(95 - low))


def tie_break_digest(puzzle_id: str) -> str:
    record = {
        "namespace": SELECTION_NAMESPACE,
        "pilot_seed": PILOT_SEED,
        "puzzle_id": puzzle_id,
        "schema_name": SELECTION_SCHEMA_NAME,
        "schema_version": SELECTION_SCHEMA_VERSION,
        "source_selection_manifest_sha256": SOURCE_SHA256,
    }
    payload = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def mathematical_thresholds(units: list[CoverageUnit]) -> tuple[Fraction, ...]:
    denominators = {len(unit.bins) for unit in units}
    # The complete clue-count domain remains in the threshold set even though bins
    # absent from the finite Train candidate pool are explicitly unavailable.
    denominators.add(9)
    return tuple(sorted({Fraction(k, d) for d in denominators for k in range(d + 1)}))


def make_coverage_units(components: list[Component]) -> list[CoverageUnit]:
    units: list[CoverageUnit] = []
    for component in components:
        fid, family, bins = component.feature_id, component.family, component.bins
        if fid == "puzzle.clue_count":
            units.append(CoverageUnit(fid, family, 1, component.denominator_bins))
        elif family == "composite_control":
            units.append(CoverageUnit(fid, family, 4, bins))
        elif fid == "quality.v04.jpeg_quality":
            units.append(CoverageUnit(fid, family, 1, bins))
        elif fid.startswith("geometry.v02.perspective.") or fid == "illumination.v03.gradient.direction":
            units.append(CoverageUnit(fid, family, 3, bins))
        else:
            # Scalar b1..b3 are core marginal coverage (Layer 1); the disjoint
            # endpoint bands b0/b4 are a separate boundary objective (Layer 2).
            units.append(CoverageUnit(fid, family, 1, ("b1", "b2", "b3")))
            units.append(CoverageUnit(fid, family, 2, ("b0", "b4")))
    return sorted(units, key=lambda unit: (unit.layer, FAMILY_ORDER.index(unit.family), unit.component_id))


def make_components(observed_clue_bins: set[str]) -> list[Component]:
    components: list[Component] = [Component(
        "puzzle.clue_count", "puzzle_composition", tuple(f"c{n}" for n in range(29, 38)),
        tuple(f"c{n}" for n in range(29, 38) if f"c{n}" in observed_clue_bins),
    )]
    scalar_bins = tuple(f"b{i}" for i in range(5))
    sector_bins = tuple(f"s{i}" for i in range(8))
    # Geometry: v01 rotation and v02 (shared + four residual) perspective.
    components.append(Component("geometry.v01.rotation.angle", "geometry", scalar_bins))
    for point in ("shared", *(f"corner_{i}" for i in range(4))):
        components.append(Component(f"geometry.v02.perspective.{point}.radius", "geometry", tuple(f"b{i}" for i in range(5))))
        components.append(Component(f"geometry.v02.perspective.{point}.direction", "geometry", sector_bins))
    for name, bins in (
        ("brightness", scalar_bins), ("contrast", scalar_bins),
        ("gradient.magnitude", scalar_bins), ("gradient.direction", sector_bins),
    ):
        components.append(Component(f"illumination.v03.{name}", "illumination", bins))
    for name, bins in (("blur_sigma", scalar_bins), ("noise_sigma", scalar_bins), ("jpeg_quality", scalar_bins)):
        components.append(Component(f"quality.v04.{name}", "quality", bins))
    # v05 conditional features belong only to Composite-control family.
    composite_specs = [
        ("severity", scalar_bins), ("rotation.angle", scalar_bins),
        ("perspective.shared.radius", scalar_bins), ("perspective.shared.direction", sector_bins),
    ]
    for i in range(4):
        composite_specs.extend(((f"perspective.corner_{i}.radius", scalar_bins), (f"perspective.corner_{i}.direction", sector_bins)))
    composite_specs.extend((
        ("brightness", scalar_bins), ("contrast", scalar_bins),
        ("gradient.magnitude", scalar_bins), ("gradient.direction", sector_bins),
        ("blur_sigma", scalar_bins), ("noise_sigma", scalar_bins), ("jpeg_quality", scalar_bins),
    ))
    for name, bins in composite_specs:
        components.append(Component(f"composite.v05.{name}", "composite_control", bins))
    return sorted(components, key=lambda component: (FAMILY_ORDER.index(component.family), component.feature_id))


def _set(feature_bins: dict[str, str | None], feature_id: str, bin_id: str | None) -> None:
    if feature_id not in feature_bins:
        raise ValueError(f"Unregistered feature ID: {feature_id}")
    feature_bins[feature_id] = bin_id


def features_for_puzzle(puzzle: str, parameter_records: dict[str, dict[str, Any]], components: list[Component]) -> tuple[int, dict[str, str | None]]:
    if len(puzzle) != 81 or any(ch not in "0123456789" for ch in puzzle):
        raise ValueError("Invalid 81-character puzzle")
    feature_bins: dict[str, str | None] = {c.feature_id: None for c in components}
    clue_count = sum(ch != "0" for ch in puzzle)
    clue_id = f"c{clue_count}"
    _set(feature_bins, "puzzle.clue_count", clue_id if clue_id in components[0].bins else None)

    # v01 scalar
    p = parameter_records["v01_rotation"]["parameters"]
    _set(feature_bins, "geometry.v01.rotation.angle", scalar5(p["rotation_degrees"], -5.0, 5.0))

    def add_vector(family_prefix: str, point: str, perspective: dict[str, Any], cap: float, vector: list[float], radius: float) -> None:
        direction = None if radius == 0.0 else angle8(math.degrees(math.atan2(vector[1], vector[0])))
        _set(feature_bins, f"{family_prefix}.{point}.radius", radial5(radius, cap))
        _set(feature_bins, f"{family_prefix}.{point}.direction", direction)

    # v02 perspective, radius domain 0..9 px for shared/residual vectors.
    p = parameter_records["v02_perspective"]["parameters"]
    persp = p["perspective"]
    prefix = "geometry.v02.perspective"
    add_vector(prefix, "shared", persp, 9.0, persp["shared_vector_px"], persp["shared_radius_px"])
    for i, (vec, radius) in enumerate(zip(persp["corner_residual_vectors_px"], persp["corner_residual_radii_px"])):
        add_vector(prefix, f"corner_{i}", persp, 9.0, vec, radius)

    p = parameter_records["v03_illumination"]["parameters"]
    _set(feature_bins, "illumination.v03.brightness", scalar5(p["brightness"], 0.80, 1.15))
    _set(feature_bins, "illumination.v03.contrast", scalar5(p["contrast"], 0.85, 1.15))
    _set(feature_bins, "illumination.v03.gradient.magnitude", scalar5(p["gradient_magnitude"], 0.0, 0.15))
    _set(feature_bins, "illumination.v03.gradient.direction", None if p["gradient_direction_degrees_effective"] is None else angle8(p["gradient_direction_degrees_effective"]))

    p = parameter_records["v04_quality"]["parameters"]
    _set(feature_bins, "quality.v04.blur_sigma", scalar5(p["blur_sigma_px"], 0.0, 1.0))
    _set(feature_bins, "quality.v04.noise_sigma", scalar5(p["noise_sigma"], 0.0, 4.0 / 255.0))
    _set(feature_bins, "quality.v04.jpeg_quality", grouped_jpeg_v04(p["jpeg_quality"]))

    p = parameter_records["v05_composite"]["parameters"]
    f = float(p["severity_fraction"])
    s = float(p["composite_severity"])
    _set(feature_bins, "composite.v05.severity", scalar5(s, 0.35, 0.75))
    _set(feature_bins, "composite.v05.rotation.angle", scalar5(p["rotation_degrees"], -2.5 * f, 2.5 * f))
    persp = p["perspective"]
    cap = float(p["perspective_component_radius_cap_px"])
    prefix = "composite.v05.perspective"
    add_vector(prefix, "shared", persp, cap, persp["shared_vector_px"], persp["shared_radius_px"])
    for i, (vec, radius) in enumerate(zip(persp["corner_residual_vectors_px"], persp["corner_residual_radii_px"])):
        add_vector(prefix, f"corner_{i}", persp, cap, vec, radius)
    _set(feature_bins, "composite.v05.brightness", scalar5(p["brightness"], 1.0 - 0.10 * f, 1.0 + 0.08 * f))
    _set(feature_bins, "composite.v05.contrast", scalar5(p["contrast"], 1.0 - 0.10 * f, 1.0 + 0.08 * f))
    _set(feature_bins, "composite.v05.gradient.magnitude", scalar5(p["gradient_magnitude"], 0.0, 0.08 * f))
    _set(feature_bins, "composite.v05.gradient.direction", None if p["gradient_direction_degrees_effective"] is None else angle8(p["gradient_direction_degrees_effective"]))
    _set(feature_bins, "composite.v05.blur_sigma", scalar5(p["blur_sigma_px"], 0.2, 0.2 + 0.4 * f))
    _set(feature_bins, "composite.v05.noise_sigma", scalar5(p["noise_sigma"], 0.0, 2.0 * f / 255.0))
    jpeg_low = math.ceil(95.0 - 10.0 * f)
    _set(feature_bins, "composite.v05.jpeg_quality", conditional_jpeg_v05(int(p["jpeg_quality"]), jpeg_low))
    return clue_count, feature_bins


def profile_score(selected_ids: set[str], candidates: dict[str, Candidate], units: list[CoverageUnit], thresholds: tuple[Fraction, ...]) -> tuple[Any, ...]:
    counts = []
    for unit in units:
        support = set(unit.bins)
        observed = {candidates[pid].feature_bins[unit.component_id] for pid in selected_ids} & support
        counts.append(len(observed))
    return objective_from_coverage_counts(tuple(counts), units, thresholds)


def objective_from_coverage_counts(counts: tuple[int, ...], units: list[CoverageUnit], thresholds: tuple[Fraction, ...]) -> tuple[Any, ...]:
    unit_coverage: dict[str, Fraction] = {
        unit.unit_id: Fraction(count, len(unit.bins)) if unit.bins else Fraction(0)
        for unit, count in zip(units, counts)
    }
    objective: list[Fraction] = []
    for layer in (1, 2, 3, 4):
        layer_units = [unit for unit in units if unit.layer == layer]
        active_families = [family for family in FAMILY_ORDER if any(u.family == family for u in layer_units)]
        family_profiles = {}
        for family in active_families:
            values = sorted(unit_coverage[u.unit_id] for u in layer_units if u.family == family)
            family_profiles[family] = tuple(Fraction(bisect_right(values, t), len(values)) for t in thresholds)
        ordered_families = sorted(
            active_families,
            key=lambda family: (tuple(-x for x in family_profiles[family]), FAMILY_ORDER.index(family)),
        )
        objective.extend(-value for family in ordered_families for value in family_profiles[family])
        objective.extend(unit_coverage[u.unit_id] for u in layer_units)
    return tuple(objective)


def ecdf_profile(component_scores: list[Fraction], thresholds: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    ordered = sorted(component_scores)
    return tuple(Fraction(sum(value <= threshold for value in ordered), len(ordered)) for threshold in thresholds)


def greedy_select(candidates: dict[str, Candidate], units: list[CoverageUnit], thresholds: tuple[Fraction, ...], quotas: dict[str, int], target_count: int) -> list[str]:
    selected: list[str] = []
    selected_set: set[str] = set()
    font_counts = Counter()
    bin_counts = [Counter() for _ in units]
    objective_cache: dict[tuple[int, ...], tuple[Any, ...]] = {}

    def score(counts: tuple[int, ...]) -> tuple[Any, ...]:
        if counts not in objective_cache:
            objective_cache[counts] = objective_from_coverage_counts(counts, units, thresholds)
        return objective_cache[counts]

    for _ in range(target_count):
        eligible = [c for c in candidates.values() if c.puzzle_id not in selected_set and font_counts[c.font_id] < quotas[c.font_id]]
        if not eligible:
            raise ValueError("No eligible candidate before reaching target count")
        ranked = []
        for candidate in eligible:
            next_counts = tuple(
                count + int(candidate.feature_bins[unit.component_id] in unit.bins
                            and bin_counts[index][candidate.feature_bins[unit.component_id]] == 0)
                for index, (count, unit) in enumerate(zip((len(counter) for counter in bin_counts), units))
            )
            ranked.append((score(next_counts), candidate.rank_sha256, candidate.puzzle_id))
        best_score = max(item[0] for item in ranked)
        _, _, best_id = min((item for item in ranked if item[0] == best_score), key=lambda item: (item[1], item[2]))
        selected.append(best_id)
        selected_set.add(best_id)
        font_counts[candidates[best_id].font_id] += 1
        candidate = candidates[best_id]
        for index, unit in enumerate(units):
            value = candidate.feature_bins[unit.component_id]
            if value in unit.bins:
                bin_counts[index][value] += 1
    return selected


def same_font_swap_refine(selected: list[str], candidates: dict[str, Candidate], units: list[CoverageUnit], thresholds: tuple[Fraction, ...]) -> tuple[list[str], int]:
    current = list(selected)
    current_set = set(current)
    bin_counts = [Counter() for _ in units]
    for pid in current:
        for index, unit in enumerate(units):
            value = candidates[pid].feature_bins[unit.component_id]
            if value in unit.bins:
                bin_counts[index][value] += 1
    current_counts = tuple(len(counter) for counter in bin_counts)
    objective_cache: dict[tuple[int, ...], tuple[Any, ...]] = {}

    def score(counts: tuple[int, ...]) -> tuple[Any, ...]:
        if counts not in objective_cache:
            objective_cache[counts] = objective_from_coverage_counts(counts, units, thresholds)
        return objective_cache[counts]

    current_score = score(current_counts)
    swaps = 0
    while True:
        best: tuple[tuple[Any, ...], str, str, str, str] | None = None
        outgoing = sorted(current, key=lambda pid: (candidates[pid].rank_sha256, pid))
        incoming = sorted((pid for pid in candidates if pid not in current_set), key=lambda pid: (candidates[pid].rank_sha256, pid))
        for out_id in outgoing:
            for in_id in incoming:
                if candidates[out_id].font_id != candidates[in_id].font_id:
                    continue
                out_candidate, in_candidate = candidates[out_id], candidates[in_id]
                next_counts = []
                for index, unit in enumerate(units):
                    old_value = out_candidate.feature_bins[unit.component_id]
                    new_value = in_candidate.feature_bins[unit.component_id]
                    count = current_counts[index]
                    if old_value != new_value:
                        if old_value in unit.bins and bin_counts[index][old_value] == 1:
                            count -= 1
                        if new_value in unit.bins and bin_counts[index][new_value] == 0:
                            count += 1
                    next_counts.append(count)
                next_counts_tuple = tuple(next_counts)
                candidate_score = score(next_counts_tuple)
                if candidate_score <= current_score:
                    continue
                key = (candidate_score, candidates[out_id].rank_sha256, out_id, candidates[in_id].rank_sha256, in_id)
                if best is None or key[0] > best[0] or (key[0] == best[0] and key[1:] < best[1:]):
                    best = key
        if best is None:
            return current, swaps
        _, _, out_id, _, in_id = best
        current.remove(out_id)
        current.append(in_id)
        current_set.remove(out_id)
        current_set.add(in_id)
        current_score = best[0]
        out_candidate, in_candidate = candidates[out_id], candidates[in_id]
        for index, unit in enumerate(units):
            old_value = out_candidate.feature_bins[unit.component_id]
            new_value = in_candidate.feature_bins[unit.component_id]
            if old_value == new_value:
                continue
            if old_value in unit.bins:
                bin_counts[index][old_value] -= 1
                if bin_counts[index][old_value] == 0:
                    del bin_counts[index][old_value]
            if new_value in unit.bins:
                bin_counts[index][new_value] += 1
        current_counts = tuple(len(counter) for counter in bin_counts)
        swaps += 1


def _read_parameter_attempt0(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    records: dict[str, dict[str, dict[str, Any]]] = {}
    seen: set[tuple[str, str, int]] = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["puzzle_id"], row["variant_id"], row["attempt_index"])
            if key in seen:
                raise ValueError(f"Duplicate parameter attempt key: {key}")
            seen.add(key)
            if row["split"] != "train" or row["source_selection_manifest_sha256"] != SOURCE_SHA256:
                raise ValueError("Parameter manifest split/source hash violation")
            if row["geometry_preflight"]["status"] != "pass" or row["rendered_or_pixel_qc"]:
                raise ValueError("Parameter manifest contains failed or rendered record")
            if row["split"] != "train" or row["attempt_index"] != 0:
                continue
            records.setdefault(row["puzzle_id"], {})[row["variant_id"]] = row
    expected = {
        (pid, variant, attempt)
        for pid in records
        for variant in ("v01_rotation", "v02_perspective", "v03_illumination", "v04_quality", "v05_composite")
        for attempt in range(5)
    }
    if len(seen) != 40000 or seen != expected:
        raise ValueError("Parameter manifest does not contain the exact 1,600×5×5 attempt schedule")
    return records


def _spatial(puzzle: str) -> dict[str, list[int]]:
    rows = [sum(puzzle[r * 9 + c] != "0" for c in range(9)) for r in range(9)]
    cols = [sum(puzzle[r * 9 + c] != "0" for r in range(9)) for c in range(9)]
    boxes = []
    for box_r in range(3):
        for box_c in range(3):
            boxes.append(sum(
                puzzle[r * 9 + c] != "0"
                for r in range(box_r * 3, box_r * 3 + 3)
                for c in range(box_c * 3, box_c * 3 + 3)
            ))
    return {"row_clue_counts": rows, "column_clue_counts": cols, "box_clue_counts": boxes}


def _class_counts(puzzle: str) -> dict[str, int]:
    counts = Counter(puzzle)
    return {str(i): counts.get(str(i), 0) for i in range(10)}


def normalized_parameter_values(parameter_records: dict[str, dict[str, Any]]) -> tuple[dict[str, float], dict[str, str]]:
    """Return normalized attempt-0 scalar CDF values and circular sectors."""
    values: dict[str, float] = {}
    sectors: dict[str, str] = {}

    def norm(value: float, low: float, high: float) -> float:
        if high <= low:
            raise ValueError("Non-increasing normalization interval")
        result = (float(value) - float(low)) / (float(high) - float(low))
        if result < -1e-9 or result > 1.0 + 1e-9:
            raise ValueError("Parameter outside normalization interval")
        return min(1.0, max(0.0, result))

    def add_angle(key: str, direction: float | None) -> None:
        if direction is not None:
            sectors[key] = angle8(direction)

    def add_vector(family: str, name: str, cap: float, vector_xy: list[float], radius: float) -> None:
        values[f"{family}.{name}.radius_area"] = min(1.0, max(0.0, (radius / cap) ** 2))
        if radius != 0.0:
            sectors[f"{family}.{name}.direction"] = angle8(math.degrees(math.atan2(vector_xy[1], vector_xy[0])))

    p = parameter_records["v01_rotation"]["parameters"]
    values["geometry.v01.rotation.angle"] = norm(p["rotation_degrees"], -5.0, 5.0)
    p = parameter_records["v02_perspective"]["parameters"]
    persp = p["perspective"]
    add_vector("geometry.v02.perspective", "shared", 9.0, persp["shared_vector_px"], persp["shared_radius_px"])
    for i, (vec, radius) in enumerate(zip(persp["corner_residual_vectors_px"], persp["corner_residual_radii_px"])):
        add_vector("geometry.v02.perspective", f"corner_{i}", 9.0, vec, radius)
    p = parameter_records["v03_illumination"]["parameters"]
    values["illumination.v03.brightness"] = norm(p["brightness"], .80, 1.15)
    values["illumination.v03.contrast"] = norm(p["contrast"], .85, 1.15)
    values["illumination.v03.gradient.magnitude"] = norm(p["gradient_magnitude"], 0.0, .15)
    add_angle("illumination.v03.gradient.direction", p["gradient_direction_degrees_effective"])
    p = parameter_records["v04_quality"]["parameters"]
    values["quality.v04.blur_sigma"] = norm(p["blur_sigma_px"], 0.0, 1.0)
    values["quality.v04.noise_sigma"] = norm(p["noise_sigma"], 0.0, 4.0/255.0)
    values["quality.v04.jpeg_quality"] = norm(p["jpeg_quality"], 75, 95)
    p = parameter_records["v05_composite"]["parameters"]
    f, severity = float(p["severity_fraction"]), float(p["composite_severity"])
    values["composite.v05.severity"] = norm(severity, .35, .75)
    values["composite.v05.rotation.angle"] = norm(p["rotation_degrees"], -2.5*f, 2.5*f)
    persp, cap = p["perspective"], float(p["perspective_component_radius_cap_px"])
    add_vector("composite.v05.perspective", "shared", cap, persp["shared_vector_px"], persp["shared_radius_px"])
    for i, (vec, radius) in enumerate(zip(persp["corner_residual_vectors_px"], persp["corner_residual_radii_px"])):
        add_vector("composite.v05.perspective", f"corner_{i}", cap, vec, radius)
    values["composite.v05.brightness"] = norm(p["brightness"], 1-.10*f, 1+.08*f)
    values["composite.v05.contrast"] = norm(p["contrast"], 1-.10*f, 1+.08*f)
    values["composite.v05.gradient.magnitude"] = norm(p["gradient_magnitude"], 0, .08*f)
    add_angle("composite.v05.gradient.direction", p["gradient_direction_degrees_effective"])
    values["composite.v05.blur_sigma"] = norm(p["blur_sigma_px"], .2, .2+.4*f)
    values["composite.v05.noise_sigma"] = norm(p["noise_sigma"], 0, 2*f/255)
    low = math.ceil(95 - 10*f)
    values["composite.v05.jpeg_quality"] = norm(int(p["jpeg_quality"])-low, 0, 95-low)
    return values, sectors


def _write_manifest(selected: list[str], candidates: dict[str, Candidate], output: Path) -> None:
    fields = ["puzzle_id", "split", "font_id", "clue_count", "selection_rank", "tie_break_sha256", "selection_namespace", "pilot_seed", "selection_schema_version", "font_assignment_version", "source_selection_manifest_sha256", "parameter_manifest_sha256"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for rank, puzzle_id in enumerate(selected, start=1):
        candidate = candidates[puzzle_id]
        writer.writerow({
            "puzzle_id": puzzle_id, "split": "train", "font_id": candidate.font_id,
            "clue_count": candidate.clue_count, "selection_rank": rank,
            "tie_break_sha256": candidate.rank_sha256,
            "selection_namespace": SELECTION_NAMESPACE,
            "pilot_seed": PILOT_SEED,
            "source_selection_manifest_sha256": SOURCE_SHA256,
            "parameter_manifest_sha256": PARAMETER_SHA256,
            "font_assignment_version": FONT_ASSIGNMENT_VERSION,
            "selection_schema_version": SELECTION_SCHEMA_VERSION,
        })
    payload = stream.getvalue().encode("utf-8")
    # This authorized selection run deterministically refreshes prior generated
    # selection output when its finalized layered objective changes.
    output.write_bytes(payload)


def _exact_ecdf_distance(sample: list[float], reference: list[float]) -> Fraction:
    support = sorted(set(sample) | set(reference))
    n, m = len(sample), len(reference)
    best = Fraction(0)
    for value in support:
        left = sum(x <= value for x in sample)
        right = sum(x <= value for x in reference)
        best = max(best, abs(Fraction(left, n) - Fraction(right, m)))
    return best


def main() -> None:
    if not PARAMETER_MANIFEST.exists():
        raise FileNotFoundError(f"Missing immutable augmentation parameter manifest: {PARAMETER_MANIFEST}")
    parameter_sha = hashlib.sha256(PARAMETER_MANIFEST.read_bytes()).hexdigest()
    if parameter_sha != PARAMETER_SHA256:
        raise ValueError(f"Augmentation parameter manifest hash mismatch: {parameter_sha}")
    rows = load_selection_manifest(SOURCE_MANIFEST)
    assignments = assign_fonts(rows)
    validate_assignments(assignments)
    assignment_sha = verify_assignment_manifest(assignments)
    assignment_by_id = {a.puzzle_id: a for a in assignments}
    train_rows = [row for row in rows if row["split"] == "train"]
    if len(train_rows) != 1600:
        raise ValueError(f"Expected 1,600 Train candidates, found {len(train_rows)}")
    parameter_records = _read_parameter_attempt0(PARAMETER_MANIFEST)
    train_ids = {r["puzzle_id"] for r in train_rows}
    if set(parameter_records) != train_ids or any(set(v) != {"v01_rotation", "v02_perspective", "v03_illumination", "v04_quality", "v05_composite"} for v in parameter_records.values()):
        raise ValueError("Attempt-0 parameter manifest does not cover every Train puzzle and all five augmented variants")
    clue_counts = Counter(sum(ch != "0" for ch in row["puzzle"]) for row in train_rows)
    observed_clue_bins = {f"c{n}" for n in clue_counts}
    components = make_components(observed_clue_bins)
    units = make_coverage_units(components)
    thresholds = mathematical_thresholds(units)
    candidates: dict[str, Candidate] = {}
    for row in train_rows:
        puzzle_id, puzzle = row["puzzle_id"], row["puzzle"]
        clue_count, feature_bins = features_for_puzzle(puzzle, parameter_records[puzzle_id], components)
        assignment = assignment_by_id[puzzle_id]
        candidates[puzzle_id] = Candidate(
            puzzle_id, assignment.font_id, clue_count, puzzle,
            tie_break_digest(puzzle_id), feature_bins,
        )
    selected = greedy_select(candidates, units, thresholds, FONT_QUOTAS, 100)
    selected, swap_count = same_font_swap_refine(selected, candidates, units, thresholds)
    selected_set = set(selected)
    if len(selected) != 100 or len(selected_set) != 100 or any(candidates[p].font_id not in FONT_QUOTAS for p in selected):
        raise AssertionError("Pilot selection uniqueness or size check failed")
    font_counts = Counter(candidates[p].font_id for p in selected)
    if dict(font_counts) != FONT_QUOTAS:
        raise AssertionError(f"Pilot font quotas failed: {dict(font_counts)}")
    if any(p not in train_ids for p in selected):
        raise AssertionError("Selected puzzle escaped Train split")
    _write_manifest(selected, candidates, SELECTION_OUTPUT)
    manifest_sha = hashlib.sha256(SELECTION_OUTPUT.read_bytes()).hexdigest()
    full_counts = Counter(c.clue_count for c in candidates.values())
    pilot_counts = Counter(candidates[p].clue_count for p in selected)
    coverage_rows = []
    for unit in units:
        component = next(c for c in components if c.feature_id == unit.component_id)
        pool_bins = {c.feature_bins[unit.component_id] for c in candidates.values()} & set(unit.bins)
        pilot_bins = {candidates[p].feature_bins[unit.component_id] for p in selected} & set(unit.bins)
        coverage_rows.append({
            "feature_id": unit.unit_id,
            "component_id": unit.component_id,
            "family": component.family,
            "layer": unit.layer,
            "mathematical_bin_count": len(unit.bins),
            "train_observed_bin_count": len(pool_bins),
            "pilot_covered_bin_count": len(pilot_bins),
            "train_absent_bins": sorted(set(unit.bins) - pool_bins),
            "pilot_bin_coverage": f"{len(pilot_bins)}/{len(unit.bins)}",
        })
    pilot_score = profile_score(selected_set, candidates, units, thresholds)
    numeric_by_id: dict[str, dict[str, float]] = {}
    sectors_by_id: dict[str, dict[str, str]] = {}
    for pid, records in parameter_records.items():
        numeric_by_id[pid], sectors_by_id[pid] = normalized_parameter_values(records)
    ecdf_rows = []
    numeric_feature_ids = sorted(set.intersection(*(set(v) for v in numeric_by_id.values())))
    for feature_id in numeric_feature_ids:
        reference = [numeric_by_id[pid][feature_id] for pid in train_ids]
        sample = [numeric_by_id[pid][feature_id] for pid in selected]
        ecdf_rows.append((feature_id, _exact_ecdf_distance(sample, reference)))
    angle_rows = []
    angle_feature_ids = sorted(set.union(*(set(v) for v in sectors_by_id.values())))
    for feature_id in angle_feature_ids:
        pilot_hist = Counter(sectors_by_id[pid][feature_id] for pid in selected if feature_id in sectors_by_id[pid])
        train_hist = Counter(sectors_by_id[pid][feature_id] for pid in train_ids if feature_id in sectors_by_id[pid])
        angle_rows.append((feature_id, pilot_hist, train_hist))
    class_full = Counter()
    class_pilot = Counter()
    for row in train_rows:
        class_full.update(_class_counts(row["puzzle"]))
    for pid in selected:
        class_pilot.update(_class_counts(candidates[pid].puzzle))
    spatial_full = {k: Counter() for k in ("row_clue_counts", "column_clue_counts", "box_clue_counts")}
    spatial_pilot = {k: Counter() for k in spatial_full}
    for row in train_rows:
        for k, vals in _spatial(row["puzzle"]).items():
            spatial_full[k].update(vals)
    for pid in selected:
        for k, vals in _spatial(candidates[pid].puzzle).items():
            spatial_pilot[k].update(vals)
    REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Stage 4C — Pilot Selection Results", "",
        "Selection-only output; no images were rendered. The selection used Train only and the fixed parameter-attempt-0 schedule.", "",
        f"- Selected puzzles: **{len(selected)} distinct Train IDs**; eventual images: **600 slots** (six variants per base puzzle).",
        f"- Font quotas: Roboto {font_counts['roboto']}, Liberation Serif {font_counts['liberation_serif']}, DejaVu Sans Mono {font_counts['dejavu_sans_mono']}",
        f"- Same-font improving swaps applied: {swap_count}.",
        f"- Selection manifest SHA-256: `{manifest_sha}`.",
        f"- Source selection manifest SHA-256: `{SOURCE_SHA256}`.",
        f"- Parameter manifest SHA-256: `{parameter_sha}`.",
        f"- Font assignment manifest SHA-256: `{assignment_sha}`.",
        f"- Coverage units: {len(units)} from {len(components)} components; objective layers 1–4; families: {', '.join(FAMILY_ORDER)}; fixed rational threshold count: {len(thresholds)}.", "",
        "## Clue-count distribution", "", "| Clues | Train count | Train % | Pilot count | Pilot % | Status |", "|---:|---:|---:|---:|---:|---|",
    ]
    for n in range(29, 38):
        count_train, count_pilot = full_counts[n], pilot_counts[n]
        status = "observed" if count_train else "unavailable in Train candidate pool"
        lines.append(f"| {n} | {count_train} | {count_train/1600:.2%} | {count_pilot} | {count_pilot/100:.2%} | {status} |")
    lines.extend(["", "Bins 29–37 are the mathematical/project domain. Train-absent clue bins are listed as unavailable and excluded from the clue-count objective denominator only; other mathematically supported bins remain in their denominators even when absent from the finite Train pool.", "", "## Family coverage by component-layer unit", "", "Coverage is the number of bins represented by at least one selected puzzle. Each coverage feature is scored exactly once in its assigned layer. Interior scalar bins and boundary bands are distinct, disjoint units. Train-absent bins remain in the denominator and are reported.", "", "| Layer | Family | Coverage unit ID | Component ID | Mathematical bins | Train-observed | Pilot-covered | Pilot coverage | Train-absent bins |", "|---:|---|---|---|---:|---:|---:|---:|---|"])
    for item in coverage_rows:
        lines.append(f"| {item['layer']} | {item['family']} | `{item['feature_id']}` | `{item['component_id']}` | {item['mathematical_bin_count']} | {item['train_observed_bin_count']} | {item['pilot_covered_bin_count']} | {item['pilot_bin_coverage']} | {', '.join(item['train_absent_bins']) or '—'} |")
    lines.extend(["", "## Layered family ECDF comparison", "", "For each layer, each active family's ECDF is the exact fraction of that family's component-layer coverage scores ≤ t. Families are compared weakest-profile-first at the fixed rational thresholds. The report compares the Pilot with the full 1,600-candidate Train pool using identical schema and thresholds.", "", "| Layer | Family | Units | Pilot ECDF vector | Train ECDF vector |", "|---:|---|---:|---|---|"])
    for layer in (1, 2, 3, 4):
      for family in FAMILY_ORDER:
        family_units = [unit for unit in units if unit.layer == layer and unit.family == family]
        if not family_units:
            continue
        def family_ecdf(ids: set[str]) -> list[str]:
            vals = []
            for unit in family_units:
                bins = {candidates[pid].feature_bins[unit.component_id] for pid in ids} & set(unit.bins)
                vals.append(Fraction(len(bins), len(unit.bins)) if unit.bins else Fraction(0))
            return [f"{value.numerator}/{value.denominator}" for value in ecdf_profile(vals, thresholds)]
        lines.append(f"| {layer} | {family} | {len(family_units)} | `{family_ecdf(selected_set)}` | `{family_ecdf(train_ids)}` |")
    lines.extend(["", "## Numeric parameter ECDF diagnostics", "", "For each normalized numeric attempt-0 parameter, the maximum absolute difference between Pilot and full-Train empirical CDFs is computed at the sorted union of observed values. CDF fractions and distances are exact rationals. Circular directions are excluded from linear CDFs and shown as sector counts.", "", "| Parameter feature | Pilot vs Train max ECDF distance |", "|---|---:|"])
    for feature_id, distance in ecdf_rows:
        lines.append(f"| `{feature_id}` | {distance.numerator}/{distance.denominator} ({float(distance):.5f}) |")
    lines.extend(["", "## Circular direction sector diagnostics", "", "| Direction feature | Sector | Train count | Pilot count |", "|---|---|---:|---:|---|"])
    for feature_id, pilot_hist, train_hist in angle_rows:
        for i in range(8):
            sector = f"s{i}"
            lines.append(f"| `{feature_id}` | {sector} | {train_hist[sector]} | {pilot_hist[sector]} |")
    lines.extend(["", "## Puzzle-class diagnostics", "", "| Cell class | Train cells | Train % | Pilot cells | Pilot % |", "|---:|---:|---:|---:|---:|"])
    for digit in map(str, range(10)):
        lines.append(f"| {digit} | {class_full[digit]} | {class_full[digit]/(1600*81):.3%} | {class_pilot[digit]} | {class_pilot[digit]/(100*81):.3%} |")
    lines.extend(["", "Spatial diagnostics: each region-type histogram totals 14,400 Train regions / 900 Pilot regions.", "", "| Region type | Clues in region | Train region count | Pilot region count |", "|---|---:|---:|---:|"])
    for key, label in (("row_clue_counts", "row"), ("column_clue_counts", "column"), ("box_clue_counts", "box")):
        for n in range(10):
            lines.append(f"| {label} | {n} | {spatial_full[key][n]} | {spatial_pilot[key][n]} |")
    lines.extend(["", "## Validation", "", "- Unique selected IDs: 100; split: Train only; per-font counts match 34/33/33.",
                  "- Parameter source is the existing immutable Stage 4C schedule; only `attempt_index=0` values inform selection.",
                  "- Each selected ID inherits the same Train split and assigned font across all six variant slots.",
                  "- No Validation, Test, or iCoSys data was read for selection.",
                  "- This is a renderer-QA sample, not a statistically representative model evaluation set.",
                  "- No images were generated; Pilot rendering and image-dependent QA still require explicit authorization.", ""])
    report_text = "\n".join(lines)
    REPORT_OUTPUT.write_text(report_text, encoding="utf-8", newline="\n")
    print(json.dumps({
        "selected_count": len(selected), "font_counts": dict(font_counts),
        "clue_counts": {str(n): pilot_counts[n] for n in range(29, 38)},
        "train_clue_counts": {str(n): full_counts[n] for n in range(29, 38)},
        "component_count": len(components), "coverage_unit_count": len(units), "threshold_count": len(thresholds),
        "same_font_swaps": swap_count, "selection_manifest": str(SELECTION_OUTPUT.relative_to(PROJECT_ROOT)),
        "selection_manifest_sha256": manifest_sha,
        "report": str(REPORT_OUTPUT.relative_to(PROJECT_ROOT)),
        "final_objective_tuple_length": len(pilot_score),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
