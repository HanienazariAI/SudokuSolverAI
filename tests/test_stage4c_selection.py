import unittest
from fractions import Fraction

from src.select_stage4c_pilot import (
    Candidate,
    Component,
    angle8,
    conditional_jpeg_v05,
    ecdf_profile,
    greedy_select,
    grouped_jpeg_v04,
    make_components,
    make_coverage_units,
    mathematical_thresholds,
    radial5,
    same_font_swap_refine,
    scalar5,
)


class Stage4CSelectionTests(unittest.TestCase):
    def test_scalar_and_radial_interval_boundaries_are_deterministic(self):
        self.assertEqual(scalar5(0, 0, 1), "b0")
        self.assertEqual(scalar5(.05, 0, 1), "b1")
        self.assertEqual(scalar5(1/3, 0, 1), "b2")
        self.assertEqual(scalar5(2/3, 0, 1), "b3")
        self.assertEqual(scalar5(.95, 0, 1), "b4")
        self.assertEqual(scalar5(1, 0, 1), "b4")
        self.assertEqual(radial5(0, 9), "b0")
        self.assertEqual(radial5(9, 9), "b4")

    def test_circular_boundaries_and_jpeg_support(self):
        self.assertEqual([angle8(a) for a in (0, 45, 90, 315, 360)], ["s0", "s1", "s2", "s7", "s0"])
        self.assertEqual([grouped_jpeg_v04(q) for q in (75, 79, 80, 83, 84, 87, 88, 91, 92, 95)],
                         ["b0", "b0", "b1", "b1", "b2", "b2", "b3", "b3", "b4", "b4"])
        for low in range(85, 92):
            self.assertEqual({conditional_jpeg_v05(q, low) for q in range(low, 96)}, {f"b{i}" for i in range(5)})

    def test_family_ecdf_crossing_example_is_exact_and_deterministic(self):
        thresholds = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
        a = ecdf_profile([Fraction(1, 5), Fraction(4, 5)], thresholds)
        b = ecdf_profile([Fraction(2, 5), Fraction(3, 5)], thresholds)
        self.assertEqual(a, (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)))
        self.assertEqual(b, (Fraction(0), Fraction(1, 2), Fraction(1)))
        # Lower ECDF at the first differing (lowest) threshold is better.
        self.assertLess(b, a)

    def test_feature_ownership_and_rational_thresholds(self):
        components = make_components({f"c{i}" for i in range(30, 37)})
        units = make_coverage_units(components)
        self.assertEqual(len({c.feature_id for c in components}), len(components))
        self.assertEqual(len(components), 38)
        self.assertEqual({c.family for c in components}, {"puzzle_composition", "geometry", "illumination", "quality", "composite_control"})
        self.assertEqual(len({u.unit_id for u in units}), len(units))
        self.assertEqual({Fraction(7, 8), Fraction(1, 9), Fraction(1, 5)}.issubset(set(mathematical_thresholds(units))), True)
        rotation = [u for u in units if u.component_id == "geometry.v01.rotation.angle"]
        self.assertEqual({u.layer for u in rotation}, {1, 2})
        self.assertEqual({b for u in rotation for b in u.bins}, {f"b{i}" for i in range(5)})
        self.assertEqual(set(rotation[0].bins).isdisjoint(rotation[1].bins), True)
        self.assertTrue(all(u.layer == 4 for u in units if u.family == "composite_control"))
        self.assertTrue(all(u.layer == 3 for u in units if u.component_id.startswith("geometry.v02.perspective.")))

    def test_greedy_and_same_font_swaps_preserve_count_quotas_and_objective(self):
        bins = ("x", "y")
        components = [
            Component("puzzle.clue_count", "puzzle_composition", bins),
            Component("geometry.sample", "geometry", bins),
            Component("illumination.sample", "illumination", bins),
            Component("quality.sample", "quality", bins),
            Component("composite_control.sample", "composite_control", bins),
        ]
        thresholds = (Fraction(0), Fraction(1, 2), Fraction(1))
        candidates = {}
        entries = (("a", "roboto", "x"), ("b", "roboto", "y"), ("c", "liberation_serif", "x"), ("d", "liberation_serif", "y"))
        for puzzle_id, font, bin_id in entries:
            candidates[puzzle_id] = Candidate(puzzle_id, font, 30, "0"*81, puzzle_id*64, {c.feature_id: bin_id for c in components})
        quotas = {"roboto": 1, "liberation_serif": 1}
        units = make_coverage_units(components)
        chosen = greedy_select(candidates, units, thresholds, quotas, 2)
        from src.select_stage4c_pilot import profile_score
        score_before = profile_score(set(chosen), candidates, units, thresholds)
        refined, _ = same_font_swap_refine(chosen, candidates, units, thresholds)
        score_after = profile_score(set(refined), candidates, units, thresholds)
        self.assertEqual(len(refined), 2)
        self.assertEqual(len(set(refined)), 2)
        self.assertGreaterEqual(score_after, score_before)
        self.assertEqual(sum(candidates[pid].font_id == "roboto" for pid in refined), 1)
        self.assertEqual(sum(candidates[pid].font_id == "liberation_serif" for pid in refined), 1)


if __name__ == "__main__":
    unittest.main()
