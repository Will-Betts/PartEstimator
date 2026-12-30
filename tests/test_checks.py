"""The manufacturability checks that read the flat's geometry: bend reliefs,
corner reliefs, cuts in and near the bend zone, interrupted and short bends;
plus severities and the grain-aware radius check.

Each case draws a small flat by hand (mm), so what the check is looking at is
plain: one bend along X at y = 50, t = 2, R = 2, its developed zone 4 wide
(y 48..52); the base flange below it, the leg above.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from partestimator.smt.checks import CAUTION, ERROR, counts, find_problems
from partestimator.smt.config import UnfoldOptions
from partestimator.smt.model2d import Flat2D

from tests import synthetic

GEOMETRIC = {"no_relief", "shallow_relief", "corner_relief", "cut_in_bend",
             "interrupted", "short_segment", "near_cut"}


def rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)


def poly(*pts):
    return np.array(pts, float)


def one_bend_part():
    part = synthetic.u_channel()
    keep = min(part.bends)
    part.bends = {keep: part.bends[keep]}
    b = part.bends[keep]
    b.flat_width = 4.0
    b.r_actual = 0.0
    return part, keep


def flat(flanges, strips, lines, holes=()):
    f = Flat2D(flange_loops=list(flanges), strips=list(strips),
               hole_loops=list(holes), bend_lines=list(lines))
    pts = f.all_points()
    f.bbox_min, f.bbox_max = pts.min(axis=0), pts.max(axis=0)
    return f


def codes(part, fl, opts=None):
    opts = opts or UnfoldOptions(material="CRS")
    return [(f.severity, f.code) for f in find_problems(part, opts, fl)
            if f.code in GEOMETRIC]


class TestBendEnds(unittest.TestCase):
    def setUp(self):
        self.part, self.bid = one_bend_part()
        self.line = (np.array([0.0, 50.0]), np.array([100.0, 50.0]), self.bid, 1)
        self.strip = rect(0, 48, 100, 52)

    def test_bend_ending_at_an_edge_is_fine(self):
        fl = flat([rect(0, 0, 100, 48), rect(0, 52, 100, 80)], [self.strip], [self.line])
        self.assertEqual(codes(self.part, fl), [])

    def test_flange_running_past_the_bend_with_no_relief(self):
        fl = flat([rect(-20, 0, 120, 48), rect(0, 52, 100, 80)], [self.strip], [self.line])
        self.assertEqual(codes(self.part, fl), [(ERROR, "no_relief")] * 2)

    def base_with_reliefs(self, depth, width=3.0):
        y = 48.0 - depth
        return poly((-20, 0), (120, 0), (120, 48), (100 + width, 48), (100 + width, y),
                    (100, y), (100, 48), (0, 48), (0, y), (-width, y), (-width, 48),
                    (-20, 48))

    def test_deep_enough_relief(self):
        fl = flat([self.base_with_reliefs(4.0), rect(0, 52, 100, 80)], [self.strip],
                  [self.line])
        self.assertEqual(codes(self.part, fl), [])

    def test_shallow_relief(self):
        fl = flat([self.base_with_reliefs(1.0), rect(0, 52, 100, 80)], [self.strip],
                  [self.line])
        self.assertEqual(codes(self.part, fl), [(CAUTION, "shallow_relief")] * 2)


class TestEdgeFeaturesAreNotReliefProblems(unittest.TestCase):
    """Chamfers and fillets at the ends of a bend: material that tapers off
    or only flares the outline a little is not a flange the bend tears from."""

    def setUp(self):
        self.part, self.bid = one_bend_part()
        self.line = (np.array([0.0, 50.0]), np.array([100.0, 50.0]), self.bid, 1)
        self.strip = rect(0, 48, 100, 52)

    @staticmethod
    def arc(c, r, a0, a1, n=12):
        t = np.radians(np.linspace(a0, a1, n))
        return [(c[0] + r * math.cos(x), c[1] + r * math.sin(x)) for x in t]

    def test_end_chamfered_across_the_zone(self):
        fl = flat([rect(0, 0, 100, 48), poly((0, 52), (96, 52), (96, 80), (0, 80))],
                  [poly((0, 48), (100, 48), (96, 52), (0, 52))], [self.line])
        self.assertEqual(codes(self.part, fl), [])

    def test_flange_filleted_into_the_bend(self):
        base = poly(*([(0, 0), (103, 0), (103, 45)]
                      + self.arc((103, 48), 3, 270, 180) + [(0, 48)]))
        fl = flat([base, rect(0, 52, 100, 80)], [self.strip], [self.line])
        self.assertEqual(codes(self.part, fl), [])

    def test_flange_chamfered_into_the_bend(self):
        base = poly((0, 0), (103, 0), (103, 45), (100, 48), (0, 48))
        fl = flat([base, rect(0, 52, 100, 80)], [self.strip], [self.line])
        self.assertEqual(codes(self.part, fl), [])

    def test_tab_flaring_out_from_the_bend(self):
        # The leg widens from the tangent line at 30° off square.
        leg = poly((0, 52), (100, 52), (116, 80), (-16, 80))
        fl = flat([rect(0, 0, 100, 48), leg], [self.strip], [self.line])
        self.assertEqual(codes(self.part, fl), [])

    def test_long_bend_ending_flush(self):
        L = 1500.0
        line = (np.array([0.0, 50.0]), np.array([L, 50.0]), self.bid, 1)
        fl = flat([rect(0, 0, L, 48), rect(0, 52, L, 80)], [rect(0, 48, L, 52)], [line])
        self.assertEqual(codes(self.part, fl), [])

    def test_flange_running_on_is_still_an_error(self):
        # Filleted where it meets the bend, but the base carries on 20 mm.
        base = poly(*([(-20, 0), (120, 0), (120, 48)]
                      + [(100.0, 48.0), (0.0, 48.0)] + [(-20, 48)]))
        fl = flat([base, rect(0, 52, 100, 80)], [self.strip], [self.line])
        self.assertEqual(codes(self.part, fl), [(ERROR, "no_relief")] * 2)


class TestAlongTheBend(unittest.TestCase):
    def setUp(self):
        self.part, self.bid = one_bend_part()
        self.line = (np.array([0.0, 50.0]), np.array([100.0, 50.0]), self.bid, 1)
        self.flanges = [rect(0, 0, 100, 48), rect(0, 52, 100, 80)]

    def test_hole_in_the_bend_zone(self):
        # The strip carries the hole as an inner loop (even-odd).
        fl = flat(self.flanges, [rect(0, 48, 100, 52), rect(40, 49, 44, 51)], [self.line])
        found = find_problems(self.part, UnfoldOptions(material="CRS"), fl)
        cut = [f for f in found if f.code == "cut_in_bend"]
        self.assertEqual(len(cut), 1)
        self.assertEqual(cut[0].severity, ERROR)
        self.assertAlmostEqual(cut[0].xy[0], 40.0, delta=1.0)

    def slotted(self, x0, x1, depth=6.0):
        base = poly((0, 0), (100, 0), (100, 48), (x1, 48), (x1, 48 - depth),
                    (x0, 48 - depth), (x0, 48), (0, 48))
        leg = poly((0, 52), (x0, 52), (x0, 52 + depth), (x1, 52 + depth), (x1, 52),
                   (100, 52), (100, 80), (0, 80))
        return [base, leg], [rect(0, 48, x0, 52), rect(x1, 48, 100, 52)]

    def test_slot_across_the_bend_interrupts_it(self):
        flanges, strips = self.slotted(45, 55)
        self.assertEqual(codes(self.part, flat(flanges, strips, [self.line])),
                         [(CAUTION, "interrupted")])

    def test_short_segment(self):
        flanges, strips = self.slotted(8, 14)
        got = codes(self.part, flat(flanges, strips, [self.line]))
        self.assertIn((CAUTION, "short_segment"), got)
        self.assertEqual(got.count((CAUTION, "short_segment")), 1)

    def test_slot_relief_too_shallow_at_the_segment_ends(self):
        flanges, strips = self.slotted(45, 55, depth=0.0 + 1e-9)
        got = codes(self.part, flat(flanges, strips, [self.line]))
        self.assertIn((ERROR, "no_relief"), got)

    def test_notch_near_the_bend(self):
        leg = poly((0, 52), (100, 52), (100, 80), (50, 80), (50, 54), (40, 54),
                   (40, 80), (0, 80))
        fl = flat([self.flanges[0], leg], [rect(0, 48, 100, 52)], [self.line])
        found = [f for f in find_problems(self.part, UnfoldOptions(material="CRS"), fl)
                 if f.code == "near_cut"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].severity, CAUTION)
        self.assertTrue(40.0 <= found[0].xy[0] <= 50.0)

    def test_notch_clear_of_the_bend(self):
        leg = poly((0, 52), (100, 52), (100, 80), (50, 80), (50, 70), (40, 70),
                   (40, 80), (0, 80))
        fl = flat([self.flanges[0], leg], [rect(0, 48, 100, 52)], [self.line])
        self.assertEqual(codes(self.part, fl), [])

    def test_clearance_is_a_setting(self):
        leg = poly((0, 52), (100, 52), (100, 80), (50, 80), (50, 60), (40, 60),
                   (40, 80), (0, 80))
        fl = flat([self.flanges[0], leg], [rect(0, 48, 100, 52)], [self.line])
        self.assertEqual(codes(self.part, fl), [])                 # 2t + R = 6
        wide = UnfoldOptions(material="CRS", cut_clearance_t=4.0)  # 4t + R = 10
        self.assertEqual(codes(self.part, fl, wide), [(CAUTION, "near_cut")])


class TestCorners(unittest.TestCase):
    """Two bends off a square base, along its top and right edges."""

    def setUp(self):
        part = synthetic.u_channel()
        ids = sorted(part.bends)
        for i in ids:
            part.bends[i].flat_width = 4.0
        self.part, self.ids = part, ids
        self.lines = [(np.array([0.0, 102.0]), np.array([100.0, 102.0]), ids[0], 1),
                      (np.array([102.0, 0.0]), np.array([102.0, 100.0]), ids[1], 1)]
        self.strips = [rect(0, 100, 100, 104), rect(100, 0, 104, 100)]
        self.legs = [rect(0, 104, 100, 130), rect(104, 0, 130, 100)]

    def test_relieved_corner(self):
        fl = flat([rect(0, 0, 100, 100)] + self.legs, self.strips, self.lines)
        self.assertEqual(codes(self.part, fl), [])

    def test_corner_with_no_relief(self):
        base = rect(0, 0, 100, 100)
        fl = flat([base, rect(100, 100, 104, 104)] + self.legs, self.strips, self.lines)
        found = [f for f in find_problems(self.part, UnfoldOptions(material="CRS"), fl)
                 if f.code in GEOMETRIC]
        self.assertEqual([(f.severity, f.code) for f in found], [(ERROR, "corner_relief")])
        self.assertEqual(set(found[0].bends), set(self.ids[:2]))
        self.assertAlmostEqual(found[0].xy[0], 102.0, delta=0.5)
        self.assertAlmostEqual(found[0].xy[1], 102.0, delta=0.5)


class TestSeverityAndGrain(unittest.TestCase):
    def test_errors_sort_first_and_count(self):
        part, bid = one_bend_part()
        line = (np.array([0.0, 50.0]), np.array([100.0, 50.0]), bid, 1)
        fl = flat([rect(-20, 0, 120, 48), rect(0, 52, 100, 80)], [rect(0, 48, 100, 52)],
                  [line])
        found = find_problems(part, UnfoldOptions(material="CRS"), fl)
        sev = [f.severity for f in found]
        self.assertEqual(sev, sorted(sev, key=lambda s: s != ERROR))
        e, c = counts(found)
        self.assertGreaterEqual(e, 2)
        self.assertEqual(e + c, len(found))

    def _grain_case(self, grain_deg):
        part, bid = one_bend_part()
        line = (np.array([0.0, 50.0]), np.array([100.0, 50.0]), bid, 1)
        fl = flat([rect(0, 0, 100, 48), rect(0, 52, 100, 80)], [rect(0, 48, 100, 52)],
                  [line])
        b = part.bends[bid]
        from partestimator.smt.materials import get_material

        lo, hi = get_material("CRS").min_radius_t
        b.r_actual = (lo + hi) / 2.0 * b.thickness            # fine across, not with
        part.flat_rotation = 0.0
        opts = UnfoldOptions(material="CRS", grain_deg=grain_deg)
        return [f for f in find_problems(part, opts, fl) if f.code == "radius_grain"]

    def test_grain_unknown_is_a_caution(self):
        if self._skip_if_equal():
            return
        found = self._grain_case(None)
        self.assertEqual([f.severity for f in found], [CAUTION])

    def test_bend_with_the_grain_is_an_error(self):
        if self._skip_if_equal():
            return
        found = self._grain_case(0)                            # grain along X = the bend
        self.assertEqual([f.severity for f in found], [ERROR])
        self.assertIn("WITH the grain", found[0].text)

    def test_bend_across_the_grain_is_fine(self):
        if self._skip_if_equal():
            return
        self.assertEqual(self._grain_case(90), [])

    def test_grain_at_45_crosses_every_bend(self):
        if self._skip_if_equal():
            return
        self.assertEqual(self._grain_case(45), [])

    def test_a_gentle_bend_warns_that_its_radius_opens(self):
        part, bid = one_bend_part()
        line = (np.array([0.0, 50.0]), np.array([100.0, 50.0]), bid, 1)
        fl = flat([rect(0, 0, 100, 48), rect(0, 52, 100, 80)], [rect(0, 48, 100, 52)],
                  [line])
        b = part.bends[bid]
        b.r_actual = 12.0 * b.thickness
        opts = UnfoldOptions(material="Aluminum 6061-T6")
        found = [f for f in find_problems(part, opts, fl) if f.code == "springback"]
        self.assertEqual([f.severity for f in found], [CAUTION])
        self.assertIn("Overbend to", found[0].text)
        b.r_actual = 1.0 * b.thickness
        self.assertFalse([f for f in find_problems(part, opts, fl)
                          if f.code == "springback"])
        opts.springback_auto = False
        b.r_actual = 12.0 * b.thickness
        self.assertFalse([f for f in find_problems(part, opts, fl)
                          if f.code == "springback"])

    def _skip_if_equal(self):
        from partestimator.smt.materials import get_material

        lo, hi = get_material("CRS").min_radius_t
        if not hi > lo:
            self.skipTest("CRS has one minimum radius for both directions")
        return False


class TestReport(unittest.TestCase):
    def test_report_lists_severity(self):
        from partestimator.smt.report import build_report
        from partestimator.smt.unfold import assign_allowances
        from tests.test_report import _with_flat

        part = _with_flat(synthetic.u_channel())
        opts = UnfoldOptions(material="CRS", press_capacity_t=0.001)
        assign_allowances(part, opts)
        rep = build_report(part, opts)
        self.assertTrue(rep.findings)
        self.assertEqual(rep.warnings, [f.text for f in rep.findings])
        text = rep.to_text()
        self.assertIn("ERROR", text)
        self.assertRegex(text, r"WARNINGS  \(\d+ error\(s\), \d+ caution\(s\)\)")
        d = rep.to_dict()
        self.assertEqual(d["findings"][0]["severity"], "error")
        self.assertTrue(math.isfinite(len(d["findings"])))


if __name__ == "__main__":
    unittest.main()


class TestReliefAtTheFormedRadius(unittest.TestCase):
    """A relief is judged against the zone the bend really forms: formed at a
    bigger radius than the CAD's, its tangent lines are further out by the
    change in setback, (R formed - R CAD) * tan(angle / 2)."""

    def setUp(self):
        self.part, self.bid = one_bend_part()
        b = self.part.bends[self.bid]
        b.thickness = self.part.thickness = 1.5
        b.r_inner = 1.5
        b.angle = math.pi / 2
        line = (np.array([0.0, 50.0]), np.array([100.0, 50.0]), self.bid, 1)
        # The base carries on 20 mm past the bend's end, with a relief slot
        # 2 mm wide running 3 mm (2t) past the strip.
        base = poly((-20, 0), (120, 0), (120, 45), (102, 45), (102, 48), (100, 48),
                    (0, 48), (-2, 48), (-2, 45), (-20, 45))
        self.fl = flat([base, rect(0, 52, 100, 80)], [rect(0, 48, 100, 52)], [line])

    def test_deep_enough_at_the_cad_radius(self):
        self.assertEqual(codes(self.part, self.fl), [])

    def test_too_shallow_formed_at_a_bigger_radius(self):
        from partestimator.smt.checks import find_problems, zone_growth

        b = self.part.bends[self.bid]
        b.r_actual, b.radius_source = 5.5, "tool"        # 4 mm more: 4 mm per side
        self.assertAlmostEqual(zone_growth(b), 4.0, places=6)
        found = [f for f in find_problems(self.part, UnfoldOptions(material="CRS"), self.fl)
                 if f.code == "no_relief"]
        self.assertEqual(len(found), 2)
        self.assertIn("wider than modeled", found[0].text)
        self.assertIn("further than now", found[0].text)

    def test_a_smaller_radius_needs_no_more(self):
        from partestimator.smt.checks import zone_growth

        b = self.part.bends[self.bid]
        b.r_actual = 1.0
        self.assertEqual(zone_growth(b), 0.0)
        self.assertEqual(codes(self.part, self.fl), [])

    def test_relief_stopping_at_the_zone_says_so(self):
        from partestimator.smt.checks import find_problems

        line = (np.array([0.0, 50.0]), np.array([100.0, 50.0]), self.bid, 1)
        base = rect(-20, 0, 120, 48)                    # cut only to the tangent line
        fl = flat([base, rect(0, 52, 100, 80)], [rect(0, 48, 100, 52)], [line])
        found = [f for f in find_problems(self.part, UnfoldOptions(material="CRS"), fl)
                 if f.code == "no_relief"]
        self.assertTrue(found)
        self.assertIn("stops right at the edge of the bend zone", found[0].text)
