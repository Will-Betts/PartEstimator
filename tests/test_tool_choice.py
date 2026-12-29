"""Which punch and die the auto-pick chooses: the worked example of 30° and
90° tooling and different tip radii.

Mild steel 0.060 in thick, 90° bends (included 90°, 2° springback margin, so
dies up to 88°), match tolerance 0.030 in. CRS air-bends a natural radius of
0.156 V: 0.059 in in a 0.375 V, 0.078 in in a 0.500 V. Sharp-bend limit
0.63t = 0.038 in.
"""
from __future__ import annotations

import math
import unittest

from partestimator.smt.checks import find_problems
from partestimator.smt.config import UnfoldOptions
from partestimator.smt.materials import get_material
from partestimator.smt.model2d import recompute
from partestimator.smt.recommend import recommend
from partestimator.smt.tooling import (Die, Library, Punch, Rules, auto_assign,
                                       candidates, needs_acute, pair_cautions)

from tests import synthetic

IN = 25.4
T = 0.060 * IN


def lib():
    return Library(
        [Punch("P010-30", 0.010 * IN, 30), Punch("P030-88", 0.030 * IN, 88),
         Punch("P062-88", 0.062 * IN, 88), Punch("P125-88", 0.125 * IN, 88)],
        [Die("V375-88", 0.375 * IN, 88), Die("V500-88", 0.500 * IN, 88),
         Die("V500-30", 0.500 * IN, 30)])


def bend(r_in, angle_deg=90.0):
    part = synthetic.u_channel()
    b = part.bends[min(part.bends)]
    b.thickness, b.r_inner, b.angle = T, r_in * IN, math.radians(angle_deg)
    return b


RULES = Rules(tol_mm=0.030 * IN)
CRS = get_material("CRS")


def best(b, library=None):
    cs = [c for c in candidates(b, library or lib(), None, CRS, "air", RULES)
          if c.pickable and c.in_range]
    return cs[0] if cs else None


class TestWorkedExample(unittest.TestCase):
    def test_radius_0078_takes_the_062_tip_in_the_half_inch_die(self):
        c = best(bend(0.078))
        self.assertEqual(c.pair.name, "P062-88 / V500-88")
        self.assertAlmostEqual(c.radius / IN, 0.078, places=3)

    def test_radius_0062_takes_the_062_tip_in_the_375_die(self):
        self.assertEqual(best(bend(0.062)).pair.name, "P062-88 / V375-88")

    def test_sharp_tips_are_never_picked(self):
        b = bend(0.078)
        for c in candidates(b, lib(), None, CRS, "air", RULES):
            if c.pair.punch.name in ("P010-30", "P030-88"):
                self.assertFalse(c.pickable, c.pair.name)
                self.assertTrue(any("sharp bend" in x for x in c.cautions))

    def test_acute_tooling_kept_for_bends_that_need_it(self):
        b90 = bend(0.078)
        self.assertFalse(needs_acute(b90, RULES))
        acute = [c for c in candidates(b90, lib(), None, CRS, "air", RULES)
                 if "V500-30" in c.pair.name]
        self.assertTrue(all(not c.pickable for c in acute))
        # A 125° bend (55° included) needs acute tooling: the 30° die is fine.
        b125 = bend(0.078, 125.0)
        self.assertTrue(needs_acute(b125, RULES))
        gn = Library([Punch("P062-30", 0.062 * IN, 30)], [Die("V500-30", 0.5 * IN, 30)])
        self.assertEqual(best(b125, gn).pair.name, "P062-30 / V500-30")

    def test_tip_fit_beats_a_shared_setup(self):
        # Another bend already uses the 0.040 tip; for R0.078 the 0.062 tip is
        # the better fit and wins anyway.
        part = synthetic.u_channel()
        ids = sorted(part.bends)
        for bid in ids:
            b = part.bends[bid]
            b.thickness, b.angle = T, math.radians(90)
        part.bends[ids[0]].r_inner = 0.040 * IN      # only the 0.040 tip fits
        part.bends[ids[1]].r_inner = 0.078 * IN
        library = Library([Punch("P040", 0.040 * IN), Punch("P062", 0.062 * IN)],
                          [Die("V250", 0.250 * IN), Die("V500", 0.500 * IN)])
        auto_assign(part, library, CRS, "air", Rules(tol_mm=0.030 * IN, vt_min=4.0))
        self.assertEqual(part.bends[ids[1]].tool.punch.name, "P062")

    def test_hand_picked_sharp_punch_is_a_caution(self):
        part = synthetic.u_channel()
        opts = UnfoldOptions(material="CRS", tooling=lib(), radius_match_tol=0.030 * IN)
        for b in part.bends.values():
            b.thickness = part.thickness = T
            b.r_inner = 0.078 * IN
        b = part.bends[min(part.bends)]
        b.tool = next(p for p in lib().pairs() if p.name == "P030-88 / V500-88")
        recompute(part, opts)
        f = [f for f in find_problems(part, opts) if f.code == "tool_caution"]
        self.assertTrue(f)
        self.assertIn("sharp bend", f[0].text)
        self.assertEqual(pair_cautions(b, b.tool, Rules(), "bottoming"), [])

    def test_recommendations_obey_the_same_rules(self):
        b = bend(0.078)
        recs = recommend(b, Library([Punch("P010-30", 0.010 * IN, 30)], []), None, CRS,
                         "air", RULES, "in")
        self.assertTrue(recs)
        for r in recs:
            self.assertGreaterEqual(r.pair.punch.tip_radius, 0.63 * T - 1e-9)
            self.assertGreaterEqual(r.pair.die.angle, 75.0)
            self.assertNotEqual(r.pair.punch.name, "P010-30")


if __name__ == "__main__":
    unittest.main()
