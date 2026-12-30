"""Springback per bend (smt/springback.py), the die reach that uses it, and
the grain options: 45 degrees, and the arrow on the flat."""
from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from partestimator.smt import orient
from partestimator.smt.materials import MATERIALS, get_material
from partestimator.smt.springback import estimate, for_bend, measured_for
from partestimator.smt.tooling import Die, Punch, Rules, ToolPair, pair_problems

CRS = get_material("CRS")
AL5052 = get_material("AL5052")
T6 = get_material("Aluminum 6061-T6")
SS304 = get_material("Stainless 304")


def sb(mat, r_t=1.3, t=2.0, deg=90.0, method="air", **kw):
    return estimate(mat, t, r_t * t, deg, method, **kw)


class TestEstimate(unittest.TestCase):
    def test_every_sheet_material_has_what_it_needs(self):
        for name, m in MATERIALS.items():
            self.assertTrue(m.yield_mpa and m.modulus_mpa, name)
            self.assertLess(m.yield_mpa, m.uts + 1e-9, name)

    def test_published_ranges_at_a_sharp_air_bend(self):
        for mat, lo, hi in ((CRS, 1.0, 2.0), (AL5052, 2.0, 3.0), (SS304, 2.0, 3.0),
                            (T6, 3.0, 5.0)):
            got = sb(mat).angle_deg
            self.assertTrue(lo <= got <= hi, (mat.name, got))

    def test_a_gentler_radius_springs_back_more(self):
        self.assertGreater(sb(CRS, r_t=6.0).angle_deg, sb(CRS, r_t=1.0).angle_deg + 1.0)
        big = sb(AL5052, r_t=9.0)
        self.assertGreater(big.r_released, big.r_loaded * 1.03)

    def test_aluminum_more_than_mild_steel(self):
        self.assertGreater(sb(AL5052).angle_deg, sb(CRS).angle_deg)

    def test_in_proportion_to_the_angle(self):
        self.assertAlmostEqual(sb(CRS, deg=45.0).angle_deg, sb(CRS).angle_deg / 2, delta=0.05)

    def test_method(self):
        air = sb(CRS).angle_deg
        self.assertLess(sb(CRS, method="bottoming").angle_deg, 0.5 * air)
        self.assertEqual(sb(CRS, method="coining").angle_deg, 0.0)

    def test_with_the_grain_a_little_more(self):
        across, along = sb(CRS, grain_cos=0.0).angle_deg, sb(CRS, grain_cos=1.0).angle_deg
        self.assertGreater(along, across)
        self.assertLess(along, across * 1.1)

    def test_measured_wins_and_scales_with_the_angle(self):
        got = sb(CRS, deg=45.0, measured_deg=3.0)
        self.assertTrue(got.measured)
        self.assertAlmostEqual(got.angle_deg, 1.5)
        self.assertEqual(measured_for(CRS, {"CRS": 2.5}), 2.5)
        self.assertIsNone(measured_for(CRS, {"Stainless 304": 2.5}))

    def test_too_gentle_to_take_a_set(self):
        self.assertTrue(sb(T6, r_t=400.0).takes_no_set)

    def test_for_bend_reads_the_bend(self):
        b = SimpleNamespace(id=1, thickness=2.0, r_actual_or_cad=2.6,
                            angle=math.radians(90.0))
        self.assertAlmostEqual(for_bend(b, CRS, "air").angle_deg, sb(CRS).angle_deg)


class TestDieReach(unittest.TestCase):
    def _bend(self):
        return SimpleNamespace(id=1, thickness=2.0, r_inner=2.6, r_actual_or_cad=2.6,
                               angle=math.radians(90.0), length_envelope=0.0,
                               length_material=0.0, flange_a=0, flange_b=1)

    def test_no_material_keeps_the_fixed_margin(self):
        self.assertEqual(Rules().margin(self._bend()), 2.0)

    def test_stainless_needs_more_than_an_88_degree_die(self):
        pair = ToolPair(Punch("P", 2.6, 86), Die("D", 16.0, 88))
        fixed = Rules(vt_min=1, vt_max=50)
        est = Rules(vt_min=1, vt_max=50, material=T6)
        self.assertFalse(any("cannot reach" in p for p in
                             pair_problems(self._bend(), pair, None, T6, fixed)))
        self.assertTrue(any("cannot reach" in p for p in
                            pair_problems(self._bend(), pair, None, T6, est)))

    def test_the_estimate_can_be_switched_off(self):
        r = Rules(material=T6, springback_auto=False)
        self.assertEqual(r.margin(self._bend()), 2.0)
        r = Rules(material=T6, springback_auto=False, springback_measured=(("Aluminum 6061-T6", 5.0),))
        self.assertAlmostEqual(r.margin(self._bend()), 5.0)

    def test_rules_from_options_carry_the_material(self):
        from partestimator.smt.config import UnfoldOptions

        r = Rules.from_opts(UnfoldOptions(material="Stainless 304"))
        self.assertEqual(r.material.name, "Stainless 304")
        self.assertGreater(r.margin(self._bend()), 2.0)


class TestGrain45(unittest.TestCase):
    RECT = np.array([(0, 0), (100, 0), (100, 40), (0, 40)], float)

    def test_the_blank_stays_square_to_the_drawing(self):
        a = orient.choose_angle(self.RECT, grain_deg=45)
        self.assertAlmostEqual(math.remainder(a, math.pi / 2), 0.0, places=9)

    def test_settings_keep_measured_springback(self):
        import json
        import os
        import tempfile

        from partestimator.settings import Settings

        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"springback_measured": {"CRS": 1.5, "bad": "x", "big": 99},
                           "springback_auto": False}, fh)
            s = Settings.load(path)
            self.assertEqual(s.springback_measured, {"CRS": 1.5})
            self.assertFalse(s.springback_auto)
            rules = s.tooling_rules()
            self.assertEqual(rules["springback_measured"], {"CRS": 1.5})
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
