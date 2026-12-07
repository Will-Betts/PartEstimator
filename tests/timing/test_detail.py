"""The detail term (cycle_time.detail_minutes): small faces cost a pass each,
which area-based finishing misses; and the two tuning dials that set it.

Pure Python and numpy, so it runs in the light CI environment.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from partestimator.machining import tuning
from partestimator.machining.geometry import cycle_time as ct
from partestimator.machining.geometry import shop

from .support import FakeHole, prismatic_features
from .test_deep_tune import TABLE, shop_parts

AL, SS = "Aluminum 6061-T6", "Stainless 304"
ONE_STEP = {"detail_edge_length_in": 22.0, "detail_region_count": 8}
TWENTY_STEPS = {"detail_edge_length_in": 60.0, "detail_region_count": 46}


def estimate(profile, material=AL, tolerance=None, **feats):
    holes = [FakeHole.inches(0.25, 0.75)] * 4
    return ct.estimate_cycle_time(prismatic_features(hole_count=4, **feats), {"holes": holes},
                                  TABLE, material=material, finish_uin=63.0,
                                  removal_type="mill", profile=profile, tolerance_in=tolerance)


def term(est):
    return next((t for t in est.terms if t.name == ct.DETAIL_TERM), None)


class TestDetailTerm(unittest.TestCase):
    def setUp(self):
        self.base = shop.load_profile()
        self.on = tuning._profile_with(self.base, {"detail_edge_s_per_in": 1.5,
                                                   "detail_face_s": 6.0})

    def test_off_as_shipped(self):
        self.assertEqual(self.base.get("detail_edge_s_per_in", -1), 0.0)
        self.assertEqual(self.base.get("detail_face_s", -1), 0.0)
        plain = estimate(self.base)
        same = estimate(self.base, **TWENTY_STEPS)
        self.assertIsNone(term(same))
        self.assertAlmostEqual(same.door_to_door_minutes, plain.door_to_door_minutes)

    def test_many_small_steps_cost_more_than_one_large(self):
        one, many = term(estimate(self.on, **ONE_STEP)), term(estimate(self.on, **TWENTY_STEPS))
        self.assertAlmostEqual(one.minutes, (22 * 1.5 + 8 * 6.0) / 60)
        self.assertAlmostEqual(many.minutes, (60 * 1.5 + 46 * 6.0) / 60)
        self.assertEqual(many.quantity, 60.0)
        self.assertIn("46 face regions", many.detail)

    def test_an_older_capture_charges_nothing(self):
        self.assertIsNone(term(estimate(self.on)))
        self.assertIsNone(ct.detail_minutes(TWENTY_STEPS, None))

    def test_it_is_finishing(self):
        """Slower in a harder material, slower at a tight tolerance, no
        rapid allowance on top (its seconds per region are the moves)."""
        al = estimate(self.on, **TWENTY_STEPS)
        prof = tuning._profile_with(self.on, {"machinability_stainless": 2.0,
                                              "tolerance_factor_001in": 1.5})
        ss = estimate(prof, material=SS, tolerance=0.001, **TWENTY_STEPS)
        self.assertAlmostEqual(term(ss).minutes, term(al).minutes * 2.0 * 1.5)
        off = estimate(self.base, **TWENTY_STEPS)
        self.assertAlmostEqual(al.rapid_minutes, off.rapid_minutes)
        self.assertGreater(al.machine_cycle_minutes, off.machine_cycle_minutes)


def detailed_parts(truth, n, seed):
    """Varied parts, each with its own amount of detail."""
    rng = np.random.default_rng(seed)
    parts = shop_parts(truth, n, rng, noise=0.0)
    for p in parts:
        regions = int(rng.integers(6, 300))
        p.features["detail_region_count"] = regions
        p.features["detail_edge_length_in"] = regions * float(rng.uniform(0.3, 1.5))
        p.measured = (tuning.estimate(p, TABLE, truth).door_to_door_minutes
                      * float(np.exp(rng.normal(0, 0.03))))
        p.entry.measured_min = p.measured
    return parts


class TestTuning(unittest.TestCase):
    def setUp(self):
        self.base = shop.load_profile()

    def test_the_dials(self):
        for key in ("detail_edge_s_per_in", "detail_face_s"):
            k = tuning.KNOB_BY_KEY[key]
            self.assertTrue(k.additive)
            self.assertEqual(k.group, "Finishing")
            self.assertTrue(k.usable(self.base))
            self.assertEqual(k.value(self.base, 2.0), 2.0)

    def test_a_shop_slow_on_detail_is_found(self):
        truth = tuning._profile_with(self.base, {"detail_edge_s_per_in": 2.0})
        parts = detailed_parts(truth, 30, 4)
        fit = tuning.fit(parts, TABLE, self.base, ["detail_edge_s_per_in"], cross_check=False)
        got = fit.values()["detail_edge_s_per_in"]
        self.assertTrue(math.isclose(got, 2.0, rel_tol=0.15), got)
        self.assertLess(fit.after.log_sd, 0.3 * fit.before.log_sd)

    def test_the_deep_tune_considers_them(self):
        truth = tuning._profile_with(self.base, {"detail_face_s": 12.0})
        parts = detailed_parts(truth, 24, 5)
        keys = {k.key for k in tuning.candidate_knobs(parts, self.base)}
        self.assertIn("detail_face_s", keys)
        self.assertIn("detail_edge_s_per_in", keys)
        fit = tuning.deep_fit(parts, TABLE, self.base, nested=False)
        got = fit.values()
        self.assertGreater(got.get("detail_face_s", 0.0) + 5 * got.get("detail_edge_s_per_in", 0.0),
                           4.0)
        self.assertLess(fit.after.log_sd, 0.5 * fit.before.log_sd)

    def test_diagnose_judges_detail_on_the_parts_that_have_it(self):
        truth = tuning._profile_with(self.base, {"detail_face_s": 15.0})
        parts = detailed_parts(truth, 24, 6)
        for p in parts[:8]:                          # captured by an older version
            del p.features["detail_region_count"], p.features["detail_edge_length_in"]
        fit = tuning.fit(parts, TABLE, self.base, ["calibrate_overall"], cross_check=False)
        findings = tuning.diagnose(parts, fit.parts, TABLE, self.base)
        text = " ".join(f.text for f in findings)
        self.assertIn("face regions", text)
        self.assertIn("Detail, per face region", text)


if __name__ == "__main__":
    unittest.main()
