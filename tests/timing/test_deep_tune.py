"""The shop factors (machinability, tolerance, per-part overhead) and the deep
tune in machining/tuning.py.

Pure Python and numpy, so it runs in the light CI environment.
"""
from __future__ import annotations

import contextlib
import io
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from partestimator.machining import tuning
from partestimator.machining.geometry import cycle_time as ct
from partestimator.machining.geometry import shop
from partestimator.machining.geometry.rates import RateTable

from .support import FakeHole, make_table, prismatic_features

AL, AL2, SS, ST = "Aluminum 6061-T6", "Aluminum 7075-T6", "Stainless 304", "Steel 1018"


def table_for(*materials) -> RateTable:
    rows = []
    for m in materials:
        rows += make_table(material=m).rows
    return RateTable(rows)


TABLE = table_for(AL, AL2, SS, ST)
HOLES = [FakeHole.inches(0.25, 0.75) for _ in range(6)]


def estimate(profile, material=SS, tolerance=None, operations=1, holes=HOLES, **feats):
    return ct.estimate_cycle_time(prismatic_features(hole_count=len(holes), **feats),
                                  {"holes": holes}, TABLE, material=material,
                                  finish_uin=63.0, removal_type="mill", profile=profile,
                                  operations=operations, tolerance_in=tolerance)


def minutes(est, name):
    return sum(t.minutes for t in est.terms if t.name == name)


class TestShopFactors(unittest.TestCase):
    def setUp(self):
        self.base = shop.load_profile()

    def with_(self, **values):
        return tuning._profile_with(self.base, values)

    def test_shipped_factors_are_neutral(self):
        est = estimate(self.base, tolerance=0.0005)
        self.assertEqual(est.machinability, 1.0)
        self.assertEqual(est.tolerance_factor, 1.0)
        self.assertEqual(est.part_overhead_minutes, 0.0)

    def test_machinability_scales_cutting_not_handling(self):
        plain = estimate(self.base)
        slow = estimate(self.with_(machinability_stainless=2.0))
        for name in ("Outside roughing", "Finishing, planar", "Holes"):
            self.assertAlmostEqual(minutes(slow, name), 2.0 * minutes(plain, name), places=6)
        self.assertAlmostEqual(slow.load_unload_minutes, plain.load_unload_minutes)
        self.assertAlmostEqual(slow.tool_change_minutes, plain.tool_change_minutes)
        self.assertAlmostEqual(slow.deburr_minutes, plain.deburr_minutes)
        self.assertIn("machinability", next(t.detail for t in slow.terms if t.name == "Holes"))

    def test_machinability_belongs_to_the_family(self):
        prof = self.with_(machinability_stainless=2.0)
        self.assertEqual(estimate(prof, material=AL).machinability, 1.0)
        self.assertEqual(estimate(prof, material=SS).machinability, 2.0)

    def test_a_material_refines_its_family(self):
        key = ct.machinability_material_key(SS)
        self.assertEqual(key, "machinability_material_stainless_304")
        est = estimate(self.with_(machinability_stainless=2.0, **{key: 1.25}))
        self.assertAlmostEqual(est.machinability, 2.5)

    def test_tolerance_tiers(self):
        prof = self.with_(tolerance_factor_002in=1.1, tolerance_factor_001in=1.3,
                          tolerance_factor_0005in=1.7)
        for tol, want in ((None, 1.0), (0.005, 1.0), (0.002, 1.1), (0.0015, 1.1),
                          (0.001, 1.3), (0.0008, 1.3), (0.0005, 1.7), (0.0001, 1.7)):
            self.assertAlmostEqual(ct.tolerance_factor(prof, tol)[0], want, msg=str(tol))

    def test_tolerance_slows_finishing_and_holes_not_roughing(self):
        plain = estimate(self.base, tolerance=0.001)
        tight = estimate(self.with_(tolerance_factor_001in=1.5), tolerance=0.001)
        self.assertAlmostEqual(minutes(tight, "Finishing, planar"),
                               1.5 * minutes(plain, "Finishing, planar"))
        self.assertAlmostEqual(minutes(tight, "Holes"), 1.5 * minutes(plain, "Holes"))
        self.assertAlmostEqual(minutes(tight, "Outside roughing"),
                               minutes(plain, "Outside roughing"))

    def test_part_overhead_is_once_per_part(self):
        one = estimate(self.with_(part_overhead_min=3.0), operations=1)
        three = estimate(self.with_(part_overhead_min=3.0), operations=3)
        self.assertEqual(one.part_overhead_minutes, 3.0)
        self.assertEqual(three.part_overhead_minutes, 3.0)
        base3 = estimate(self.base, operations=3)
        self.assertAlmostEqual(three.door_to_door_minutes - base3.door_to_door_minutes, 3.0)
        self.assertIn("Per-part overhead", [r[0] for r in one.as_rows()])

    def test_between_operations_is_per_extra_operation(self):
        shop5 = self.with_(between_operations_min=5.0)
        self.assertEqual(self.base.values["between_operations_min"], 0.0)
        one = estimate(shop5, operations=1)
        three = estimate(shop5, operations=3)
        self.assertEqual(one.between_ops_minutes, 0.0)
        self.assertEqual(three.between_ops_minutes, 10.0)
        base3 = estimate(self.base, operations=3)
        self.assertAlmostEqual(three.door_to_door_minutes - base3.door_to_door_minutes, 10.0)
        self.assertEqual(three.machine_cycle_minutes, base3.machine_cycle_minutes)
        self.assertIn("Between operations", [r[0] for r in three.as_rows()])
        self.assertNotIn("Between operations", [r[0] for r in one.as_rows()])
        self.assertIn("between operations", tuning.term_shares(three))

    def test_every_family_has_a_shipped_row(self):
        for family in ct.MACHINABILITY_FAMILIES:
            self.assertEqual(self.base.get(ct.machinability_family_key(family), 0.0), 1.0)
        for _limit, key in ct.TOLERANCE_TIERS:
            self.assertEqual(self.base.get(key, 0.0), 1.0)


class TestKnobs(unittest.TestCase):
    def setUp(self):
        self.base = shop.load_profile()

    def test_a_fraction_cannot_pass_one(self):
        k = tuning.KNOB_BY_KEY["rough_pocket_duty"]
        lo, hi = k.bounds(self.base)
        self.assertAlmostEqual(k.value(self.base, hi), 1.0)
        self.assertLess(lo, 0)

    def test_an_additive_knob_starts_from_zero(self):
        k = tuning.KNOB_BY_KEY["part_overhead_min"]
        self.assertTrue(k.usable(self.base))
        self.assertEqual(k.value(self.base, 2.5), 2.5)
        self.assertEqual(k.value(self.base, -1.0), 0.0)

    def test_material_knobs_need_enough_parts(self):
        parts = [type("P", (), {"material": m})() for m in [SS] * 3 + [AL] * 2]
        keys = [k.key for k in tuning.material_knobs(parts)]
        self.assertEqual(keys, ["machinability_material_stainless_304"])
        k = tuning.knob_for(keys[0])
        self.assertEqual(k.baseline(self.base), 1.0)
        self.assertLess(k.prior, tuning.SIGMA_PRIOR)

    def test_any_profile_key_can_be_fitted(self):
        self.assertEqual(tuning.knob_for("spindle_hp").key, "spindle_hp")
        self.assertIn("spindle_hp", tuning.usable_knobs(self.base, ["spindle_hp"]))

    def test_every_listed_setting_has_a_realistic_range(self):
        for k in tuning.KNOBS:
            self.assertIsNotNone(k.limits, k.key)
            lo, hi = k.bounds(self.base)
            if k.usable(self.base):
                self.assertLessEqual(k.value(self.base, hi), k.limits[1] + 1e-9, k.key)
                self.assertGreaterEqual(k.value(self.base, lo), k.limits[0] - 1e-9, k.key)

    def test_a_baseline_set_outside_the_range_stays_reachable(self):
        k = tuning.KNOB_BY_KEY["tool_change_s"]
        lo, hi = k.bounds(tuning._profile_with(self.base, {"tool_change_s": 45.0}))
        self.assertLessEqual(lo, 0.0)
        self.assertGreaterEqual(hi, 0.0)

    def test_at_limit(self):
        k = tuning.KNOB_BY_KEY["calibrate_overall"]
        self.assertEqual(k.at_limit(self.base, 1.5), "top")
        self.assertEqual(k.at_limit(self.base, 0.67), "bottom")
        self.assertEqual(k.at_limit(self.base, 1.2), "")


def long_running(parts, factor):
    for p in parts:
        p.measured *= factor
        p.entry.measured_min = p.measured
    return parts


class TestTies(unittest.TestCase):
    """The material factors say what tells materials apart; a slowdown
    common to all of them belongs to a kind of time."""

    def part(self, material):
        return type("P", (), {"material": material})()

    def test_the_main_family_and_material_are_the_reference(self):
        parts = [self.part(m) for m in [AL] * 4 + [AL2] * 3 + [SS] * 3 + [ST]]
        knobs = tuning._as_knobs(["calibrate_roughing", "machinability_aluminum",
                                  "machinability_stainless",
                                  ct.machinability_material_key(AL),
                                  ct.machinability_material_key(AL2)])
        T = tuning._ties(knobs, parts) * tuning.TIE_SIGMA
        anchored = sorted(int(np.flatnonzero(row)[0]) for row in T)
        self.assertEqual(anchored, [1, 3])        # aluminum; 6061 within it
        self.assertTrue(all(np.count_nonzero(row) == 1 for row in T))

    def test_the_most_common_finish_and_tolerance_are_the_reference(self):
        P = type("P", (), {})

        def part(ra, tol):
            p = P()
            p.material, p.finish_uin, p.tolerance = AL, ra, tol
            return p
        parts = [part(63, 0.001)] * 5 + [part(32, 0.0005)] * 2 + [part(125, None)] * 2
        keys = ["calibrate_finishing", "finish_ra_factor_63uin", "finish_ra_factor_32uin",
                "tolerance_factor_001in", "tolerance_factor_0005in"]
        T = tuning._ties(tuning._as_knobs(keys), parts) * tuning.TIE_SIGMA
        anchored = sorted(keys[int(np.flatnonzero(row)[0])] for row in T)
        self.assertEqual(anchored, ["finish_ra_factor_63uin", "tolerance_factor_001in"])
        # When the reference tier is the most common, nothing is tied.
        loose = [part(125, None)] * 5 + [part(63, 0.001)] * 2
        self.assertEqual(tuning._ties(tuning._as_knobs(keys), loose).shape[0], 0)

    def test_per_part_overhead_is_blanket(self):
        base = shop.load_profile()
        parts = shop_parts(base, 8, np.random.default_rng(30))
        keys = [k.key for k in tuning.candidate_knobs(parts, base)]
        self.assertNotIn("part_overhead_min", keys)
        self.assertNotIn("calibrate_overall", keys)
        self.assertNotIn("between_operations_min", keys)    # set by hand only

    def test_no_material_knobs_no_ties(self):
        T = tuning._ties(tuning._as_knobs(["calibrate_roughing"]), [self.part(AL)])
        self.assertEqual(T.shape, (0, 1))

    def test_a_shop_wide_slowdown_goes_to_its_kind_of_time(self):
        base = shop.load_profile()
        truth = tuning._profile_with(base, {"calibrate_roughing": 1.8})
        parts = shop_parts(truth, 30, np.random.default_rng(21), noise=0.1)
        got = tuning.deep_fit(parts, TABLE, base, nested=False).values()
        self.assertGreater(got["calibrate_roughing"], 1.3)
        for fam in ("machinability_aluminum", "machinability_steel", "machinability_stainless"):
            self.assertLess(abs(math.log(got.get(fam, 1.0))), math.log(1.15), fam)

    def test_a_slow_material_stays_with_the_material(self):
        base = shop.load_profile()
        truth = tuning._profile_with(base, {"machinability_stainless": 2.0})
        parts = shop_parts(truth, 30, np.random.default_rng(22), noise=0.1)
        got = tuning.deep_fit(parts, TABLE, base, nested=False).values()
        self.assertGreater(got["machinability_stainless"], 1.6)
        self.assertLess(got.get("calibrate_roughing", 1.0), 1.25)

    def test_the_standard_fit_is_tied_too(self):
        # Material factors ticked beside the cutting multipliers: every
        # material x and finishing / alike estimate the same. Untied, with
        # time the model misses, both families ran to 1.7 and roughing to
        # 0.73 on a shop whose roughing is 1.5x.
        base = shop.load_profile()
        truth = tuning._profile_with(base, {"calibrate_roughing": 1.5,
                                            "load_unload_base_min": 4.5})
        parts = shop_parts(truth, 40, np.random.default_rng(7), noise=0.15,
                           materials=(AL, AL, AL2, SS, SS))
        keys = ["calibrate_roughing", "calibrate_finishing", "calibrate_holes",
                "machinability_aluminum", "machinability_stainless"]
        got = tuning.fit(parts, TABLE, base, keys, cross_check=False).values()
        self.assertAlmostEqual(got["machinability_aluminum"], 1.0, delta=0.05)
        self.assertLess(abs(got["machinability_stainless"] - 1.0), 0.15)
        self.assertGreater(got["calibrate_roughing"], 1.25)


class TestRealisticFit(unittest.TestCase):
    """Parts that run far longer than the model says must not drag the
    handling settings, or the whole-estimate factor, past what any machine
    takes: the fit stays in range and says why it stopped."""

    @classmethod
    def setUpClass(cls):
        cls.base = shop.load_profile()

    def parts(self, seed=11):
        truth = tuning._profile_with(self.base, {"calibrate_roughing": 1.8})
        return long_running(shop_parts(truth, 24, np.random.default_rng(seed), noise=0.2), 2.5)

    def test_standard_fit_stays_in_range_and_warns(self):
        keys = [k.key for k in tuning.KNOBS if k.default] + ["calibrate_overall"]
        fit = tuning.fit(self.parts(), TABLE, self.base, keys, cross_check=False)
        got = fit.values()
        for key, v in got.items():
            lo, hi = tuning.KNOB_BY_KEY[key].limits
            self.assertTrue(lo - 1e-6 <= v <= hi + 1e-6, (key, v))
        self.assertLessEqual(got["calibrate_overall"], 1.5 + 1e-9)
        self.assertTrue(any(w.startswith("At the top of a realistic range") for w in fit.warnings))

    def test_standard_fit_warns_of_a_blanket_correction(self):
        keys = [k.key for k in tuning.KNOBS if k.default] + ["calibrate_overall"]
        fit = tuning.fit(self.parts(), TABLE, self.base, keys, cross_check=False)
        self.assertTrue(any(w.startswith("Whole estimate × moved") for w in fit.warnings))

    def test_standard_fit_warns_of_per_part_overhead(self):
        keys = [k.key for k in tuning.KNOBS if k.default] + ["part_overhead_min"]
        fit = tuning.fit(self.parts(), TABLE, self.base, keys, cross_check=False)
        self.assertGreater(fit.values()["part_overhead_min"], 0.25)     # it pads them
        self.assertTrue(any(w.startswith("Per-part overhead") for w in fit.warnings))

    def test_deep_tune_never_fits_a_blanket_factor(self):
        self.assertNotIn("calibrate_overall",
                         [k.key for k in tuning.candidate_knobs(self.parts(), self.base)])
        fit = tuning.deep_fit(self.parts(12), TABLE, self.base, nested=False)
        self.assertNotIn("calibrate_overall", fit.values())

    def test_a_hand_set_value_is_held(self):
        keys = [k.key for k in tuning.KNOBS if k.default]
        fit = tuning.fit(self.parts(), TABLE, self.base, keys, cross_check=False,
                         held={"tool_change_s"})
        self.assertNotIn("tool_change_s", fit.values())
        deep = tuning.deep_fit(self.parts(13), TABLE, self.base, nested=False,
                               held={"tool_change_s", "load_unload_base_min"})
        self.assertFalse({"tool_change_s", "load_unload_base_min"} & set(deep.values()))

    def test_hand_set_keys(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        tuning.write_overrides({
            "tool_change_s": tuning.Override("tool_change_s", 8.0, "manual"),
            "calibrate_roughing": tuning.Override("calibrate_roughing", 1.2, "fit")}, d)
        self.assertEqual(tuning.hand_set_keys(d), {"tool_change_s"})

    def test_set_by_hand(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        tuning.write_overrides({
            "tool_change_s": tuning.Override("tool_change_s", 20.0, "fit")}, d)
        tuning.set_by_hand("between_operations_min", 5.0, d)
        tuning.set_by_hand("tool_change_s", 10.0, d)          # replaces the fitted value
        got, _errors = tuning.read_overrides(d)
        self.assertEqual((got["between_operations_min"].value, got["between_operations_min"].source),
                         (5.0, "manual"))
        self.assertEqual((got["tool_change_s"].value, got["tool_change_s"].source),
                         (10.0, "manual"))
        profile, state = tuning.load_tuned_profile(d)
        self.assertEqual(profile.values["between_operations_min"], 5.0)
        self.assertEqual(set(state.manual), {"between_operations_min", "tool_change_s"})
        tuning.set_by_hand("tool_change_s", None, d)          # taken away
        self.assertEqual(tuning.hand_set_keys(d), {"between_operations_min"})
        with self.assertRaises(ValueError):
            tuning.set_by_hand("tool_change_s", -1.0, d)


class TestStats(unittest.TestCase):
    def test_spread(self):
        s = tuning.Stats.of([0.5, 0.6, 0.7])
        self.assertAlmostEqual(s.mean_pct, -40.0)
        self.assertAlmostEqual(s.std_dev, 0.1)
        self.assertAlmostEqual(s.relative_sd, 0.1 / 0.6)
        self.assertGreater(s.log_sd, 0)
        self.assertIn("std dev 0.10", s.text())


class TestLinearCrossCheck(unittest.TestCase):
    def test_hat_matrix_leave_one_out_is_exact(self):
        rng = np.random.default_rng(3)
        n, k = 15, 4
        J = rng.normal(size=(n, k))
        z = rng.normal(size=n)
        w = rng.uniform(0.3, 1.0, n)
        sig = rng.uniform(0.5, 2.0, k)
        brute = []
        for i in range(n):
            m = np.arange(n) != i
            A = J[m].T @ (J[m] * w[m, None]) + np.diag(1 / sig ** 2)
            u = np.linalg.solve(A, J[m].T @ (w[m] * z[m]))
            brute.append(J[i] @ u - z[i])
        want = float(np.mean(tuning._rho(np.array(brute))))
        self.assertAlmostEqual(tuning._loo_linear(J, z, w, sig, list(range(k))), want)


def shop_parts(truth, n, rng, noise=0.05, materials=(AL, AL, AL2, SS, SS, ST), walls=False):
    """`n` varied milled parts whose measured times are `truth`'s estimates,
    with a little lognormal scatter. With `walls`, each has a thin area
    fraction too, from 0 to 0.8."""
    out = []
    for i in range(n):
        vol = float(np.exp(rng.uniform(math.log(1.0), math.log(30.0))))
        holes = [FakeHole.inches(0.25, float(rng.uniform(0.3, 1.2)))
                 for _ in range(int(rng.integers(0, 12)))]
        feats = prismatic_features(
            volume_in3=vol, stock_volume_in3=vol * float(rng.uniform(1.5, 4.0)),
            solidity=float(rng.uniform(0.4, 0.9)),
            area_analytic_in2=6 * vol ** (2 / 3) * float(rng.uniform(1, 2.5)),
            hole_count=len(holes), hole_distinct_diameters=1 if holes else 0,
            hole_total_depth_in=sum(h.depth_mm for h in holes) / 25.4)
        if walls:
            feats["thin_area_fraction"] = float(rng.uniform(0.0, 0.8))
        mat = materials[i % len(materials)]
        e = tuning.Entry(part=f"p{i:02d}", id=f"id{i}", material=mat,
                         operations=1 + i % 2, finish_uin=63.0)
        p = tuning.Prepared(entry=e, features=feats, results={"holes": holes}, material=mat,
                            finish_uin=63.0, removal="mill", operations=e.operations,
                            tapped=None, measured=None)
        p.measured = (tuning.estimate(p, TABLE, truth).door_to_door_minutes
                      * float(np.exp(rng.normal(0, noise))))
        e.measured_min = p.measured
        out.append(p)
    return out


class TestDeepTune(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = shop.load_profile()
        cls.truth = tuning._profile_with(cls.base, {
            "machinability_stainless": 2.2, "calibrate_roughing": 1.4})

    def test_finds_a_slow_material(self):
        parts = shop_parts(self.truth, 30, np.random.default_rng(1))
        fit = tuning.deep_fit(parts, TABLE, self.base, nested=False)
        got = fit.values()
        self.assertIn("machinability_stainless", got)
        self.assertGreater(got["machinability_stainless"], 1.6)
        self.assertLess(fit.after.log_sd, 0.6 * fit.before.log_sd)
        self.assertIsNotNone(fit.deep)
        self.assertGreater(fit.deep.width, 0)
        # Nothing here is lathe work, so the lathe cannot be fitted from it.
        self.assertIn("Turret index, lathe (s)", fit.deep.uninformed)
        self.assertNotIn("turret_index_s", got)
        self.assertNotIn("lathe_load_unload_min", got)      # set by hand only

    def test_honest_check_and_comparison(self):
        parts = shop_parts(self.truth, 12, np.random.default_rng(2))
        steps = []
        fit = tuning.deep_fit(parts, TABLE, self.base, progress=steps.append)
        self.assertTrue(all(p.held_out for p in fit.parts))
        self.assertIsNotNone(fit.cross_checked)
        self.assertEqual(fit.cross_checked.n, 12)
        self.assertIsNotNone(fit.deep.standard)
        self.assertTrue(any("each part unseen" in s for s in steps))
        self.assertTrue(any(f.kind == "note" for f in fit.deep.findings))
        report = tuning.format_report(fit)
        self.assertIn("Deep tune 12 part(s)", report)
        self.assertIn("unseen", report)

    def test_too_few_parts(self):
        parts = shop_parts(self.truth, 5, np.random.default_rng(3))
        with self.assertRaises(ValueError):
            tuning.deep_fit(parts, TABLE, self.base)

    def test_cancel(self):
        parts = shop_parts(self.truth, 10, np.random.default_rng(4))
        with self.assertRaises(tuning.Cancelled):
            tuning.deep_fit(parts, TABLE, self.base, cancelled=lambda: True)


class TestDiagnose(unittest.TestCase):
    def setUp(self):
        self.base = shop.load_profile()
        self.parts = shop_parts(self.base, 24, np.random.default_rng(5), noise=0.03)

    def results(self, factor):
        out = []
        for i, p in enumerate(self.parts):
            est = tuning.estimate(p, TABLE, self.base).door_to_door_minutes
            out.append(tuning.PartResult(p.entry, p.measured, est, est,
                                         held_out=est * factor(i, p)))
        return out

    def test_a_record_far_off_is_flagged(self):
        res = self.results(lambda i, p: 3.0 if i == 7 else 1.0)
        found = tuning.diagnose(self.parts, res, TABLE, self.base)
        suspects = [f for f in found if f.kind == "suspect"]
        self.assertEqual([f.part for f in suspects], ["p07"])
        self.assertIn("ABOVE", suspects[0].text)
        self.assertTrue(any("Without the 1 part" in f.text for f in found))

    def test_a_material_running_long_is_a_pattern(self):
        rng = np.random.default_rng(6)
        res = self.results(lambda i, p: (0.6 if p.material == SS else 1.0)
                           * float(np.exp(rng.normal(0, 0.03))))
        knob = tuning.KNOB_BY_KEY["machinability_stainless"]
        found = tuning.diagnose(self.parts, res, TABLE, self.base, informed=[knob])
        text = " ".join(f.text for f in found if f.kind == "pattern")
        self.assertIn("Material family Stainless", text)
        self.assertIn("Machinability, Stainless", text)

    def test_nothing_to_find(self):
        rng = np.random.default_rng(7)
        res = self.results(lambda i, p: float(np.exp(rng.normal(0, 0.05))))
        found = tuning.diagnose(self.parts, res, TABLE, self.base)
        self.assertFalse([f for f in found if f.kind in ("suspect", "pattern")])
        self.assertTrue(any("No pattern stands out" in f.text for f in found))

    def test_operations_remedy(self):
        self.assertEqual(tuning._remedies("Operations", "1")[0], "load_unload_base_min")
        self.assertEqual(tuning._remedies("Operations", "2")[0], "between_operations_min")

    def test_term_shares_add_up(self):
        est = tuning.estimate(self.parts[0], TABLE, self.base)
        shares = tuning.term_shares(est)
        self.assertAlmostEqual(sum(shares.values()), 1.0)
        self.assertIn("load/unload", shares)


class TestShippedFindings(unittest.TestCase):
    """Whether the measured times span less, or more, than the estimates,
    judged before any setting moves (after, the fit has absorbed it)."""

    @classmethod
    def setUpClass(cls):
        cls.base = shop.load_profile()

    def shop(self, **truth):
        return shop_parts(tuning._profile_with(self.base, truth), 30,
                          np.random.default_rng(3), noise=0.15)

    def range_texts(self, parts):
        return [f.text for f in tuning.shipped_findings(parts, TABLE, self.base)
                if "span" in f.text]

    def test_slope(self):
        x = np.exp(np.linspace(0.0, 3.0, 20))
        b, lo, hi = tuning.range_slope(x, 5.0 * x ** 0.6)
        self.assertAlmostEqual(b, 0.6, places=6)
        self.assertLessEqual(lo, b)
        self.assertGreaterEqual(hi, b)
        self.assertIsNone(tuning.range_slope(x[:5], x[:5]))           # too few
        self.assertIsNone(tuning.range_slope(np.linspace(10, 12, 20), x))  # too narrow

    def test_a_shop_like_the_model_has_no_range_finding(self):
        self.assertEqual(self.range_texts(self.shop()), [])

    def test_time_missing_per_part_spans_less(self):
        texts = self.range_texts(self.shop(part_overhead_min=6.0))
        self.assertEqual(len(texts), 1)
        self.assertIn("span less", texts[0])
        self.assertIn("stopwatch", texts[0])

    def test_slow_roughing_spans_more(self):
        texts = self.range_texts(self.shop(calibrate_roughing=1.8))
        self.assertEqual(len(texts), 1)
        self.assertIn("span more", texts[0])

    def test_size_is_reported_once(self):
        found = tuning.shipped_findings(self.shop(part_overhead_min=6.0), TABLE, self.base)
        self.assertFalse([f for f in found if "error follows material removed" in f.text
                          or "error follows stock size" in f.text])

    def split(self, **truth):
        parts = shop_parts(tuning._profile_with(self.base, truth), 40,
                           np.random.default_rng(5), noise=0.15)
        return {t.label: t for t in tuning.time_split(parts, TABLE, self.base,
                                                     resamples=60).terms}

    def test_split_finds_slow_tool_changes(self):
        tool = self.split(tool_change_s=40.0)["Per tool, mill"]
        self.assertEqual(tool.unit, "s")
        self.assertEqual(tool.shipped, 12.0)
        self.assertGreater(tool.low, 18.0)
        self.assertLess(tool.low, 40.0)
        self.assertGreater(tool.high, 40.0)

    def test_split_puts_slow_cutting_in_cutting(self):
        got = self.split(calibrate_roughing=1.6)
        self.assertGreater(got["Milled cutting and rapids"].low, 1.1)
        self.assertLess(got["Per operation, mill"].fitted, 0.5)

    def test_split_of_a_shop_like_the_model(self):
        cut = self.split()["Milled cutting and rapids"]
        self.assertLess(cut.low, 1.0)
        self.assertGreater(cut.high, 0.95)

    def test_split_holds_the_time_between_operations(self):
        # The shop's records carry 5 min per extra operation. Not modelled,
        # it shows up as slow tool changes (two-op parts have twice the
        # tool changes) and quick cutting; set by hand, both come back.
        truth = tuning._profile_with(self.base, {"between_operations_min": 5.0})
        parts = shop_parts(truth, 40, np.random.default_rng(5), noise=0.15)
        unset = tuning.time_split(parts, TABLE, self.base, resamples=0)
        held = tuning.time_split(parts, TABLE, truth, resamples=0)
        without = {t.label: t for t in unset.terms}
        got = {t.label: t for t in held.terms}
        self.assertGreater(without["Per tool, mill"].fitted, 30.0)
        self.assertLess(without["Milled cutting and rapids"].fitted, 0.9)
        self.assertLess(got["Per tool, mill"].fitted, 25.0)
        self.assertLess(got["Per operation, mill"].fitted, 1.5)
        self.assertGreater(got["Milled cutting and rapids"].fitted, 0.85)
        self.assertLess(held.sd_split, unset.sd_split * 0.75)

    def test_split_is_reported(self):
        found = tuning.shipped_findings(self.shop(), TABLE, self.base)
        texts = [f.text for f in found if f.text.startswith("Where your door-to-door")]
        self.assertEqual(len(texts), 1)
        self.assertIn("Per tool, mill: shipped 12 s", texts[0])

    def test_deep_tune_reports_them_first(self):
        fit = tuning.deep_fit(self.shop(part_overhead_min=6.0), TABLE, self.base,
                              nested=False)
        texts = [f.text for f in fit.deep.findings]
        self.assertTrue(any(t.startswith("At the shipped settings, your measured times "
                                         "span less") for t in texts))
        self.assertIsNotNone(fit.deep.split)

    def test_a_record_read_as_splines_is_flagged(self):
        parts = self.shop()
        parts[3].spline_read = True
        found = [f for f in tuning.shipped_findings(parts, TABLE, self.base)
                 if f.kind == "suspect"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].part, parts[3].entry.part)
        self.assertIn("Refresh geometry", found[0].text)

    def test_thin_part_time_is_found_and_fitted(self):
        truth = tuning._profile_with(self.base, {"thin_part_op_min": 15.0})
        parts = shop_parts(truth, 40, np.random.default_rng(5), noise=0.1, walls=True)
        got = {t.label: t for t in tuning.time_split(parts, TABLE, self.base,
                                                     resamples=0).terms}
        self.assertAlmostEqual(got["Thin part, per operation"].fitted, 15.0, delta=4.0)
        fit = tuning.fit(parts, TABLE, self.base,
                         [k.key for k in tuning.KNOBS if k.default])
        self.assertAlmostEqual(fit.values()["thin_part_op_min"], 15.0, delta=4.0)
        self.assertLess(fit.after.log_sd, 0.6 * fit.before.log_sd)

    def test_split_figures_offered_as_hand_settings(self):
        T = tuning.SplitTerm
        terms = [
            T("Milled cutting and rapids", "x", 1.0, 0.73, 0.4, 1.1, 31),
            T("Per operation, mill", "min", 0.5, 0.2, 0.0, 12.0, 31),
            T("Per tool, mill", "s", 12.0, 51.4, 0.0, 94.0, 31),
            T("Per face region, mill", "s", 0.0, 0.0, 0.0, 0.6, 31),
            T("Per operation, lathe", "min", 1.0, 0.0, 0.0, 4.4, 8),
        ]
        held = [
            T("Milled cutting and rapids", "x", 1.0, 0.75, 0.4, 1.1, 31),
            T("Per operation, mill", "min", 0.5, 3.66, 2.0, 5.0, 31),
            T("Per face region, mill", "s", 0.0, 0.0, 0.0, 0.6, 31),
            T("Per operation, lathe", "min", 1.0, 2.34, 1.2, 4.4, 8),
        ]
        got = {s.key: s for s in tuning.split_settings(tuning.Split(terms, 39, 0.48, 0.38,
                                                                    held))}
        # From the refit with the tool change held; cutting multipliers and
        # the tool change itself are left out.
        self.assertEqual(set(got), {"load_unload_base_min", "lathe_load_unload_min"})
        self.assertEqual(got["load_unload_base_min"].value, 3.7)
        self.assertEqual(got["load_unload_base_min"].current, 0.5)
        self.assertEqual(got["load_unload_base_min"].label, "Load / unload, mill (min)")
        self.assertEqual(got["lathe_load_unload_min"].value, 2.3)
        # Without the refit, the split's own figures; a 0 is left out.
        plain = tuning.split_settings(tuning.Split(terms, 39, 0.48, 0.38))
        self.assertEqual([(s.key, s.value) for s in plain], [("load_unload_base_min", 0.2)])
        self.assertEqual(tuning.split_settings(None), [])
        text = tuning._split_finding(tuning.Split(terms, 39, 0.48, 0.38, held)).text
        self.assertIn("Per operation, mill 3.7 min", text)
        self.assertIn("Use split as hand settings", text)

    def test_split_settings_recover_a_shops_handling(self):
        # Slow tool changes AND long loading: the split alone may put the
        # sum in either. With the tool change set (by stopwatch) the
        # per-operation figure comes back.
        truth = tuning._profile_with(self.base, {"tool_change_s": 40.0,
                                                 "load_unload_base_min": 2.5})
        timed = tuning._profile_with(self.base, {"tool_change_s": 40.0})
        for seed in (5, 6, 7):
            parts = shop_parts(truth, 40, np.random.default_rng(seed), noise=0.15)
            got = {s.key: s.value for s in tuning.split_settings(
                tuning.time_split(parts, TABLE, timed, resamples=0))}
            self.assertAlmostEqual(got["load_unload_base_min"], 2.5, delta=0.8)


class TestSaveAndCli(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def test_a_material_factor_round_trips(self):
        base = shop.load_profile()
        key = ct.machinability_material_key(SS)
        knob = tuning.knob_for(key)
        result = tuning.Fit(
            knobs=[tuning.KnobResult(key, knob.label, 1.0, 1.3, 1.1, True, 0.5)],
            parts=[], before=tuning.Stats(), after=tuning.Stats(), cross_checked=None,
            warnings=[], when="2026-12-04T10:00:00",
            deep=tuning.DeepInfo([key], 0.5, [], [], None, [], []))
        tuning.save_fit(result, self.dir)
        prof, state = tuning.load_tuned_profile(self.dir)
        self.assertEqual(state.fitted[key], 1.3)
        self.assertAlmostEqual(estimate(prof).machinability, 1.3)
        self.assertAlmostEqual(estimate(base).machinability, 1.0)

    def test_cli_deep(self):
        from partestimator import __main__ as cli

        lib = tuning.Library(self.dir / "lib")
        for i in range(9):
            lib.add(tuning.Entry(part=f"p{i}", id=f"id{i}", material=AL,
                                 stock_size=f"{1 + i * 0.25} x 4 x 6", measured_min=8.0 + 2 * i,
                                 tolerance_in=0.001 if i % 3 == 0 else None),
                    {"format": tuning.CAPTURE_FORMAT,
                     "features": prismatic_features(volume_in3=3.0 + i),
                     "holes": [], "turning": None})
        lib.save()
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["tune", "--dir", str(self.dir / "lib"), "--deep", "--save"])
        self.assertEqual(rc, 0, out.getvalue() + err.getvalue())
        self.assertIn("Deep tune 9 part(s)", out.getvalue())
        _prof, state = tuning.load_tuned_profile(self.dir / "lib")
        self.assertTrue(state.fitted)
        summary = (self.dir / "lib" / tuning.SUMMARY_FILE).read_text(encoding="utf-8")
        self.assertIn('"deep"', summary)


if __name__ == "__main__":
    unittest.main()
