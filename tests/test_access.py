"""Tool access (geometry/access.py): which faces the end mills finish, and
the estimate terms built from it.

The simulation needs scipy; the parts need the CAD kernel.
"""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import OCP  # noqa: F401
    import scipy  # noqa: F401

    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

from partestimator.machining.geometry import access as acc
from partestimator.machining.geometry import cycle_time as ct

from .timing.support import MAT, make_profile, make_table, prismatic_features

IN2 = 25.4 ** 2


class Levels(unittest.TestCase):
    def test_a_floor_keeps_its_own_level_on_a_many_level_part(self):
        # A curved top: hundreds of distinct heights; a floor at 10.0 with
        # many samples must still be judged at 10.0, not some lower level.
        H = np.concatenate([np.linspace(10.0, 30.0, 500), [10.0] * 50])[:, None]
        z = np.concatenate([np.full(200, 10.0), np.linspace(10.5, 29.5, 120)])
        level = acc._levels(H, z)
        self.assertTrue(np.all(level[:200] == 10.0))
        self.assertLessEqual(len(np.unique(level)), acc.MAX_LEVELS)

    def test_everything_below_the_part_shares_one_level(self):
        H = np.array([[5.0, 8.0], [-np.inf, 5.0]])
        level = acc._levels(H, np.array([1.0, 2.0, 3.0, 5.0, 6.0]))
        self.assertEqual(len(set(level[:3])), 1)
        self.assertLess(level[0], 5.0)
        self.assertEqual(tuple(level[3:]), (5.0, 5.0))

    def test_area_samples_weigh_the_whole_triangle(self):
        a = np.array([[0.0, 0, 0], [0, 0, 0]])
        b = np.array([[10.0, 0, 0], [100.0, 0, 0]])
        c = np.array([[0.0, 10, 0], [0, 0.01, 0]])          # a long sliver
        pts, own, w = acc._area_samples(a, b, c, 1.0)
        self.assertAlmostEqual(w[own == 0].sum(), 50.0)
        self.assertAlmostEqual(w[own == 1].sum(), 0.5)
        self.assertLess((own == 1).sum(), 5)                # few, not thousands


class EstimateTerms(unittest.TestCase):
    def run_est(self, **access):
        feats = prismatic_features(area_planar_in2=30.0, access_checked=1.0, **access)
        return ct.estimate_cycle_time(feats, {"holes": []}, make_table(), MAT, 125.0, "mill")

    @staticmethod
    def term(est, name):
        return next((t for t in est.terms if t.name == name), None)

    def test_spindle_parallel_curves_take_the_flat_rate(self):
        # 40 in2 analytic: 30 flat, 10 curved, of which 6 are profiled walls.
        est = self.run_est(access_planar_std_in2=30.0, access_wall_std_in2=6.0)
        flat, _ = ct._finish_rate_analytic(make_table(), MAT, "mill", None, 125.0)
        ball, _ = ct._finish_rate_freeform(make_table(), MAT, "mill", 125.0, None)
        self.assertAlmostEqual(self.term(est, "Finishing, curved walls").minutes, 6.0 / flat)
        self.assertAlmostEqual(self.term(est, "Finishing, curved").minutes, 4.0 / ball)

    def test_small_and_long_reach_areas(self):
        est = self.run_est(access_planar_std_in2=27.0, access_planar_small_125_in2=2.0,
                           access_planar_long_in2=1.0, access_side_only_in2=2.0)
        small = self.term(est, "Finishing, small end mill")
        self.assertAlmostEqual(small.quantity, 2.0)
        rate_s, _ = ct._finish_rate_analytic(make_table(), MAT, "mill", None, 125.0,
                                             tool_dia_in=0.125)
        self.assertAlmostEqual(small.minutes, 2.0 / rate_s)
        flat, _ = ct._finish_rate_analytic(make_table(), MAT, "mill", None, 125.0)
        self.assertAlmostEqual(self.term(est, "Finishing, long reach").minutes, 1.0 / (flat * 0.5))
        self.assertTrue(any("side setup" in w for w in est.warnings))
        plain = self.run_est(access_planar_std_in2=30.0)
        self.assertEqual(est.tool_count, plain.tool_count + 1)   # the 1/8" end mill

    def test_a_drawn_sharp_corner_is_not_another_tool(self):
        est = self.run_est(access_planar_std_in2=29.95, access_planar_small_125_in2=0.05)
        self.assertIsNone(self.term(est, "Finishing, small end mill"))
        self.assertAlmostEqual(self.term(est, "Finishing, planar").quantity, 30.0)

    def test_without_access_the_split_is_by_surface_type(self):
        self.assertIsNone(ct.access_areas(prismatic_features()))


class WallsAndFacing(unittest.TestCase):
    """Walls by the side passes they take; the top and bottom with a face mill."""

    def run_est(self, profile=None, **access):
        feats = prismatic_features(area_planar_in2=30.0, access_checked=1.0,
                                   access_planar_std_in2=30.0, **access)
        prof = make_profile(**{"face_mill_dia_in": 2.0, **(profile or {})})
        return ct.estimate_cycle_time(feats, {"holes": []}, make_table(), MAT, 125.0, "mill",
                                      profile=prof)

    term = staticmethod(EstimateTerms.term)

    def test_walls_by_side_passes(self):
        est = self.run_est(access_planar_wall_std_in2=10.0, access_wall_pass_length_in=20.0)
        flat, _ = ct._finish_rate_analytic(make_table(), MAT, "mill", None, 125.0)
        feed = flat / (ct.FINISH_TOOL_DIA_IN * ct.FINISH_ANALYTIC_STEPOVER_FRACTION)
        walls = self.term(est, ct.WALL_TERM)
        self.assertAlmostEqual(walls.quantity, 20.0)
        self.assertAlmostEqual(walls.minutes, 20.0 / feed)
        self.assertAlmostEqual(self.term(est, "Finishing, planar").quantity, 20.0)
        # A 0.5 in wall by area at a 0.325 in stepover cost 1.5 passes; it takes one.
        self.assertLess(walls.minutes, 10.0 / flat)

    def test_facing_with_a_face_mill(self):
        plain = self.run_est(access_wall_pass_length_in=0.0)
        est = self.run_est(access_wall_pass_length_in=0.0, access_facing_in2=12.0)
        face = self.term(est, ct.FACING_TERM)
        self.assertAlmostEqual(face.quantity, 12.0)
        self.assertAlmostEqual(self.term(est, "Finishing, planar").quantity, 18.0)
        flat = self.term(plain, "Finishing, planar")
        self.assertGreater(face.rate, 1.3 * flat.rate)
        self.assertEqual(est.tool_count, plain.tool_count + 1)
        off = self.run_est({"face_mill_dia_in": 0.0}, access_wall_pass_length_in=0.0,
                           access_facing_in2=12.0)
        self.assertIsNone(self.term(off, ct.FACING_TERM))

    def test_older_records_and_the_switch_go_by_area(self):
        for est in (self.run_est(access_facing_in2=12.0),          # no wall passes measured
                    self.run_est({"wall_by_pass_enabled": 0}, access_planar_wall_std_in2=10.0,
                                 access_wall_pass_length_in=20.0, access_facing_in2=12.0)):
            names = {t.name for t in est.terms}
            self.assertFalse(names & {ct.WALL_TERM, ct.FACING_TERM})
            self.assertAlmostEqual(self.term(est, "Finishing, planar").quantity, 30.0)


class Blends(unittest.TestCase):
    """Fillets and edge rounds up to 1/4" radius: one pass along the edge,
    not ball-nose scallops over their area."""

    def run_est(self, profile=None, **access):
        feats = prismatic_features(area_planar_in2=30.0, access_checked=1.0,
                                   access_planar_std_in2=30.0, **access)
        prof = make_profile(small_cutter_derate_enabled=1, **(profile or {}))
        return ct.estimate_cycle_time(feats, {"holes": []}, make_table(), MAT, 125.0, "mill",
                                      profile=prof)

    BLENDS = dict(access_ball_small_in2=2.0, access_blend_concave_in2=2.0,
                  access_blend_concave_length_in=16.0, access_blend_convex_in2=1.0,
                  access_blend_convex_length_in=8.0, access_blend_corner_in2=0.05)

    def test_one_pass_along_the_edge(self):
        est = self.run_est(**self.BLENDS)
        flat, _ = ct._finish_rate_analytic(make_table(), MAT, "mill", None, 125.0)
        feed = flat / (ct.FINISH_TOOL_DIA_IN * ct.FINISH_ANALYTIC_STEPOVER_FRACTION)
        blend = EstimateTerms.term(est, ct.BLEND_TERM)
        self.assertAlmostEqual(blend.quantity, 24.0)
        self.assertAlmostEqual(blend.minutes, 24.0 / feed)
        # The concave ones were the small ball's; the rest of the 10 in2 of
        # curved surface is still the ball's.
        self.assertIsNone(EstimateTerms.term(est, "Finishing, small ball"))
        self.assertAlmostEqual(EstimateTerms.term(est, "Finishing, curved").quantity, 6.95)

    def test_far_cheaper_than_scalloping_them(self):
        new = self.run_est(**self.BLENDS)
        old = self.run_est(profile={"blend_by_edge_enabled": 0}, **self.BLENDS)
        self.assertIsNone(EstimateTerms.term(old, ct.BLEND_TERM))
        self.assertIsNotNone(EstimateTerms.term(old, "Finishing, small ball"))
        def curved(e):
            return sum(t.minutes for t in e.terms
                       if t.name in (ct.BLEND_TERM, "Finishing, small ball", "Finishing, curved"))
        # The 6.95 in2 of other curved surface is the ball's either way.
        rest = EstimateTerms.term(new, "Finishing, curved").minutes
        self.assertLess(curved(new) - rest, 0.5 * (curved(old) - rest))

    def test_a_round_takes_a_corner_rounding_tool_a_fillet_does_not(self):
        base = dict(access_ball_small_in2=0.0, access_blend_concave_in2=0.0,
                    access_blend_concave_length_in=0.0, access_blend_convex_in2=0.0,
                    access_blend_convex_length_in=0.0)
        fillets = self.run_est(**{**base, "access_blend_concave_in2": 10.0,
                                  "access_blend_concave_length_in": 80.0})
        rounds = self.run_est(**{**base, "access_blend_convex_in2": 10.0,
                                 "access_blend_convex_length_in": 80.0})
        self.assertEqual(rounds.tool_count, fillets.tool_count + 1)
        self.assertIsNone(EstimateTerms.term(fillets, "Finishing, curved"))   # no ball

    def test_scraps_are_not_worth_a_ball(self):
        est = self.run_est(area_analytic_in2=30.05, access_blend_concave_in2=0.0)
        self.assertIsNone(EstimateTerms.term(est, "Finishing, curved"))

    def test_older_records_scallop_as_before(self):
        est = self.run_est(access_ball_small_in2=2.0)
        self.assertIsNone(EstimateTerms.term(est, ct.BLEND_TERM))
        self.assertIsNotNone(EstimateTerms.term(est, "Finishing, small ball"))


@unittest.skipUnless(HAVE, "needs the CAD kernel and scipy")
class Parts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sys

        sys.path.insert(0, str(Path(__file__).parent))
        import occparts

        from partestimator.machining.geometry import pipeline

        cls.tmp = Path(tempfile.mkdtemp())
        cls.zoo = pipeline.compute_analysis(str(occparts.hole_zoo(cls.tmp)))
        cls.torture = pipeline.compute_analysis(str(occparts.fixture_torture_plate(cls.tmp)))
        cls.plate = pipeline.compute_analysis(str(occparts.machined_plate(cls.tmp)))
        cls.filleted = pipeline.compute_analysis(str(occparts.filleted_pocket(cls.tmp)))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_hole_zoo(self):
        a = self.zoo["access"]
        # The boss's side (1.0 dia, 0.5 tall less its 0.125 and 0.1 radii) is
        # profiled; its base fillet (a 0.125 concave torus) is small-ball work.
        self.assertAlmostEqual(a.wall_std / IN2, np.pi * 1.0 * 0.275, delta=0.08)
        self.assertGreater(a.ball_small / IN2, 0.5)
        # Hole bores, counterbore floors and the groove are the hole term's.
        self.assertLess(a.planar_blocked / IN2, 0.05)
        self.assertLess((a.planar_long + sum(a.planar_small.values())) / IN2, 0.3)
        self.assertEqual(a.side_only, 0.0)
        f = self.zoo["derived"]
        self.assertEqual(f["access_checked"], 1.0)

    def test_torture_plate(self):
        a = self.torture["access"]
        # Profiled: the 2.0 radius end (half round, 1.25 tall less the 0.4
        # top round) and the 1.0 dia through window.
        self.assertAlmostEqual(a.wall_std / IN2, np.pi * 2.0 * 0.85 + np.pi * 1.0 * 1.25,
                               delta=0.8)
        # The side groove (0.2 high) needs the 1/8" end mill and a side setup.
        self.assertGreater(a.planar_small.get(0.125, 0) / IN2, 1.0)
        self.assertGreater(a.side_only / IN2, 1.0)

    def test_sharp_drawn_corners_are_left_at_the_cutter_radius(self):
        # Pockets drawn with sharp corners: no smaller tool cuts those sharp
        # either, so they are not small-end-mill work.
        a = self.plate["access"]
        self.assertLess(sum(a.planar_small.values()) / IN2, 0.05)
        self.assertLess(a.planar_blocked / IN2, 0.05)
        self.assertLess(a.seconds, 10.0)

    def test_wall_passes_and_facing_on_the_plate(self):
        d = self.plate["derived"]
        # The 0.5 in plate's outside walls, 2 x (6 + 4) in, one pass each, and
        # the 0.25 in deep pocket's round its opening (about 10 in).
        self.assertAlmostEqual(d["access_wall_pass_length_in"], 30.0, delta=1.5)
        self.assertAlmostEqual(d["access_planar_wall_std_in2"], 20 * 0.5 + 10 * 0.25, delta=0.5)
        # Top (less the pocket opening) and bottom, less the holes.
        self.assertAlmostEqual(d["access_facing_in2"], d["envelope_face_t_in2"], delta=0.3)

    def test_fillets_and_rounds_are_measured_along_their_edges(self):
        a = self.filleted["access"]
        # The pocket's floor fillets run round it: 2 x (4 + 2) less the
        # corners. The block's horizontal edges, top and bottom: 2 x 2 x (6 + 4),
        # less the vertical rounds' share; none taken for a side setup.
        self.assertAlmostEqual(a.blend_concave_len / 25.4, 11.0, delta=1.5)
        self.assertAlmostEqual(a.blend_convex_len / 25.4, 39.0, delta=3.0)
        self.assertAlmostEqual(a.blend_convex / IN2, 40 * 0.03 * np.pi / 2, delta=0.2)
        est = ct.estimate_cycle_time(self.filleted["derived"], self.filleted, make_table(),
                                     MAT, 63.0, "mill", profile=make_profile(
                                         small_cutter_derate_enabled=1))
        names = {t.name for t in est.terms}
        self.assertIn(ct.BLEND_TERM, names)
        self.assertFalse(names & {"Finishing, curved", "Finishing, small ball"})

    def test_corner_residue_rule(self):
        def case(missed_cells, wall_cells=()):
            swept = np.ones((40, 40), dtype=bool)
            blocked = np.zeros((40, 40), dtype=bool)
            for c in wall_cells:
                blocked[c] = True
                swept[c] = False
            for c in missed_cells:
                swept[c] = False
            return acc._corner_residue(swept, blocked, r=3.0, cell=1.0)

        corner = [(10, 20), (10, 21), (11, 20)]
        self.assertTrue(case(corner)[10, 21])                  # a corner's residue
        slot = [(10, j) for j in range(20, 35)]
        self.assertFalse(case(slot)[10, 30])                   # long: a slot
        ring = [(i, j) for i in range(9, 14) for j in range(19, 24)
                if i in (9, 13) or j in (19, 23)]
        inside = [(i, j) for i in range(10, 13) for j in range(20, 23)]
        self.assertFalse(case(inside, ring)[11, 21])           # walled in all round

    def test_detailed_agrees_with_standard(self):
        r = self.zoo
        inp, rect = r["access_input"], r["rect_box"]
        fine = acc.analyze(r["render_points"], r["render_triangles"], inp["tri_face"],
                           inp["faces"], rect.axes, rect.extents_mm, r["holes"], detailed=True)
        self.assertTrue(fine.detailed)
        self.assertLess(fine.cell_mm, r["access"].cell_mm)
        self.assertAlmostEqual(fine.wall_std, r["access"].wall_std, delta=0.1 * IN2)
        self.assertAlmostEqual(fine.planar_std, r["access"].planar_std, delta=0.5 * IN2)

    def test_the_worker_runs_it(self):
        import queue

        from partestimator.machining.ui import proc_workers as pw

        r = self.zoo
        inp, rect = r["access_input"], r["rect_box"]
        q = queue.Queue()
        pw._child_access(str(Path(__file__).parents[1]), {
            "points": r["render_points"], "triangles": r["render_triangles"],
            "tri_face": inp["tri_face"], "faces": inp["faces"], "axes": rect.axes,
            "extents": rect.extents_mm, "holes": r["holes"]}, q)
        kinds = []
        while not q.empty():
            kinds.append(q.get())
        self.assertEqual(kinds[-1][0], pw._RESULT)
        self.assertIsInstance(kinds[-1][1], acc.AccessResult)
        pw._child_access(str(Path(__file__).parents[1]), {"points": None}, q)
        while not q.empty():
            last = q.get()
        self.assertEqual(last[0], pw._ERROR)


if __name__ == "__main__":
    unittest.main()
