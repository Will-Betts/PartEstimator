"""The press brake bend sequence: tool shapes in the library, the tool
profiles, and the 3D collision check and order search on formed CAD parts.

The library and profile tests are pure; the parts need the CAD kernel and are
skipped without it.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from partestimator.smt import sequence, tooling
from partestimator.smt.config import UnfoldOptions
from partestimator.smt.tooling import Die, Library, Punch, ToolPair

RACK = "25x2 30 35 40 45 50 100 100L 100R 200 300 500"

try:
    import OCP  # noqa: F401

    HAVE_KERNEL = True
except Exception:  # noqa: BLE001
    HAVE_KERNEL = False


class TestToolShapes(unittest.TestCase):
    def test_shape_columns_round_trip(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            lib = Library(
                [Punch("GN", 0.8, 88, units="in", height=4.0 * 25.4,
                       style="gooseneck", relief=2.0 * 25.4),
                 Punch("ST", 1.0, 88, units="mm")],
                [Die("D12", 12.0, 88, units="mm", width=40.0, height=60.0),
                 Die("D16", 16.0)])
            tooling.save_library(lib, tmp)
            back, problems = tooling.load_library(tmp)
            self.assertEqual(problems, [])
            gn, st = back.punch("GN"), back.punch("ST")
            self.assertEqual(gn.style, "gooseneck")
            self.assertAlmostEqual(gn.height, 101.6, places=4)
            self.assertAlmostEqual(gn.relief, 50.8, places=4)
            self.assertIsNone(st.height)
            self.assertEqual(st.style, "straight")
            self.assertEqual(st.relief_or_standard, 0.0)
            self.assertAlmostEqual(back.die("D12").width, 40.0)
            self.assertIsNone(back.die("D16").width)
            self.assertGreater(back.die("D16").width_or_standard, 16.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_old_files_without_the_columns_still_load(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "punches.csv").write_text(
                "name,tip_radius,angle,max_tons_per_ft,units,notes\nP,0.03,88,,in,\n")
            (tmp / "dies.csv").write_text(
                "name,v_opening,angle,max_tons_per_ft,units,notes\nD,0.5,88,,in,\n")
            lib, problems = tooling.load_library(tmp)
            self.assertEqual(problems, [])
            self.assertEqual(lib.punch("P").style, "straight")
            self.assertIsNone(lib.die("D").height)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_bad_shape_values_are_reported(self):
        with self.assertRaises(tooling.ToolingError):
            tooling.parse_punch({"name": "P", "tip_radius": "1", "style": "swan"})
        with self.assertRaises(tooling.ToolingError):
            tooling.parse_die({"name": "D", "v_opening": "12", "width": "-3"})


class TestProfiles(unittest.TestCase):
    def test_punch_tip_touches_the_origin(self):
        prof = sequence.punch_profile(Punch("P", 1.0), 1.0, 1.5, 12.0)
        self.assertAlmostEqual(float(prof[:, 1].min()), 0.0, places=6)
        self.assertAlmostEqual(float(prof[:, 1].max()), tooling.STANDARD["punch_height"])

    def test_gooseneck_is_set_back_at_the_front(self):
        gn = Punch("G", 1.0, style="gooseneck", relief=40.0)
        prof = sequence.punch_profile(gn, 1.0, 1.5, 12.0)
        H = tooling.STANDARD["punch_height"]
        # A point just in front of the tip line, halfway up: inside a straight
        # punch, clear of the gooseneck's neck.
        probe = np.array([[2.0, 0.45 * H]])
        straight = sequence.punch_profile(Punch("S", 1.0), 1.0, 1.5, 12.0)
        self.assertTrue(sequence._inside_by(straight, probe, 0.0)[0])
        self.assertFalse(sequence._inside_by(prof, probe, 0.0)[0])

    def test_die_v_and_formed_seat(self):
        die = Die("D", 16.0, 88.0, width=50.0, height=60.0)
        prof = sequence.die_profile(die, 16.0, 0.0)
        self.assertAlmostEqual(float(prof[:, 0].max() - prof[:, 0].min()), 50.0)
        self.assertAlmostEqual(float(prof[:, 1].min()), -60.0)
        bottom = float(prof[2, 1])
        self.assertAlmostEqual(bottom, -8.0 / math.tan(math.radians(44.0)), places=6)
        # Bent to 90 the sheet sits deeper in the V than bent to 30.
        deep = sequence.formed_die_top(math.radians(90), 1.5, 1.5, 16.0)
        shallow = sequence.formed_die_top(math.radians(30), 1.5, 1.5, 16.0)
        self.assertGreater(deep, shallow)

    def test_inside_by_tolerance(self):
        sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
        pts = np.array([[5, 5], [0.2, 5], [11, 5]])
        self.assertEqual(sequence._inside_by(sq, pts, 0.5).tolist(), [True, False, False])


class TestPressSettings(unittest.TestCase):
    def test_settings_reach_the_press(self):
        from partestimator.settings import Settings

        s = Settings(press_open_height_in=12.0, press_throat_depth_in=8.0)
        rules = s.check_rules()
        self.assertAlmostEqual(rules["press_open_height"], 304.8)
        opts = UnfoldOptions()
        for k, v in rules.items():
            if k.startswith("press_"):
                setattr(opts, k, v)
        press = sequence.Press.from_opts(opts)
        self.assertAlmostEqual(press.open_height, 304.8)
        self.assertAlmostEqual(press.throat_depth, 203.2)
        self.assertAlmostEqual(press.bed_length, 3048.0)


def _unfold(path):
    from partestimator.smt.pipeline import unfold_step

    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        return unfold_step(path, UnfoldOptions())


@unittest.skipUnless(HAVE_KERNEL, "needs the CAD kernel")
class TestSequenceOnParts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests import occparts

        cls.tmp = Path(tempfile.mkdtemp())
        T, R = occparts.T, occparts.R

        def mk(name, pts, width=3.0):
            with contextlib.redirect_stdout(io.StringIO()):
                p = occparts._write(occparts.section(pts, R, T, width),
                                    cls.tmp / f"{name}.step")
            return _unfold(p)

        with contextlib.redirect_stdout(io.StringIO()):
            cls.l_part = _unfold(occparts.l_bracket(cls.tmp))
            cls.z_part = _unfold(occparts.z_section(cls.tmp))
        cls.tight_z = mk("tz", [(0, 0), (2.0, 0), (2.0, 0.35), (4.0, 0.35)])
        cls.deep_u = mk("du", [(0, 4.0), (0, 0), (0.8, 0), (0.8, 4.0)])
        cls.hat = mk("hat", [(-1, 0), (0, 0), (0, 1.0), (1.5, 1.0), (1.5, 0), (2.5, 0)])
        with contextlib.redirect_stdout(io.StringIO()):
            cls.box = _unfold(occparts.open_box(cls.tmp))
            cls.zbox = _unfold(occparts.open_box(cls.tmp, height_in=1.0, sides_down=True,
                                                 name="zbox"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_box_walls_clear_a_shorter_punch(self):
        # The last two walls stand ~3.3 mm past the ends of their bends: the
        # punch is cut short to clear the end walls already up.
        self.assertEqual(len(self.box.bends), 4)
        s = sequence.find(self.box, UnfoldOptions())
        self.assertTrue(s.complete, [(st.bend_id, st.hits) for st in s.steps])
        cut = [st for st in s.steps if st.punch_len is not None]
        self.assertGreaterEqual(len(cut), 2)
        for st in cut:
            L = self.box.bends[st.bend_id].length_material
            self.assertGreaterEqual(st.punch_len, L - 2 * self.box.thickness - 1e-6)
            self.assertLess(st.punch_len, L + 2 * 5.0)

    def test_walls_hanging_down_clear_a_shorter_die(self):
        # Side walls bent down: made turned over, the end walls (25 mm, under
        # the die's height) hang down beside the die past the bend's ends.
        s = sequence.find(self.zbox, UnfoldOptions())
        self.assertTrue(s.complete, [(st.bend_id, st.hits) for st in s.steps])
        cut = [st for st in s.steps if st.die_len is not None]
        self.assertEqual(len(cut), 2)
        for st in cut:
            L = self.zbox.bends[st.bend_id].length_material
            self.assertGreaterEqual(st.die_len, L - 2 * self.zbox.thickness - 1e-6)
            self.assertIn(self.zbox.bends[st.bend_id].direction, (-1,))

    def test_the_simpler_side_goes_to_the_gauge(self):
        # Every wall is gauged on its own short flange, the base toward the
        # operator: never the base against the gauge.
        for part in (self.box, self.zbox):
            s = sequence.find(part, UnfoldOptions())
            short = min(st.gauge for st in s.steps)
            for st in s.steps:
                self.assertAlmostEqual(st.gauge, short, places=3)
                c = s.sequencer.check(frozenset(s.order()[:st.number - 1]),
                                      st.bend_id, st.side)
                self.assertLess(c.behind, 0.5)

    def test_plan_view_of_each_step(self):
        s = sequence.find(self.box, UnfoldOptions())
        first = sequence.top_view(s.sequencer, s, 0)
        last = sequence.top_view(s.sequencer, s, len(s.steps) - 1)
        # Flat to start with; by the last step three walls stand up.
        self.assertTrue(all(lying for _q, lying in first["faces"]))
        self.assertGreaterEqual(sum(not lying for _q, lying in last["faces"]), 3)
        x0, x1 = last["bend"]
        self.assertAlmostEqual(-x0, x1)
        st = s.steps[-1]
        if st.punch_len is not None:
            self.assertAlmostEqual(last["punch"], st.punch_len / 2.0)
        # The part lies between the gauge line and the operator.
        pts = np.vstack([q for q, _l in first["faces"]])
        self.assertAlmostEqual(float(pts[:, 1].min()), -first["gauge"], delta=1.0)

    def test_step_views_merge_the_flat_and_give_the_3d_thickness(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        QApplication.instance() or QApplication([])
        from partestimator.smt.gui import step_views as sv

        s = sequence.find(self.zbox, UnfoldOptions())
        # Step 1: nothing formed. Bar the flange about to fold (split at the
        # bend), the flat is ONE outline: flanges and bend zones merged.
        st0 = sv.step_state(s, 0)
        geo = sv.plan_geometry(self.zbox, st0)
        lying = [it for it in geo["items"] if it["kind"] == "lying"]
        self.assertEqual(len(lying), 2)                  # what stays + what folds
        self.assertEqual(sum(it["fold"] for it in lying), 1)
        self.assertEqual(sum(it["kind"] == "strip" for it in geo["items"]), 1)
        # The last step: walls formed both ways -- some hang down (dashed).
        last = sv.plan_geometry(self.zbox, sv.step_state(s, len(s.steps) - 1))
        walls = [it for it in last["items"] if it["kind"] == "wall"]
        self.assertTrue(any(w["down"] for w in walls))
        # After the bend: a solid. Faces on both sides of the sheet and its
        # edges, and the bend just made swept as an arc.
        after = sv.after_geometry(self.zbox, st0)
        kinds = {k for _d, k, _v, _c in after["polys"]}
        self.assertTrue({"cap", "side", "arc"} <= kinds, kinds)
        depths = [d for d, *_ in after["polys"]]
        self.assertEqual(depths, sorted(depths, reverse=True))   # back to front

    def test_load_says_which_face_is_up(self):
        from partestimator.smt.gui.step_views import load_text

        s = sequence.find(self.zbox, UnfoldOptions())
        for st in s.steps:
            lie, handle = load_text(self.zbox, st)
            up = self.zbox.bends[st.bend_id].direction >= 0
            self.assertEqual(lie, "Drawing face UP" if up else "Drawing face DOWN")
            self.assertEqual(handle == "--", not (st.flip or st.turn))

    def test_force_per_bend(self):
        from partestimator.smt.units import INCH, MM

        b = next(iter(self.box.bends.values()))
        opts = UnfoldOptions()
        t_metric = sequence.step_force(self.box, opts, b, MM)
        self.assertGreater(t_metric, 0.0)
        # Short tons are 0.907 of a metric ton: more of them.
        self.assertAlmostEqual(sequence.step_force(self.box, opts, b, INCH),
                               t_metric * 9806.65 / 8896.44, places=6)
        saved = b.v_die
        try:
            b.v_die = 2 * (saved or 8 * b.thickness)
            self.assertAlmostEqual(sequence.step_force(self.box, opts, b, MM),
                                   t_metric * (saved or 8 * b.thickness) / b.v_die,
                                   places=6)
        finally:
            b.v_die = saved

    def test_box_step_view_cuts_at_the_middle(self):
        s = sequence.find(self.box, UnfoldOptions())
        last = len(s.steps) - 1
        view = sequence.step_view(s.sequencer, s, last)
        # The end walls are beyond the cut: drawn as outlines, not cut lines
        # through the punch.
        self.assertTrue(view["beyond"])
        self.assertTrue(view["start"])
        self.assertIsNotNone(view["gauge"])
        top = view["die_top"]
        for line in view["start"]:
            # The start lies on the drawn die (inside face at the die top + t).
            self.assertGreaterEqual(float(np.min(line[:, 1])), top - 2 * self.box.thickness)

    def test_one_bend_and_its_back_gauge(self):
        s = sequence.find(self.l_part, UnfoldOptions())
        self.assertTrue(s.complete)
        self.assertEqual(len(s.steps), 1)
        st = s.steps[0]
        self.assertFalse(st.flip or st.turn)
        # Gauged on one of the two flat legs: 2.945 in or 1.945 in to the bend line.
        self.assertTrue(any(abs(st.gauge / 25.4 - g) < 0.02 for g in (1.945, 2.945)),
                        st.gauge / 25.4)

    def test_opposite_bends_turn_the_part_over(self):
        s = sequence.find(self.z_part, UnfoldOptions())
        self.assertTrue(s.complete)
        self.assertEqual([st.flip for st in s.steps], [False, True])
        self.assertEqual(s.handling, 1)

    def test_offset_too_short_hits_the_die(self):
        s = sequence.find(self.tight_z, UnfoldOptions())
        self.assertFalse(s.complete)
        self.assertIn("die", {w for st in s.steps for _when, w in st.hits})
        self.assertTrue(s.note)

    def test_deep_narrow_channel_hits_a_straight_punch(self):
        s = sequence.find(self.deep_u, UnfoldOptions())
        self.assertFalse(s.complete)
        last = s.steps[-1]
        self.assertIn(("end", "punch"), last.hits)

    def test_hat_forms_with_one_setup_and_one_turn_over(self):
        s = sequence.find(self.hat, UnfoldOptions())
        self.assertTrue(s.complete, [st.hits for st in s.steps])
        self.assertEqual(s.setups, 1)
        self.assertEqual(sum(st.flip for st in s.steps), 1)
        # The outer bends (one way) come before the inner ones (the other).
        dirs = [self.hat.bends[st.bend_id].direction for st in s.steps]
        self.assertEqual(dirs[0], dirs[1])
        self.assertEqual(dirs[2], dirs[3])
        self.assertNotEqual(dirs[0], dirs[2])

    def test_inner_bends_first_does_not_form(self):
        # Form the two inner bends first and the outer flanges swing into the
        # tools: an order set by hand is checked as it stands.
        auto = sequence.find(self.hat, UnfoldOptions())
        inner = [st.bend_id for st in auto.steps[2:]]
        outer = [st.bend_id for st in auto.steps[:2]]
        manual = sequence.evaluate(self.hat, UnfoldOptions(), inner + outer)
        self.assertTrue(manual.manual)
        self.assertEqual(manual.order(), inner + outer)
        self.assertEqual(len(manual.steps), 4)

    def test_setups_kept_together(self):
        part = self.hat
        a = ToolPair(Punch("PA", 1.5), Die("DA", 12.0))
        b = ToolPair(Punch("PB", 1.5), Die("DB", 12.5))
        ids = sorted(part.bends)
        saved = {i: part.bends[i].tool for i in ids}
        try:
            for i, bid in enumerate(ids):
                part.bends[bid].tool = a if i % 2 == 0 else b
            s = sequence.find(part, UnfoldOptions())
            keys = [st.setup for st in s.steps]
            self.assertLessEqual(s.setups, 3, keys)
        finally:
            for bid, t in saved.items():
                part.bends[bid].tool = t

    def _with_tools(self, part, pairs):
        """Put bend i on pairs[i % len(pairs)]; returns the saved tools."""
        ids = sorted(part.bends)
        saved = {i: part.bends[i].tool for i in ids}
        for i, bid in enumerate(ids):
            part.bends[bid].tool = pairs[i % len(pairs)]
        return saved

    @staticmethod
    def _restore(part, saved):
        for bid, t in saved.items():
            part.bends[bid].tool = t

    def test_box_is_set_up_from_the_rack(self):
        rack = tooling.parse_sections(RACK, "mm")
        pair = ToolPair(Punch("P", 0.8, 88, units="mm", style="gooseneck", sections=rack),
                        Die("D", 10.0, 88, units="mm", sections=rack))
        saved = self._with_tools(self.box, [pair])
        try:
            s = sequence.find(self.box, UnfoldOptions())
            self.assertTrue(s.complete, [st.hits for st in s.steps])
            self.assertEqual(s.setups, 1)
            (su,) = s.plan.setups
            (st,) = su.stations
            self.assertEqual(st.steps, [1, 2, 3, 4])
            have = {(p.length, p.side): p.count for p in rack}
            for L, side in st.punch_combo.pieces:
                self.assertIn((L, side), have)
            for step in s.steps:
                self.assertEqual((step.setup_no, step.station), (1, 1))
                self.assertIsNotNone(step.win_punch.offsets(st.punch_combo, 40.0))
            # The last wall is boxed in at both ends: the punch has a longest.
            last = s.steps[-1].win_punch
            self.assertTrue(math.isfinite(last.lim_p) and math.isfinite(last.lim_n))
        finally:
            self._restore(self.box, saved)

    def test_a_length_the_rack_cannot_make_is_an_error(self):
        from partestimator.smt.checks import sequence_findings

        solid = tooling.parse_sections("500", "mm")
        pair = ToolPair(Punch("P", 0.8, 88, units="mm", style="gooseneck", sections=solid),
                        Die("D", 10.0, 88, units="mm"))
        saved = self._with_tools(self.box, [pair])
        try:
            s = sequence.find(self.box, UnfoldOptions())
            found = [f for f in sequence_findings(self.box, s) if f.code == "setup"]
            self.assertTrue(found)
            self.assertIn("rack", found[0].text)
        finally:
            self._restore(self.box, saved)

    def test_two_pairs_of_one_height_stage_on_one_bed(self):
        a = ToolPair(Punch("PA", 1.5, height=100.0), Die("DA", 12.0, height=60.0))
        b = ToolPair(Punch("PB", 3.0, height=120.0), Die("DB", 16.0, height=40.0))
        saved = self._with_tools(self.hat, [a, b])
        try:
            s = sequence.find(self.hat, UnfoldOptions())
            self.assertTrue(s.complete, [st.hits for st in s.steps])
            self.assertEqual(s.setups, 1)
            (su,) = s.plan.setups
            self.assertEqual(len(su.stations), 2)
            self.assertGreaterEqual(su.gaps[0], 10.0)
            self.assertEqual(su.span, sum(x.extent for x in su.stations) + su.gaps[0])
        finally:
            self._restore(self.hat, saved)

    def test_pairs_of_different_heights_are_separate_setups(self):
        a = ToolPair(Punch("PA", 1.5, height=100.0), Die("DA", 12.0, height=60.0))
        b = ToolPair(Punch("PB", 3.0, height=127.0), Die("DB", 16.0, height=60.0))
        saved = self._with_tools(self.hat, [a, b])
        try:
            s = sequence.find(self.hat, UnfoldOptions())
            # The hat's order alternates the two, so at least two setups,
            # and never two heights in one.
            self.assertGreaterEqual(s.setups, 2)
            for su in s.plan.setups:
                heights = {x.punch.height + x.die.height for x in su.stations}
                self.assertEqual(len(heights), 1)
        finally:
            self._restore(self.hat, saved)

    def test_a_short_bed_splits_the_stations(self):
        a = ToolPair(Punch("PA", 1.5, height=100.0), Die("DA", 12.0, height=60.0))
        b = ToolPair(Punch("PB", 3.0, height=120.0), Die("DB", 16.0, height=40.0))
        saved = self._with_tools(self.hat, [a, b])
        try:
            width = 3.0 * 25.4
            s = sequence.find(self.hat, UnfoldOptions(),
                              press=sequence.Press(bed_length=width * 1.5))
            # No room for two stations: one per setup, and the order that
            # keeps the pairs together (3 setups) beats alternating them (4).
            self.assertEqual(s.setups, 3)
            for su in s.plan.setups:
                self.assertEqual(len(su.stations), 1)
        finally:
            self._restore(self.hat, saved)

    def test_press_too_low_to_load(self):
        # Punch 101.6 + die 63.5 mm in a 160 mm opening: no room for the sheet.
        s = sequence.find(self.hat, UnfoldOptions(),
                          press=sequence.Press(open_height=160.0))
        hits = {w for st in s.steps for _when, w in st.hits}
        self.assertTrue(any("open height" in h for h in hits), hits)

    def test_findings_name_the_step(self):
        from partestimator.smt.checks import ERROR, sequence_findings

        s = sequence.find(self.tight_z, UnfoldOptions())
        fs = sequence_findings(self.tight_z, s)
        self.assertTrue(fs)
        self.assertEqual(fs[0].severity, ERROR)
        self.assertEqual(fs[0].code, "collision")
        self.assertIn("step 2", fs[0].text)
        self.assertIn("die", fs[0].text)

    def test_collision_fix_for_a_deep_channel(self):
        s = sequence.find(self.deep_u, UnfoldOptions())
        i = next(i for i, st in enumerate(s.steps) if st.hits)
        fix = sequence.suggest_fix(s, i)
        self.assertIsNotNone(fix)
        self.assertIn("punch", fix.text)
        self.assertTrue(fix.pair.punch.recommended)
        # The bend keeps its own tooling: the fix is only tried.
        self.assertIsNone(self.deep_u.bends[s.steps[i].bend_id].tool)
        from partestimator.smt.checks import sequence_findings

        text = sequence_findings(self.deep_u, s)[0].text
        self.assertIn("It would clear with", text)

    def test_no_fix_for_an_offset_too_short(self):
        s = sequence.find(self.tight_z, UnfoldOptions())
        i = next(i for i, st in enumerate(s.steps) if st.hits)
        self.assertIsNone(sequence.suggest_fix(s, i))
        self.assertIsNone(sequence.suggest_fix(s, 0) if s.steps[0].ok else None)

    def test_step_view(self):
        s = sequence.find(self.z_part, UnfoldOptions())
        v = sequence.step_view(s.sequencer, s, 1)
        self.assertTrue(v["part"])
        self.assertAlmostEqual(float(v["punch"][:, 1].min()), 0.0, places=6)
        # The part is drawn round the punch tip, which is at the origin.
        allp = np.vstack(v["part"])
        self.assertLess(float(np.abs(allp).min()), 5.0)


if __name__ == "__main__":
    unittest.main()
