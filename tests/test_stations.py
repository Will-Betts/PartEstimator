"""Sectioned tooling on the rack, and the setups the bend sequence builds
from it (smt/stations.py): pure, no CAD kernel."""
from __future__ import annotations

import math
import shutil
import tempfile
import unittest
from pathlib import Path

from partestimator.smt import tooling
from partestimator.smt.stations import (
    Combo, StepNeed, Window, combos, plan, stock, use,
)
from partestimator.smt.tooling import Die, Library, Punch, ToolingError, parse_sections

INF = math.inf
SET = "25x2 30 35 40 45 50 100 100L 100R 200 300 500"
DIE_SET = "25x2 30 35 40 45 50 100 200 300 500"


def _punch(name="P", sections=SET, height=100.0, **kw):
    return Punch(name, 1.0, 88, units="mm", height=height,
                 sections=parse_sections(sections, "mm"), **kw)


def _die(name="D", sections=DIE_SET, height=60.0):
    return Die(name, 12.0, 88, units="mm", height=height,
               sections=parse_sections(sections, "mm"))


def _need(n, half, punch=None, die=None, lim_p=INF, lim_n=INF, horn_p=INF, horn_n=INF,
          t=1.5, key=None):
    punch = punch or _punch()
    die = die or _die()
    return StepNeed(n, key or f"{punch.name} / {die.name}", punch, die,
                    punch.height_or_standard + die.height_or_standard,
                    Window(half, half - t, lim_p, lim_n, horn_p, horn_n),
                    Window(half, half - t))


class TestSections(unittest.TestCase):
    def test_a_set_reads_with_counts_and_horns(self):
        p = parse_sections("25x2 25 30 100L 100R 500", "mm")
        got = {(x.length, x.side): x.count for x in p}
        self.assertEqual(got, {(25.0, ""): 3, (30.0, ""): 1, (500.0, ""): 1,
                               (100.0, "L"): 1, (100.0, "R"): 1})
        self.assertIsNone(parse_sections("  ", "mm"))

    def test_inch_rows_are_held_in_mm(self):
        (p,) = parse_sections("48", "in")
        self.assertAlmostEqual(p.length, 48 * 25.4)

    def test_nonsense_is_refused(self):
        with self.assertRaises(ToolingError):
            parse_sections("25 thirty", "mm")

    def test_sections_and_horn_round_trip(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            lib = Library([_punch(horn=35.0)], [_die(), Die("SOLID", 16.0, units="in",
                                                            sections=parse_sections("48", "in"))])
            tooling.save_library(lib, tmp)
            back, problems = tooling.load_library(tmp)
            self.assertEqual(problems, [])
            self.assertEqual(back.punch("P").sections, lib.punches[0].sections)
            self.assertAlmostEqual(back.punch("P").horn, 35.0)
            self.assertTrue(back.punch("P").has_horns)
            self.assertEqual(len(back.die("SOLID").sections), 1)
            self.assertIsNone(Punch("X", 1.0).sections)
            self.assertEqual(Punch("X", 1.0).horn_or_standard, 40.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestCombos(unittest.TestCase):
    def setUp(self):
        self.pieces = parse_sections(SET, "mm")
        self.by_len = {}
        for c in combos(self.pieces):
            if not (c.horn_l or c.horn_r):
                self.by_len.setdefault(c.length, c)

    def test_fewest_pieces_for_each_length(self):
        self.assertEqual(self.by_len[500.0].n, 1)
        self.assertEqual(self.by_len[800.0].n, 2)          # 500 + 300
        self.assertEqual(self.by_len[145.0].n, 2)          # 100 + 45

    def test_the_whole_set(self):
        self.assertEqual(max(c.length for c in combos(self.pieces)), 1550.0)

    def test_a_horn_goes_on_its_own_end_once(self):
        both = [c for c in combos(self.pieces) if c.horn_l and c.horn_r]
        self.assertTrue(both)
        for c in both:
            self.assertEqual(sum(1 for _L, s in c.pieces if s == "L"), 1)
            self.assertEqual(sum(1 for _L, s in c.pieces if s == "R"), 1)

    def test_what_is_used_is_not_there_for_the_next(self):
        counts = use(stock(self.pieces), self.by_len[500.0])
        self.assertNotIn(500.0, {c.length for c in combos(self.pieces, counts)
                                 if c.n == 1})

    def test_labels_put_horns_at_their_ends(self):
        c = Combo(((300.0, ""), (100.0, "L"), (100.0, "R")), 500.0, True, True)
        self.assertEqual(c.label("mm"), "100L + 300 + 100R")


class TestWindow(unittest.TestCase):
    def test_free_both_ends_takes_the_bend_line_or_longer(self):
        w = Window(100.0, 98.5)
        self.assertEqual(w.shortest, 200.0)
        self.assertIsNone(w.offsets(Combo((), 190.0)))
        self.assertIsNotNone(w.offsets(Combo((), 1500.0)))

    def test_boxed_in_both_ends_has_a_longest(self):
        w = Window(100.0, 98.5, lim_p=101.0, lim_n=101.0)
        self.assertIsNotNone(w.offsets(Combo((), 200.0)))
        self.assertIsNone(w.offsets(Combo((), 205.0)))

    def test_one_end_blocked_moves_the_part_off_the_middle(self):
        w = Window(100.0, 98.5, lim_p=101.0)
        lo, hi = w.offsets(Combo((), 500.0))
        # The tool's +X end may stop 101 past the bend's middle at most.
        self.assertGreaterEqual(250.0 - hi, 100.0 - 1e-6)
        self.assertLessEqual(250.0 - lo, 101.0 + 1e-6)

    def test_a_horn_reaches_past_a_low_body_limit(self):
        # Body blocked at 70 on each end (a return flange over it), the tip
        # free: only horns at both ends reach the 98.5 the bend needs.
        w = Window(100.0, 98.5, lim_p=70.0, lim_n=70.0)
        self.assertIsNone(w.offsets(Combo((), 200.0)))
        horned = Combo(((100.0, "L"), (100.0, "R")), 200.0, True, True)
        self.assertIsNotNone(w.offsets(horned, horn_len=40.0))
        self.assertIsNone(w.offsets(horned, horn_len=20.0))


class TestPlan(unittest.TestCase):
    def test_one_length_serves_several_steps(self):
        p = plan([_need(1, 150.0), _need(2, 150.0), _need(3, 60.0, lim_p=61.0)], 3048.0)
        self.assertEqual(len(p.setups), 1)
        (st,) = p.setups[0].stations
        self.assertEqual(st.steps, [1, 2, 3])
        self.assertEqual(st.punch_combo.length, 300.0)
        self.assertEqual(st.punch_combo.n, 1)
        self.assertGreater(st.offsets[3], 0.0)           # off the middle, away from P

    def test_a_boxed_in_step_gets_its_own_station(self):
        p = plan([_need(1, 150.0), _need(2, 100.0, lim_p=101.0, lim_n=101.0)], 3048.0)
        (su,) = p.setups
        self.assertEqual(len(su.stations), 2)
        lengths = sorted(s.punch_combo.length for s in su.stations)
        self.assertEqual(lengths, [200.0, 300.0])
        self.assertGreater(su.span, 500.0)               # with a gap
        self.assertEqual(su.gaps, [10.0])                # nothing in the way: the clearance

    def test_different_total_heights_need_another_setup(self):
        tall = _punch("TALL", height=120.0)
        p = plan([_need(1, 150.0), _need(2, 150.0, punch=tall)], 3048.0)
        self.assertEqual(len(p.setups), 2)

    def test_same_total_height_stages_on_one_bed(self):
        tall, low = _punch("TALL", height=120.0), _die("LOW", height=40.0)
        p = plan([_need(1, 150.0), _need(2, 150.0, punch=tall, die=low)], 3048.0)
        (su,) = p.setups
        self.assertEqual({s.key for s in su.stations}, {"P / D", "TALL / LOW"})
        self.assertEqual(p.by_step[1][0], p.by_step[2][0])

    def test_a_short_bed_splits_the_setup(self):
        p = plan([_need(1, 150.0), _need(2, 100.0, lim_p=101.0, lim_n=101.0)], 450.0)
        self.assertEqual(len(p.setups), 2)

    def test_two_stations_share_the_rack(self):
        # Two boxed-in 500s with one punch: only one 500 on the rack, so the
        # second is made up of others.
        a = _need(1, 250.0, lim_p=251.0, lim_n=251.0)
        b = _need(2, 240.0, lim_p=241.0, lim_n=241.0)
        p = plan([a, b], 3048.0)
        (su,) = p.setups
        used = [L for s in su.stations for L, side in s.punch_combo.pieces if L == 500.0]
        self.assertLessEqual(len(used), 1)

    def test_a_length_the_rack_cannot_make_is_flagged(self):
        solid = _punch("SOLID", sections="48")
        p = plan([_need(1, 300.0, punch=solid, lim_p=301.0, lim_n=301.0)], 3048.0)
        (su,) = p.setups
        self.assertIn("rack", su.note)

    def test_a_tool_without_sections_is_any_length(self):
        free = Punch("FREE", 1.0, height=100.0)
        p = plan([_need(1, 123.4, punch=free)], 3048.0)
        st = p.setups[0].stations[0]
        self.assertTrue(st.punch_combo.any_length)
        self.assertAlmostEqual(st.punch_combo.length, 246.8)


if __name__ == "__main__":
    unittest.main()
