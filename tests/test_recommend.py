"""Tooling recommendations for a bend the library cannot form: the mate
for a tool you have, else a whole pair; and the warning text.

Runs on the synthetic U-channel (t = 2 mm, R = 2 mm, 90° bends, CRS), with
no CAD kernel.
"""
from __future__ import annotations

import unittest

from partestimator.smt.checks import find_problems
from partestimator.smt.config import UnfoldOptions
from partestimator.smt.model2d import recompute
from partestimator.smt.recommend import describe, recommend
from partestimator.smt.report import resolve_material
from partestimator.smt.tooling import (Die, Library, Punch, Rules,
                                       auto_assign, needs_rec, pair_problems)

from tests import synthetic


def _setup(lib):
    part = synthetic.u_channel()
    opts = UnfoldOptions(material="CRS", tooling=lib)
    mat = resolve_material(part, opts)
    auto_assign(part, lib, mat, opts.method, Rules.from_opts(opts))
    recompute(part, opts)
    bend = part.bends[sorted(part.bends)[0]]
    return part, opts, mat, bend


def _recs(lib, units="mm", **kw):
    part, opts, mat, bend = _setup(lib)
    rules = Rules.from_opts(opts)
    return recommend(bend, lib, part, mat, opts.method, rules, units, **kw), \
        (part, opts, mat, bend, rules)


class TestRecommend(unittest.TestCase):
    def test_a_die_for_the_punch_you_have(self):
        lib = Library([Punch("P1", 1.5, 88, units="mm")], [Die("D40", 40.0, units="mm")])
        recs, (part, opts, mat, bend, rules) = _recs(lib)
        self.assertTrue(recs)
        best = recs[0]
        self.assertEqual(best.kind, "die")
        self.assertEqual(best.pair.punch.name, "P1")
        self.assertTrue(best.pair.die.recommended)
        self.assertFalse(best.pair.punch.recommended)
        # It forms the bend within tolerance and passes every pairing rule.
        self.assertLessEqual(best.diff, opts.radius_match_tol)
        self.assertEqual(pair_problems(bend, best.pair, part, mat, rules), [])
        self.assertIn(best.pair.die.v_opening, (12.0, 16.0))          # catalogue V
        self.assertEqual(best.pair.die.angle, 88.0)

    def test_a_punch_for_the_die_you_have(self):
        lib = Library([Punch("P6", 6.0, units="mm")], [Die("D12", 12.0, units="mm")])
        recs, _ctx = _recs(lib)
        best = recs[0]
        self.assertEqual(best.kind, "punch")
        self.assertEqual(best.pair.die.name, "D12")
        self.assertAlmostEqual(best.pair.punch.tip_radius, 2.0)
        self.assertAlmostEqual(best.radius, 2.0)

    def test_a_whole_pair_when_nothing_you_have_works(self):
        for lib in (Library([Punch("P6", 6.0, units="mm")], [Die("D40", 40.0, units="mm")]),
                    Library()):
            recs, (part, opts, mat, bend, rules) = _recs(lib)
            self.assertTrue(recs)
            self.assertTrue(all(r.kind == "pair" for r in recs))
            self.assertTrue(recs[0].pair.punch.recommended and recs[0].pair.die.recommended)
            self.assertLessEqual(recs[0].diff, recs[-1].diff)

    def test_inch_series(self):
        recs, _ctx = _recs(Library(), units="in")
        v_in = recs[0].pair.die.v_opening / 25.4
        self.assertTrue(any(abs(v_in - s) < 1e-9 for s in (0.5, 0.625)), v_in)
        self.assertIn("in", describe(recs[0].pair.die))

    def test_die_angle_leaves_springback_room(self):
        part, opts, mat, bend = _setup(Library())
        bend.angle = 3.14159 * 100 / 180              # 80° included
        recs = recommend(bend, Library(), part, mat, opts.method, Rules.from_opts(opts))
        self.assertTrue(recs)
        self.assertLessEqual(recs[0].pair.die.angle, 78.0)
        self.assertLessEqual(recs[0].pair.punch.angle, recs[0].pair.die.angle)

    def test_nothing_needed_when_the_library_has_a_pair(self):
        lib = Library([Punch("P2", 2.0, units="mm")], [Die("D12", 12.0, units="mm")])
        part, opts, mat, bend = _setup(lib)
        self.assertFalse(needs_rec(bend, lib, part, mat, opts.method, Rules.from_opts(opts)))
        self.assertFalse(any("Recommended" in f.text for f in find_problems(part, opts)))


class TestWarnings(unittest.TestCase):
    def test_no_tooling_warning_names_the_mate(self):
        lib = Library([Punch("P1", 1.5, 88, units="mm")], [Die("D40", 40.0, units="mm")])
        part, opts, mat, bend = _setup(lib)
        f = next(f for f in find_problems(part, opts) if f.code == "tool_none")
        self.assertIn("Recommended: die V", f.text)
        self.assertIn("for your punch P1", f.text)

    def test_unsuitable_choice_gets_a_recommendation(self):
        lib = Library([Punch("P1", 1.5, 88, units="mm")], [Die("D40", 40.0, units="mm")])
        part, opts, mat, bend = _setup(lib)
        bend.tool = lib.pairs()[0]
        recompute(part, opts)
        f = next(f for f in find_problems(part, opts) if f.code == "tool_unsuitable")
        self.assertIn("Recommended:", f.text)

    def test_recommended_tool_in_use_is_flagged(self):
        lib = Library([Punch("P1", 1.5, 88, units="mm")], [Die("D40", 40.0, units="mm")])
        recs, (part, opts, mat, bend, rules) = _recs(lib)
        bend.tool = recs[0].pair
        recompute(part, opts)
        fs = find_problems(part, opts)
        new = [f for f in fs if f.code == "tool_new"]
        self.assertTrue(new)
        self.assertIn("not in the library", new[0].text)
        self.assertFalse(any(f.code in ("tool_none", "tool_unsuitable") and
                             f.bends == (bend.id,) for f in fs))
        self.assertIn("NEW", bend.tool.name)



if __name__ == "__main__":
    unittest.main()
