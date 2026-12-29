"""Per-bend tooling: the punch and die files, which pairs suit a bend, the
auto-pick, and what an actual bend radius different from the CAD radius does
to the flat.

Pure Python + numpy on the synthetic parts; no CAD kernel, no Qt.

The flat is checked against hand arithmetic. With the OUTSIDE dimensions of the
formed part held, a bend developed at radius R' instead of the CAD radius R
gives

    flat = sum(outside dims) - sum(BD(R'))

so the U-channel (outside 100 + 30 + 30, two 90 degree bends, t = 2) at R' is
160 - 2 * BD(R').
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from partestimator.smt import tooling
from partestimator.smt.allowance import bend_allowance, bend_deduction
from partestimator.smt.config import UnfoldOptions
from partestimator.smt.materials import air_bend_tonnage, get_material
from partestimator.smt.report import bend_table, manufacturability_warnings
from partestimator.smt.tooling import Die, Library, Punch, Rules, ToolPair
from partestimator.smt.unfold import assign_allowances, solve

from tests import synthetic
from tests.synthetic import BA, BD, EXPECTED_FLAT, K, R, T
from tests.test_unfold import U_INNER, Z_INNER, flat_extent

CRS = get_material("CRS")          # air_radius_coeff 0.156
IN = 25.4
RULES = Rules()                    # 0.030 in, 6t..12t, prefer 8t, 2 deg


def _opts(**kw):
    kw.setdefault("k_factor", K)
    kw.setdefault("material", "CRS")
    return UnfoldOptions(**kw)


def _flat(part, opts):
    assign_allowances(part, opts)
    return flat_extent(solve(part, opts), U_INNER)


def _bd(r):
    return bend_deduction(math.pi / 2, r, T, K)


def _pair(tip=R, v=16.0, p_angle=88.0, d_angle=88.0, pname="P", dname="D"):
    return ToolPair(Punch(pname, tip, p_angle, units="mm"),
                    Die(dname, v, d_angle, units="mm"))


class TestPairRadius(unittest.TestCase):
    def test_air_takes_the_larger_of_punch_and_natural(self):
        self.assertAlmostEqual(_pair(0.5, 16.0).radius(CRS, "air"), 0.156 * 16.0)
        self.assertAlmostEqual(_pair(6.0, 16.0).radius(CRS, "air"), 6.0)

    def test_bottoming_and_coining_take_the_punch(self):
        self.assertAlmostEqual(_pair(0.5, 16.0).radius(CRS, "bottoming"), 0.5)
        self.assertAlmostEqual(_pair(0.5, 16.0).radius(CRS, "coining"), 0.5)

    def test_radius_follows_the_material(self):
        springy = SimpleNamespace(air_radius_coeff=0.20)
        self.assertAlmostEqual(_pair(0.1, 20.0).radius(springy, "air"), 4.0)

    def test_one_punch_many_dies(self):
        lib = Library([Punch("P", 1.0, units="mm")],
                      [Die("V12", 12.0, units="mm"), Die("V16", 16.0, units="mm")])
        self.assertEqual([p.name for p in lib.pairs()], ["P / V12", "P / V16"])


class TestLibraryFiles(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def test_missing_files_are_an_empty_library(self):
        lib, problems = tooling.load_library(self.dir)
        self.assertEqual((lib.punches, lib.dies, problems), ([], [], []))
        self.assertFalse(lib)

    def test_ensure_files_writes_headers_once(self):
        tooling.ensure_files(self.dir)
        punches = (self.dir / "punches.csv").read_text(encoding="utf-8")
        self.assertEqual(punches.strip(), ",".join(tooling.PUNCH_HEADER))
        (self.dir / "dies.csv").write_text("name,v_opening\nV1,1\n", encoding="utf-8")
        tooling.ensure_files(self.dir)                       # never overwrites
        self.assertIn("V1", (self.dir / "dies.csv").read_text(encoding="utf-8"))

    def test_round_trip_keeps_units_angles_and_ratings(self):
        lib = Library(
            [Punch("P-1/16", 0.0625 * IN, 88.0, None, "in", "gooseneck"),
             Punch("P-R1", 1.0, 30.0, tooling._load_per_mm(100.0, "mm"), "mm")],
            [Die("V0.50", 0.5 * IN, 85.0, tooling._load_per_mm(20.0, "in"), "in")],
        )
        tooling.save_library(lib, self.dir)
        text = (self.dir / "punches.csv").read_text(encoding="utf-8")
        self.assertIn("P-1/16,0.0625,88,,in,gooseneck", text)
        self.assertIn("P-R1,1,30,100,mm,", text)
        self.assertIn("V0.50,0.5,85,20,in,",
                      (self.dir / "dies.csv").read_text(encoding="utf-8"))
        back, problems = tooling.load_library(self.dir)
        self.assertEqual(problems, [])
        self.assertEqual(back.punches, lib.punches)
        for a, b in zip(back.dies, lib.dies):
            self.assertEqual(a.name, b.name)
            self.assertAlmostEqual(a.max_load, b.max_load, places=9)

    def test_ratings_convert_to_newtons_per_mm(self):
        self.assertAlmostEqual(tooling._load_per_mm(1.0, "in"), 8896.44 / 304.8)
        self.assertAlmostEqual(tooling._load_per_mm(1.0, "mm"), 9806.65 / 1000.0)

    def test_blank_angle_is_88(self):
        p = tooling.parse_punch({"name": "P", "tip_radius": "0.03"}, 2)
        self.assertEqual(p.angle, 88.0)
        self.assertIsNone(p.max_load)
        self.assertAlmostEqual(p.tip_radius, 0.03 * IN)

    def test_bad_rows_are_skipped_and_reported(self):
        (self.dir / "punches.csv").write_text(
            "name,tip_radius,angle,max_tons_per_ft,units,notes\n"
            "good,0.03,,,in,\n"
            ",0.03,,,in,\n"
            "letters,abc,,,in,\n"
            "no-radius,,,,in,\n"
            "bad-angle,0.03,200,,in,\n"
            "neg-rating,0.03,,-5,in,\n"
            "feet,0.03,,,ft,\n"
            "good,0.06,,,in,\n"
            ",,,,,\n",
            encoding="utf-8",
        )
        (self.dir / "dies.csv").write_text(
            "name,v_opening,angle,max_tons_per_ft,units,notes\n"
            "zero,0,,,in,\n", encoding="utf-8")
        lib, problems = tooling.load_library(self.dir)
        self.assertEqual([p.name for p in lib.punches], ["good"])
        self.assertEqual(lib.dies, [])
        self.assertEqual(len(problems), 8, problems)
        self.assertTrue(problems[-1].startswith("dies.csv"))


class TestWhichPairsSuit(unittest.TestCase):
    def setUp(self):
        self.part = synthetic.u_channel()
        self.bend = next(iter(self.part.bends.values()))       # 90 deg, t = 2

    def why(self, pair, rules=RULES):
        return tooling.pair_problems(self.bend, pair, self.part, CRS, rules)

    def test_standard_pair_suits(self):
        self.assertEqual(self.why(_pair(v=16.0)), [])

    def test_punch_must_fit_the_die(self):
        self.assertIn("punch angle", self.why(_pair(p_angle=90.0, d_angle=85.0))[0])

    def test_v_must_suit_the_thickness(self):
        self.assertIn("too narrow", self.why(_pair(v=10.0))[0])     # 5t
        self.assertIn("too wide", self.why(_pair(v=26.0))[0])       # 13t
        self.assertEqual(self.why(_pair(v=12.0)), [])               # 6t, inclusive
        self.assertEqual(self.why(_pair(v=24.0)), [])               # 12t

    def test_die_must_reach_the_angle(self):
        # 90 deg bend, 90 included: an 88 deg die is exactly the 2 deg margin.
        self.assertEqual(self.why(_pair(p_angle=88.0, d_angle=88.0)), [])
        self.assertIn("cannot reach", self.why(_pair(p_angle=88.0, d_angle=89.0))[0])
        self.bend.angle = math.radians(120.0)                       # 60 included
        self.assertIn("cannot reach", self.why(_pair())[0])
        self.assertEqual(self.why(_pair(p_angle=30.0, d_angle=30.0)), [])

    def test_ratings_are_checked_only_when_given(self):
        need = air_bend_tonnage(1.0, T, 16.0, CRS, newtons_per_unit=1.0)
        weak = ToolPair(Punch("P", R, units="mm", max_load=need * 0.9),
                        Die("D", 16.0, units="mm"))
        strong = ToolPair(Punch("P", R, units="mm", max_load=need * 1.1),
                          Die("D", 16.0, units="mm", max_load=need * 1.1))
        self.assertIn("punch rated", self.why(weak)[0])
        self.assertEqual(self.why(strong), [])

    def test_flange_must_sit_on_the_die(self):
        wide = Rules(vt_max=50.0)
        self.assertTrue(any("flange" in w for w in self.why(_pair(v=60.0), wide)))


class TestAutoPick(unittest.TestCase):
    def lib(self, *punch_radii, dies=(("D", 16.0, 88.0),)):
        return Library(
            [Punch(f"P{r:g}", r, units="mm") for r in punch_radii],
            [Die(n, v, a, units="mm") for n, v, a in dies],
        )

    def test_picks_the_closest_suitable_radius_in_range(self):
        part = synthetic.u_channel()
        # Bottoming: each pair's radius is its punch radius.
        tooling.auto_assign(part, self.lib(R + 0.5, R + 0.2, R + 3.0), CRS,
                            "bottoming", RULES)
        for b in part.bends.values():
            self.assertEqual(b.tool.name, f"P{R + 0.2:g} / D")
            self.assertTrue(b.radius_matched)

    def test_never_picks_outside_the_range(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, self.lib(R + 3.0), CRS, "bottoming", RULES)
        for b in part.bends.values():
            self.assertIsNone(b.tool)
            self.assertIs(b.radius_matched, False)

    def test_never_picks_an_unsuitable_pair(self):
        part = synthetic.u_channel()
        # Exact radius but the die is 5t: unsuitable, so not picked.
        tooling.auto_assign(part, self.lib(R, dies=(("V5t", 10.0, 88.0),)), CRS,
                            "bottoming", RULES)
        self.assertTrue(all(b.tool is None for b in part.bends.values()))

    def test_tie_goes_to_v_nearest_preferred(self):
        part = synthetic.u_channel()
        lib = self.lib(R, dies=(("A-V12", 12.0, 88.0), ("B-V16", 16.0, 88.0)))
        tooling.auto_assign(part, lib, CRS, "bottoming", RULES)
        self.assertTrue(all(b.tool.die.name == "B-V16" for b in part.bends.values()))

    def test_tie_goes_to_the_pair_other_bends_use(self):
        part = synthetic.u_channel()
        ids = sorted(part.bends)
        # The second bend is sharper: only the 84 deg die reaches it. The first
        # could use either (same radius, same V) and so takes the one the
        # second already needs -- one setup instead of two -- even though the
        # other sorts first by name.
        part.bends[ids[1]].angle = math.radians(94.0)          # 86 included
        lib = Library([Punch("P84", R, 84.0, units="mm")],
                      [Die("A-88", 16.0, 88.0, units="mm"),
                       Die("Z-84", 16.0, 84.0, units="mm")])
        tooling.auto_assign(part, lib, CRS, "bottoming", RULES)
        self.assertEqual(part.bends[ids[1]].tool.die.name, "Z-84")
        self.assertEqual(part.bends[ids[0]].tool.die.name, "Z-84")
        self.assertEqual(tooling.setup_count(part), 1)

    def test_tolerance_edge_is_inclusive(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, self.lib(R + RULES.tol_mm), CRS, "bottoming", RULES)
        self.assertTrue(all(b.tool is not None for b in part.bends.values()))

    def test_empty_library_leaves_cad_radius_unflagged(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, Library(), CRS, "air", RULES)
        for b in part.bends.values():
            self.assertIsNone(b.tool)
            self.assertIsNone(b.radius_matched)

    def test_candidates_list_suitable_first(self):
        part = synthetic.u_channel()
        b = next(iter(part.bends.values()))
        lib = self.lib(R, R + 3.0, dies=(("V5t", 10.0, 88.0), ("V8t", 16.0, 88.0)))
        cs = tooling.candidates(b, lib, part, CRS, "bottoming", RULES)
        self.assertEqual([(c.ok, c.in_range) for c in cs],
                         [(True, True), (True, False), (False, True), (False, False)])


class TestActualRadiusFlat(unittest.TestCase):
    def test_cad_radius_is_unchanged(self):
        part = synthetic.u_channel()
        self.assertAlmostEqual(_flat(part, _opts()), EXPECTED_FLAT, places=6)
        for b in part.bends.values():
            self.assertAlmostEqual(b.flat_width, BA, places=9)
            self.assertEqual(b.radius_source, "cad")

    def test_pair_radius_holds_outside_dimensions(self):
        r2 = 4.0
        part = synthetic.u_channel()
        for b in part.bends.values():
            tooling.set_tool(b, _pair(tip=r2, v=20.0))
        flat = _flat(part, _opts(method="bottoming"))
        self.assertAlmostEqual(flat, 160.0 - 2 * _bd(r2), places=6)
        b = next(iter(part.bends.values()))
        self.assertAlmostEqual(b.r_actual, r2)
        self.assertEqual(b.radius_source, "tool")
        self.assertAlmostEqual(b.v_die, 20.0)
        self.assertAlmostEqual(b.bend_allowance,
                               bend_allowance(math.pi / 2, r2, T, K), places=9)

    def test_manual_radius_on_one_bend(self):
        part = synthetic.u_channel()
        first = min(part.bends)
        tooling.set_manual(part.bends[first], 3.0)
        self.assertAlmostEqual(_flat(part, _opts()), 160.0 - _bd(3.0) - BD, places=6)
        self.assertEqual(part.bends[first].radius_source, "manual")

    def test_larger_radius_shortens_the_blank(self):
        part = synthetic.u_channel()
        for b in part.bends.values():
            tooling.set_manual(b, 5.0)
        self.assertLess(_flat(part, _opts()), EXPECTED_FLAT)

    def test_back_to_cad(self):
        part = synthetic.u_channel()
        for b in part.bends.values():
            tooling.set_manual(b, 5.0)
            tooling.set_tool(b, None)
        self.assertAlmostEqual(_flat(part, _opts()), EXPECTED_FLAT, places=6)

    def test_develop_radius_spans_the_flat_width(self):
        part = synthetic.u_channel()
        for b in part.bends.values():
            tooling.set_manual(b, 4.0)
        assign_allowances(part, _opts())
        for b in part.bends.values():
            self.assertAlmostEqual(b.develop_radius() * b.angle, b.flat_width, places=9)

    def test_z_section_down_bend_too(self):
        part = synthetic.z_section()
        for b in part.bends.values():
            tooling.set_manual(b, 4.0)
        opts = _opts()
        assign_allowances(part, opts)
        flat = flat_extent(solve(part, opts), Z_INNER)
        self.assertAlmostEqual(flat, 160.0 - 2 * _bd(4.0), places=6)


class TestReporting(unittest.TestCase):
    def _part(self):
        part = synthetic.u_channel()
        ids = sorted(part.bends)
        tooling.set_tool(part.bends[ids[0]], _pair(tip=4.0, v=20.0, pname="PA",
                                                   dname="V20"))
        tooling.set_manual(part.bends[ids[1]], 3.0)
        assign_allowances(part, _opts(method="bottoming"))
        return part

    def test_bend_rows_carry_cad_actual_and_tooling(self):
        rows = bend_table(self._part(), _opts(method="bottoming"))
        self.assertEqual([r.tool for r in rows], ["PA / V20", "MANUAL"])
        self.assertEqual([r.r_inner for r in rows], [R, R])
        self.assertEqual([r.r_actual for r in rows], [4.0, 3.0])
        self.assertEqual(rows[0].v_die, 20.0)

    def test_setup_count_is_distinct_pairs(self):
        part = self._part()
        self.assertEqual(tooling.setup_count(part), 2)
        for b in part.bends.values():
            tooling.set_tool(b, _pair(tip=4.0, v=20.0, pname="PA", dname="V20"))
        self.assertEqual(tooling.setup_count(part), 1)
        # Same punch, different die: a different setup.
        tooling.set_tool(part.bends[min(part.bends)],
                         _pair(tip=4.0, v=16.0, pname="PA", dname="V16"))
        self.assertEqual(tooling.setup_count(part), 2)

    def test_unmatched_bend_is_warned(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, Library([Punch("far", 20.0, units="mm")],
                                          [Die("D", 16.0, units="mm")]),
                            CRS, "bottoming", RULES)
        assign_allowances(part, _opts())
        warns = manufacturability_warnings(part, _opts())
        self.assertEqual(sum("no suitable punch and die" in w for w in warns), 2, warns)

    def test_unsuitable_hand_choice_is_warned(self):
        part = synthetic.u_channel()
        for b in part.bends.values():
            tooling.set_tool(b, _pair(v=10.0, pname="P", dname="V5t"))
        assign_allowances(part, _opts())
        warns = manufacturability_warnings(part, _opts())
        self.assertEqual(sum("P / V5t does not suit" in w for w in warns), 2, warns)

    def test_manual_choice_clears_the_unmatched_warning(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, Library([Punch("far", 20.0, units="mm")],
                                          [Die("D", 16.0, units="mm")]),
                            CRS, "bottoming", RULES)
        for b in part.bends.values():
            tooling.set_manual(b, R)
        assign_allowances(part, _opts())
        warns = manufacturability_warnings(part, _opts())
        self.assertFalse([w for w in warns if "no suitable" in w])


if __name__ == "__main__":
    unittest.main()
