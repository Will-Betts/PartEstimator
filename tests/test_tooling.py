"""Per-bend tooling: the library file, the auto-pick, and what an actual bend
radius different from the CAD radius does to the flat.

Pure Python + numpy on the synthetic parts; no CAD kernel, no Qt.

The flat is checked against hand arithmetic. With the OUTSIDE dimensions of the
formed part held, a bend developed at radius R' instead of the CAD radius R
gives

    flat = sum(outside dims) - sum(BD(R'))

so the U-channel (outside 100 + 30 + 30, two 90 degree bends) at R' is
160 - 2 * BD(R').
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from partestimator.smt import tooling
from partestimator.smt.allowance import bend_allowance, bend_deduction
from partestimator.smt.config import UnfoldOptions
from partestimator.smt.materials import get_material
from partestimator.smt.report import build_report, bend_table, manufacturability_warnings
from partestimator.smt.tooling import Tool
from partestimator.smt.unfold import assign_allowances, solve

from tests import synthetic
from tests.synthetic import BA, BD, EXPECTED_FLAT, K, R, T
from tests.test_unfold import U_INNER, flat_extent

CRS = get_material("CRS")          # air_radius_coeff 0.156
IN = 25.4


def _opts(**kw):
    kw.setdefault("k_factor", K)
    kw.setdefault("material", "CRS")
    return UnfoldOptions(**kw)


def _flat(part, opts):
    assign_allowances(part, opts)
    return flat_extent(solve(part, opts), U_INNER)


def _bd(r):
    a = math.pi / 2
    return bend_deduction(a, r, T, K)


class TestToolRadius(unittest.TestCase):
    def test_air_takes_the_larger_of_punch_and_natural(self):
        sharp = Tool("sharp", punch_radius=0.5, v_opening=16.0)
        big = Tool("big", punch_radius=6.0, v_opening=16.0)
        self.assertAlmostEqual(sharp.radius(CRS, "air"), 0.156 * 16.0)
        self.assertAlmostEqual(big.radius(CRS, "air"), 6.0)

    def test_bottoming_and_coining_take_the_punch(self):
        t = Tool("t", punch_radius=0.5, v_opening=16.0)
        self.assertAlmostEqual(t.radius(CRS, "bottoming"), 0.5)
        self.assertAlmostEqual(t.radius(CRS, "coining"), 0.5)

    def test_radius_follows_the_material(self):
        from types import SimpleNamespace

        t = Tool("t", punch_radius=0.1, v_opening=20.0)
        springy = SimpleNamespace(air_radius_coeff=0.20)
        self.assertAlmostEqual(t.radius(CRS, "air"), 0.156 * 20.0)
        self.assertAlmostEqual(t.radius(springy, "air"), 0.20 * 20.0)


class TestLibraryFile(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.path = self.dir / "tooling.csv"

    def test_missing_file_is_an_empty_library(self):
        self.assertEqual(tooling.load_tools(self.dir / "none.csv"), ([], []))

    def test_shipped_file_is_header_only(self):
        tools, problems = tooling.load_tools(tooling.DATA_PATH)
        self.assertEqual(problems, [])
        header = tooling.DATA_PATH.read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(header, ",".join(tooling.HEADER))

    def test_round_trip_keeps_units(self):
        tools = [
            Tool("PB-1/16-V0.50", 0.0625 * IN, 0.5 * IN, "in", "gooseneck"),
            Tool("R1-V8", 1.0, 8.0, "mm"),
        ]
        tooling.save_tools(tools, self.path)
        text = self.path.read_text(encoding="utf-8")
        self.assertIn("PB-1/16-V0.50,0.0625,0.5,in,gooseneck", text)
        self.assertIn("R1-V8,1,8,mm,", text)
        back, problems = tooling.load_tools(self.path)
        self.assertEqual(problems, [])
        self.assertEqual([t.name for t in back], [t.name for t in tools])
        for a, b in zip(back, tools):
            self.assertAlmostEqual(a.punch_radius, b.punch_radius, places=9)
            self.assertAlmostEqual(a.v_opening, b.v_opening, places=9)
            self.assertEqual(a.units, b.units)

    def test_bad_rows_are_skipped_and_reported(self):
        self.path.write_text(
            "name,punch_radius,v_opening,units,notes\n"
            "good,0.03,0.25,in,\n"
            ",0.03,0.25,in,\n"
            "letters,abc,0.25,in,\n"
            "zero-v,0.03,0,in,\n"
            "feet,0.03,0.25,ft,\n"
            "good,0.06,0.5,in,\n"
            ",,,,\n",
            encoding="utf-8",
        )
        tools, problems = tooling.load_tools(self.path)
        self.assertEqual([t.name for t in tools], ["good"])
        self.assertEqual(len(problems), 5, problems)


class TestAutoPick(unittest.TestCase):
    def setUp(self):
        self.tol = 0.030 * IN                       # 0.762 mm
        # Bottoming, so each tool's radius is exactly its punch radius.
        self.tools = [
            Tool("near", R + 0.5, 16.0, "mm"),     # 0.5 mm off: in range
            Tool("nearer", R + 0.2, 16.0, "mm"),   # 0.2 mm off: in range, closest
            Tool("far", R + 3.0, 16.0, "mm"),      # out of range
        ]

    def test_ranked_puts_in_range_first_closest_first(self):
        names = [row[0].name for row in
                 tooling.ranked(R, self.tools, CRS, "bottoming", self.tol)]
        self.assertEqual(names, ["nearer", "near", "far"])

    def test_picks_closest_in_range(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, self.tools, CRS, "bottoming", self.tol)
        for b in part.bends.values():
            self.assertEqual(b.tool.name, "nearer")
            self.assertTrue(b.radius_matched)

    def test_never_picks_outside_the_range(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, [self.tools[2]], CRS, "bottoming", self.tol)
        for b in part.bends.values():
            self.assertIsNone(b.tool)
            self.assertIs(b.radius_matched, False)

    def test_tolerance_edge_is_inclusive(self):
        part = synthetic.u_channel()
        edge = [Tool("edge", R + self.tol, 16.0, "mm")]
        tooling.auto_assign(part, edge, CRS, "bottoming", self.tol)
        self.assertTrue(all(b.tool is not None for b in part.bends.values()))

    def test_empty_library_leaves_cad_radius_unflagged(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, [], CRS, "air", self.tol)
        for b in part.bends.values():
            self.assertIsNone(b.tool)
            self.assertIsNone(b.radius_matched)


class TestActualRadiusFlat(unittest.TestCase):
    def test_cad_radius_is_unchanged(self):
        part = synthetic.u_channel()
        self.assertAlmostEqual(_flat(part, _opts()), EXPECTED_FLAT, places=6)
        for b in part.bends.values():
            self.assertAlmostEqual(b.flat_width, BA, places=9)
            self.assertEqual(b.radius_source, "cad")

    def test_tool_radius_holds_outside_dimensions(self):
        r2 = 4.0
        part = synthetic.u_channel()
        for b in part.bends.values():
            tooling.set_tool(b, Tool("R4", r2, 32.0, "mm"))
        flat = _flat(part, _opts(method="bottoming"))
        self.assertAlmostEqual(flat, 160.0 - 2 * _bd(r2), places=6)
        b = next(iter(part.bends.values()))
        self.assertAlmostEqual(b.r_actual, r2)
        self.assertEqual(b.radius_source, "tool")
        self.assertAlmostEqual(b.v_die, 32.0)
        self.assertAlmostEqual(b.bend_allowance,
                               bend_allowance(math.pi / 2, r2, T, K), places=9)

    def test_manual_radius_on_one_bend(self):
        part = synthetic.u_channel()
        first = min(part.bends)
        tooling.set_manual(part.bends[first], 3.0)
        flat = _flat(part, _opts())
        self.assertAlmostEqual(flat, 160.0 - _bd(3.0) - BD, places=6)
        self.assertEqual(part.bends[first].radius_source, "manual")

    def test_larger_radius_shortens_the_blank(self):
        """Larger R: the setback grows faster than the allowance."""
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
        from tests.test_unfold import Z_INNER

        opts = _opts()
        assign_allowances(part, opts)
        flat = flat_extent(solve(part, opts), Z_INNER)
        self.assertAlmostEqual(flat, 160.0 - 2 * _bd(4.0), places=6)


class TestReporting(unittest.TestCase):
    def _part(self):
        part = synthetic.u_channel()
        ids = sorted(part.bends)
        tooling.set_tool(part.bends[ids[0]], Tool("PB-A", 4.0, 32.0, "mm"))
        tooling.set_manual(part.bends[ids[1]], 3.0)
        assign_allowances(part, _opts(method="bottoming"))
        return part

    def test_bend_rows_carry_cad_actual_and_tool(self):
        rows = bend_table(self._part(), _opts(method="bottoming"))
        self.assertEqual([r.tool for r in rows], ["PB-A", "MANUAL"])
        self.assertEqual([r.r_inner for r in rows], [R, R])
        self.assertEqual([r.r_actual for r in rows], [4.0, 3.0])
        self.assertEqual(rows[0].v_die, 32.0)

    def test_setup_count_is_distinct_tools(self):
        part = self._part()
        self.assertEqual(tooling.setup_count(part), 2)
        for b in part.bends.values():
            tooling.set_tool(b, Tool("PB-A", 4.0, 32.0, "mm"))
        self.assertEqual(tooling.setup_count(part), 1)

    def test_unmatched_bend_is_warned(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, [Tool("far", 20.0, 80.0, "mm")], CRS,
                            "bottoming", 0.762)
        assign_allowances(part, _opts())
        warns = manufacturability_warnings(part, _opts())
        self.assertEqual(sum("no in-house tool" in w for w in warns), 2, warns)

    def test_manual_choice_clears_the_unmatched_warning(self):
        part = synthetic.u_channel()
        tooling.auto_assign(part, [Tool("far", 20.0, 80.0, "mm")], CRS,
                            "bottoming", 0.762)
        for b in part.bends.values():
            tooling.set_manual(b, R)
        assign_allowances(part, _opts())
        warns = manufacturability_warnings(part, _opts())
        self.assertFalse([w for w in warns if "no in-house tool" in w])


if __name__ == "__main__":
    unittest.main()
