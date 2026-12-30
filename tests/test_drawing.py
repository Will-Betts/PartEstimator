"""The drawing content on the flat: flange dimensions, setup letters and
labels, the setup sketches, and the DXF drawing layers.

The pure parts run on the synthetic U-channel; the DXF check needs the CAD
kernel and is skipped without it.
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

from partestimator.smt import drawing, tooling
from partestimator.smt.config import UnfoldOptions
from partestimator.smt.model2d import recompute
from partestimator.smt.tooling import Die, Punch, ToolPair
from partestimator.smt.units import INCH, MM

from tests import synthetic


def _flat(part, **kw):
    opts = UnfoldOptions(material="CRS", **kw)
    flat, _r = recompute(part, opts)
    return flat, opts


def _pair(name_p="P", name_d="D", tip=2.0, v=16.0):
    return ToolPair(Punch(name_p, tip, units="mm"), Die(name_d, v, units="mm"))


class TestFlangeDimensions(unittest.TestCase):
    def test_chain_adds_up_to_the_blank(self):
        part = synthetic.u_channel()
        flat, _o = _flat(part)
        dims = drawing.flange_dimensions(part, flat)
        chain = [d for d in dims if not d.overall]
        overall = [d for d in dims if d.overall]
        self.assertEqual(len(chain), 3)                    # edge, 2 bends, edge
        self.assertEqual(len(overall), 1)
        self.assertAlmostEqual(sum(d.value for d in chain), overall[0].value, places=6)
        self.assertAlmostEqual(overall[0].value, flat.blank_length, places=3)

    def test_measured_square_to_the_bend_lines(self):
        part = synthetic.u_channel()
        flat, _o = _flat(part)
        a, b, _i, _d = flat.bend_lines[0]
        along = (np.asarray(b) - np.asarray(a))[:2]
        for d in drawing.flange_dimensions(part, flat):
            self.assertAlmostEqual(float(d.direction @ along), 0.0, places=6)
            # The value is the extension points' separation along the dimension.
            self.assertAlmostEqual(float((d.p2 - d.p1) @ d.direction), d.value, places=6)

    def test_dimension_lines_sit_off_the_blank(self):
        part = synthetic.u_channel()
        flat, _o = _flat(part)
        pts = flat.all_points()
        for d in drawing.flange_dimensions(part, flat):
            along = np.array([-d.direction[1], d.direction[0]])
            proj = pts @ along
            off = float(d.base @ along)
            self.assertTrue(off > proj.max() or off < proj.min())

    def test_flat_blank_has_none(self):
        part = synthetic.u_channel()
        part.bends = {}
        from partestimator.smt.model2d import Flat2D

        self.assertEqual(drawing.flange_dimensions(part, Flat2D()), [])


def _plate(bend_xs, width=200.0, height=100.0, tab=False):
    """A hand flat: vertical bend lines at `bend_xs` (zones 4 wide) across a
    plate, and optionally a 45° tab on the top right corner, 30 long."""
    import copy

    from partestimator.smt.model2d import Flat2D

    part = synthetic.u_channel()
    proto = part.bends[min(part.bends)]
    part.bends = {}
    lines, strips, cuts = [], [], [0.0]
    for i, x in enumerate(bend_xs):
        b = copy.deepcopy(proto)
        b.id, b.flat_width, b.r_actual = i, 4.0, 0.0
        part.bends[i] = b
        lines.append((np.array([x, 0.0]), np.array([x, height]), i, 1))
        strips.append(np.array([(x - 2, 0), (x + 2, 0), (x + 2, height), (x - 2, height)], float))
        cuts += [x - 2, x + 2]
    cuts.append(width)
    flanges = [np.array([(x0, 0), (x1, 0), (x1, height), (x0, height)], float)
               for x0, x1 in zip(cuts[::2], cuts[1::2])]
    if tab:
        s = math.sqrt(0.5)
        n = np.array([s, s])
        last = flanges[-1]
        x0 = last[0][0]
        p, q = np.array([width, height - 40.0]), np.array([width - 40.0, height])
        flanges[-1] = np.array([(x0, 0), (width, 0), p, q, (x0, height)], float)
        b = copy.deepcopy(proto)
        b.id, b.flat_width, b.r_actual = 99, 4.0, 0.0
        part.bends[99] = b
        strips.append(np.array([p, q, q + 4 * n, p + 4 * n]))
        flanges.append(np.array([p + 4 * n, q + 4 * n, q + 34 * n, p + 34 * n]))
        lines.append((p + 2 * n, q + 2 * n, 99, 1))
    f = Flat2D(flange_loops=flanges, strips=strips, hole_loops=[], bend_lines=lines)
    pts = f.all_points()
    f.bbox_min, f.bbox_max = pts.min(axis=0), pts.max(axis=0)
    return part, f


class TestDimensionLayout(unittest.TestCase):
    def test_off_axis_bend_gets_one_dimension_to_its_flange_end(self):
        part, flat = _plate([8.0, 192.0], tab=True)
        dims = drawing.flange_dimensions(part, flat, text_h=3.0)
        square = [d for d in dims if abs(abs(d.direction[0]) - 1.0) < 1e-9]
        off = [d for d in dims if not abs(abs(d.direction[0]) - 1.0) < 1e-9]
        self.assertEqual([round(d.value, 3) for d in square], [8.0, 184.0, 8.0, 200.0])
        self.assertEqual(len(off), 1)
        self.assertAlmostEqual(off[0].value, 32.0, places=3)
        # It stays beside the tab: nowhere near the far side of the blank.
        for p in (off[0].base, off[0].p1, off[0].p2):
            self.assertGreater(p[0], 140.0)

    def test_chain_ends_at_the_flange_not_a_tab_sticking_out(self):
        part, flat = _plate([8.0, 192.0], tab=True)
        chain = [d for d in drawing.flange_dimensions(part, flat, text_h=3.0)
                 if abs(abs(d.direction[0]) - 1.0) < 1e-9]
        self.assertAlmostEqual(max(d.value for d in chain), 200.0, places=3)

    def test_crowded_values_move_out_a_row(self):
        th = 3.0
        part, flat = _plate([5.0, 11.0, 17.0, 183.0, 189.0, 195.0])
        label = lambda v: f"{v:.3f}"                     # noqa: E731
        dims = [d for d in drawing.flange_dimensions(part, flat, text_h=th, label=label)
                if not d.overall]
        rows = {}
        for d in dims:
            along = np.array([-d.direction[1], d.direction[0]])
            row = round(float(d.base @ along), 6)
            c = float(((d.p1 + d.p2) / 2.0) @ d.direction)
            w = len(label(d.value)) * drawing.CHAR_W * th
            rows.setdefault(row, []).append((c - w / 2, c + w / 2))
        self.assertGreater(len(rows), 1)
        for spans in rows.values():
            spans.sort()
            for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
                self.assertLessEqual(a1, b0 + 1e-9, spans)

    def test_upright_text_spreads_rows_running_up_the_page(self):
        # Bends along X: the chain runs up the page. Level text's width lies
        # across those rows, so they spread out to fit it.
        part, flat = _plate([20.0, 180.0])
        flat.bend_lines = [(np.array([a[1], a[0]]), np.array([b[1], b[0]]), i, s)
                           for a, b, i, s in flat.bend_lines]
        flat.flange_loops = [lp[:, ::-1].copy() for lp in flat.flange_loops]
        flat.strips = [lp[:, ::-1].copy() for lp in flat.strips]
        pts = flat.all_points()
        flat.bbox_min, flat.bbox_max = pts.min(axis=0), pts.max(axis=0)
        th = 3.0
        label = lambda v: f"{v:.3f}"                     # noqa: E731

        def rows(upright):
            ds = drawing.flange_dimensions(part, flat, text_h=th, label=label,
                                           upright=upright)
            return sorted({round(float(d.base[0]), 6) for d in ds})

        aligned, level = rows(False), rows(True)
        w = len("160.000") * drawing.CHAR_W * th
        self.assertLess(aligned[1] - aligned[0], w)
        self.assertGreater(level[1] - level[0], w)

    def test_drawings_show_three_decimals_at_most(self):
        from partestimator.smt.units import INCH, MM

        self.assertEqual(INCH.drawing_length(25.4 * 1.23456), "1.235")
        self.assertEqual(INCH.drawing_length(25.4, True), "1.000 in")
        self.assertEqual(MM.drawing_length(12.3456), "12.35")

    def test_rows_spread_with_the_text(self):
        part, flat = _plate([20.0, 180.0])

        def rows(th):
            ds = drawing.flange_dimensions(part, flat, text_h=th)
            ys = sorted({round(float(d.base[1]), 6) for d in ds})
            return ys[1] - ys[0], ys[0] - 100.0

        small, big = rows(2.0), rows(6.0)
        self.assertAlmostEqual(big[0], 3 * small[0])     # row to row
        self.assertAlmostEqual(big[1], 3 * small[1])     # off the part


class TestSetups(unittest.TestCase):
    def test_letters_follow_bend_order_and_group_pairs(self):
        part = synthetic.u_channel()
        ids = sorted(part.bends)
        for i in ids:
            tooling.set_tool(part.bends[i], _pair())
        self.assertEqual(set(drawing.setup_letters(part).values()), {"A"})
        tooling.set_tool(part.bends[ids[1]], _pair(name_d="D2", v=20.0))
        self.assertEqual(drawing.setup_letters(part), {ids[0]: "A", ids[1]: "B"})

    def test_letters_past_z(self):
        self.assertEqual(drawing._letter(0), "A")
        self.assertEqual(drawing._letter(25), "Z")
        self.assertEqual(drawing._letter(26), "AA")

    def test_labels_name_the_setup_and_tooling(self):
        part = synthetic.u_channel()
        for b in part.bends.values():
            tooling.set_tool(b, _pair(name_p="P-1", name_d="V16"))
        flat, _o = _flat(part, method="bottoming")
        labels = drawing.tool_labels(part, flat, MM)
        self.assertEqual(len(labels), 2)
        self.assertTrue(all("A: P-1 / V16" in lb.text for lb in labels), labels)
        self.assertTrue(all(-90.0 < lb.angle_deg <= 90.0 for lb in labels))

    def test_one_sketch_per_setup(self):
        part = synthetic.u_channel()
        ids = sorted(part.bends)
        tooling.set_tool(part.bends[ids[0]], _pair())
        flat, _o = _flat(part)
        secs = drawing.sections(part, INCH)
        self.assertEqual([s.letter for s in secs], ["A", "B"])
        self.assertIn("P / D", secs[0].caption[0])
        self.assertIn("no tooling", secs[1].caption[0])
        drawing.place_sections(secs, flat)
        # Under the flat, side by side, not overlapping.
        top = flat.all_points()[:, 1].min()
        boxes = [(s.lo + s.origin, s.hi + s.origin) for s in secs]
        self.assertTrue(all(hi[1] < top for _lo, hi in boxes))
        self.assertLess(boxes[0][1][0], boxes[1][0][0])


class TestSketchGeometry(unittest.TestCase):
    def test_sheet_rests_on_the_shoulders_at_the_formed_angle(self):
        t, r, v = 2.0, 3.0, 16.0
        punch, die, sheet = drawing.section_shapes(math.radians(90), r, t, v, 88, 1.0, 88)
        # The die's V is v wide at its top face.
        top = die[np.isclose(die[:, 1], 0.0)]
        self.assertIn(-v / 2, top[:, 0])
        self.assertIn(v / 2, top[:, 0])
        # Sheet thickness is t all round: inner and outer arcs r and r + t
        # about the same center.
        lo = sheet[:, 1].min()
        self.assertLess(lo, 0.0)                  # dips into the V
        # The punch tip is the lowest point of the punch and touches the
        # inside of the bend: t above the sheet's lowest point.
        self.assertAlmostEqual(punch[:, 1].min() - lo, t, places=6)

    def test_sharper_bend_goes_deeper(self):
        a = drawing.section_shapes(math.radians(60), 2, 2, 16, 88, 1, 88)[2][:, 1].min()
        b = drawing.section_shapes(math.radians(120), 2, 2, 16, 30, 1, 30)[2][:, 1].min()
        self.assertLess(b, a)


try:
    import OCP  # noqa: F401

    HAVE_KERNEL = True
except Exception:  # noqa: BLE001
    HAVE_KERNEL = False


@unittest.skipUnless(HAVE_KERNEL, "needs the CAD kernel")
class TestDxfDrawingLayers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partestimator.smt.pipeline import unfold_step

        from tests import occparts

        cls.tmp = Path(tempfile.mkdtemp())
        with contextlib.redirect_stdout(io.StringIO()):
            cls.opts = UnfoldOptions()
            cls.part = unfold_step(occparts.z_section(cls.tmp), cls.opts)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def export(self, **kw):
        import ezdxf

        from partestimator.smt.dxf import export_dxf

        return ezdxf.readfile(export_dxf(self.part, self.tmp / "z.dxf", **kw))

    def test_dimensions_and_sketches(self):
        doc = self.export(opts=self.opts)
        msp = doc.modelspace()
        dims = list(msp.query("DIMENSION"))
        self.assertTrue(dims)
        self.assertTrue(all(d.dxf.layer == "FLANGE_DIMS" for d in dims))
        values = sorted(round(d.get_measurement(), 4) for d in dims)
        length_in = max(self.part.flat.bbox) / 25.4
        self.assertAlmostEqual(values[-1], length_in, places=3)      # overall
        self.assertAlmostEqual(sum(values[:-1]), values[-1], places=3)
        sketch = list(msp.query("*[layer=='TOOL_SECTIONS']"))
        self.assertEqual(sum(e.dxftype() == "LWPOLYLINE" for e in sketch), 3)
        self.assertTrue(any(e.dxftype() == "TEXT" and "SETUP A" in e.dxf.text
                            for e in sketch))
        # The profile is untouched by the drawing layers.
        from ezdxf import bbox

        outline = bbox.extents(msp.query("*[layer=='OUTLINE']"))
        self.assertAlmostEqual(outline.size.x, length_in, places=3)

    def test_layers_can_be_left_out(self):
        self.opts.dxf_drawing_layers = False
        try:
            msp = self.export(opts=self.opts).modelspace()
        finally:
            self.opts.dxf_drawing_layers = True
        self.assertFalse(list(msp.query("DIMENSION")))
        self.assertFalse(list(msp.query("*[layer=='TOOL_SECTIONS']")))


if __name__ == "__main__":
    unittest.main()
