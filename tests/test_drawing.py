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
        # about the same centre.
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
