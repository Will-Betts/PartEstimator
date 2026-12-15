"""Issues #35 and #37: the sheet metal tab's stock, and "Machine flat".

Machine flat makes the flat pattern a part to machine: every inside corner a
cutter of the minimum cut radius cannot reach gets an obround dogbone cut
into the part, and the STEP opens on the Machining tab.

Needs the CAD kernel (and Qt for the window tests).
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import OCP  # noqa: F401

    HAVE_OCP = True
except Exception:  # noqa: BLE001
    HAVE_OCP = False

try:
    from PySide6.QtWidgets import QApplication

    HAVE_QT = HAVE_OCP
except Exception:  # noqa: BLE001
    HAVE_QT = False

IN = 25.4
T = 1.6


def _poly_face(pts):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt

    p = BRepBuilderAPI_MakePolygon()
    for x, y in pts:
        p.Add(gp_Pnt(x, y, 0))
    p.Close()
    return BRepBuilderAPI_MakeFace(p.Wire(), True).Face()


def _prism(pts, t=T):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec

    return BRepPrimAPI_MakePrism(_poly_face(pts), gp_Vec(0, 0, t)).Shape()


def _cut(a, b):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

    return BRepAlgoAPI_Cut(a, b).Shape()


def _inside(shape, x, y, z=T / 2) -> bool:
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN

    c = BRepClass3d_SolidClassifier(shape, gp_Pnt(x, y, z), 1e-7)
    return c.State() == TopAbs_IN


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    return p.Mass()


def _beside(rel):
    """Two points in the material along a square corner's edges, just past
    the corner: where the material the cutter could not reach was."""
    (x, y), (ex, ey) = rel.corner[:2], rel.end[:2]
    dx, dy = math.copysign(1, x - ex), math.copysign(1, y - ey)
    return [(x + 0.2 * dx, y - 1.0 * dy), (x - 1.0 * dx, y + 0.2 * dy)]


@unittest.skipUnless(HAVE_OCP, "needs the CAD kernel")
class TestReliefs(unittest.TestCase):
    R = 3.175 / 2          # a 1/8 in cutter

    def test_a_notch_corner_gets_one_obround_into_the_part(self):
        from partestimator.smt.occ.machinable import make_machinable

        # 100 x 60 with a 40 x 30 notch: one inside corner, at (60, 30).
        solid = _prism([(0, 0), (100, 0), (100, 30), (60, 30), (60, 60), (0, 60)])
        res = make_machinable(solid, self.R)
        self.assertEqual(len(res.reliefs), 1)
        rel = res.reliefs[0]
        self.assertAlmostEqual(rel.wedge_deg, 90.0, places=3)
        self.assertEqual(tuple(round(v, 6) for v in rel.corner[:2]), (60.0, 30.0))
        # The cutter ends touching the corner, from where it touched both edges.
        self.assertAlmostEqual(math.dist(rel.end, rel.corner), self.R, places=6)
        self.assertAlmostEqual(math.dist(rel.start, rel.corner), self.R * math.sqrt(2), places=6)
        # The cutter reaches the corner: the material along both edges right
        # at the corner is gone (the relief is cut into the part), and the
        # part is untouched away from it.
        for x, y in _beside(rel):
            self.assertTrue(_inside(solid, x, y))
            self.assertFalse(_inside(res.shape, x, y), (x, y))
        self.assertTrue(_inside(res.shape, 59.0, 29.0))
        self.assertTrue(_inside(res.shape, 59.9, 25.0))
        removed = _volume(solid) - _volume(res.shape)
        self.assertAlmostEqual(removed, res.volume_removed_mm3, places=6)
        self.assertGreater(removed, 0.0)
        # Less than the obround's own area through the thickness: part of it
        # lies in the notch, which is already open.
        stadium = math.pi * self.R ** 2 + 2 * self.R * math.dist(rel.start, rel.end)
        self.assertLess(removed, stadium * T)

    def test_every_corner_of_a_cut_out(self):
        from partestimator.smt.occ.machinable import make_machinable

        plate = _prism([(0, 0), (50, 0), (50, 50), (0, 50)])
        solid = _cut(plate, _prism([(10, 10), (20, 10), (20, 20), (10, 20)]))
        res = make_machinable(solid, self.R)
        corners = sorted(tuple(round(v, 6) for v in r.corner[:2]) for r in res.reliefs)
        self.assertEqual(corners, [(10, 10), (10, 20), (20, 10), (20, 20)])
        for rel in res.reliefs:
            for x, y in _beside(rel):
                self.assertTrue(_inside(solid, x, y))
                self.assertFalse(_inside(res.shape, x, y), (x, y))
        # The plate's outside corners need nothing.
        self.assertTrue(_inside(res.shape, 0.1, 0.1))

    def test_a_slot_narrower_than_the_cutter_is_reported_not_relieved(self):
        from partestimator.smt.occ.machinable import make_machinable

        plate = _prism([(0, 0), (50, 0), (50, 50), (0, 50)])
        solid = _cut(plate, _prism([(20, -1), (21, -1), (21, 15), (20, 15)], T + 2))
        res = make_machinable(solid, self.R)
        self.assertEqual(res.reliefs, [])
        self.assertEqual(len(res.too_narrow), 1)                 # its two corners, once
        self.assertIn("narrower than the cutter", res.too_narrow[0][1])
        self.assertIs(res.shape, solid)

    def test_small_holes_are_drilled_and_big_ones_left(self):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

        from partestimator.smt.occ.machinable import make_machinable

        solid = _prism([(0, 0), (50, 0), (50, 50), (0, 50)])
        for x, r in ((10, 1.0), (30, 5.0)):
            cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, 25, -1), gp_Dir(0, 0, 1)),
                                           r, T + 2).Shape()
            solid = _cut(solid, cyl)
        res = make_machinable(solid, self.R)
        self.assertEqual((len(res.reliefs), res.small_holes), (0, 1))
        self.assertIn("1 hole(s) smaller than the cutter", res.summary())

    def test_an_inside_fillet_smaller_than_the_cutter(self):
        """A 0.5 mm inside radius a 1/8 in cutter cannot follow is relieved
        from the corner its tangent lines meet at; one the cutter fits is
        left alone."""
        from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        from partestimator.smt.occ.machinable import make_machinable

        def notched(radius):
            solid = _prism([(0, 0), (100, 0), (100, 30), (60, 30), (60, 60), (0, 60)])
            mk = BRepFilletAPI_MakeFillet(solid)
            ex = TopExp_Explorer(solid, TopAbs_EDGE)
            while ex.More():
                e = TopoDS.Edge_s(ex.Current())
                ex.Next()
                from OCP.BRepAdaptor import BRepAdaptor_Curve
                c = BRepAdaptor_Curve(e)
                p = c.Value((c.FirstParameter() + c.LastParameter()) / 2)
                if abs(p.X() - 60) < 1e-6 and abs(p.Y() - 30) < 1e-6:
                    mk.Add(radius, e)
            return mk.Shape()

        res = make_machinable(notched(0.5), self.R)
        self.assertEqual(len(res.reliefs), 1)
        self.assertEqual(tuple(round(v, 4) for v in res.reliefs[0].corner[:2]), (60.0, 30.0))
        for x, y in _beside(res.reliefs[0]):
            self.assertFalse(_inside(res.shape, x, y), (x, y))
        res = make_machinable(notched(3.0), self.R)
        self.assertEqual(res.reliefs, [])

    def test_no_radius_changes_nothing_and_writes_a_step(self):
        from partestimator.smt.occ.machinable import make_machinable, write_machinable

        solid = _prism([(0, 0), (100, 0), (100, 30), (60, 30), (60, 60), (0, 60)])
        self.assertIs(make_machinable(solid, 0.0).shape, solid)
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        res = write_machinable(solid, self.R, tmp / "flat.step")
        self.assertTrue((tmp / "flat.step").exists())
        from partestimator.machining.geometry.step_io import load_step_file

        back = load_step_file(tmp / "flat.step")
        self.assertAlmostEqual(_volume(back), _volume(res.shape), delta=1e-3)


class TestSheetStockRule(unittest.TestCase):
    def test_recommended_and_minimum(self):
        from partestimator.machining.geometry import stock as st

        s = st.sheet_stock(0.090, 4.0, 6.0)
        self.assertEqual((s.thickness_or_diameter_in, s.width_in, s.length_in),
                         (0.090, 5.0, 7.0))
        self.assertTrue(s.is_sheet)
        self.assertEqual(s.basis, st.RECOMMENDED)
        self.assertEqual(s.tsv(include_header=False), "0.090\t5.000\t7.000")
        # Thick sheet keeps its own thickness: a formed part is never faced.
        self.assertEqual(st.sheet_stock(0.250, 4.1, 6.0).thickness_or_diameter_in, 0.25)
        self.assertEqual(st.sheet_stock(0.25, 4.1, 6.0).width_in, 5.25)
        m = st.sheet_stock(0.090, 6.0, 4.0, basis=st.MINIMUM)
        self.assertEqual((m.width_in, m.length_in, m.basis), (4.0, 6.0, st.MINIMUM))


@unittest.skipUnless(HAVE_QT, "needs the CAD kernel and Qt")
class TestSheetWindowStock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partestimator.smt.gui.app import MainWindow
        from tests import occparts

        cls.app = QApplication.instance() or QApplication([])
        cls.tmp = Path(tempfile.mkdtemp())
        with contextlib.redirect_stdout(io.StringIO()):
            cls.blank = occparts.flat_blank(cls.tmp)
        cls.w = MainWindow()

    @classmethod
    def tearDownClass(cls):
        cls.w.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def wait(self, timeout=120):
        t0 = time.time()
        self.app.processEvents()
        while self.w.btn_cancel.isEnabled():
            self.app.processEvents()
            time.sleep(0.02)
            self.assertLess(time.time() - t0, timeout, "never finished")
        for _ in range(5):
            self.app.processEvents()

    def setUp(self):
        self.w.load(self.blank)
        self.wait()
        self.assertIsNotNone(self.w.part)

    def test_opens_on_the_recommended_sheet_and_copies_like_machining(self):
        from partestimator.machining.geometry import stock as st

        w = self.w
        s = w.stock()
        self.assertEqual(s.basis, st.RECOMMENDED)
        self.assertAlmostEqual(s.thickness_or_diameter_in, 0.090, places=3)
        self.assertEqual((s.width_in, s.length_in), (5.0, 7.0))     # 4 x 6 blank + 1"
        self.assertEqual(w.stock_panel.table.item(0, 2).text(), "7.000")
        self.assertEqual(w.stock_panel.copy(), "0.090\t5.000\t7.000")
        self.assertEqual(QApplication.clipboard().text(), "0.090\t5.000\t7.000")
        self.assertEqual(w.stock_panel.copy(with_header=True),
                         "OD/ST\tW\tL\n0.090\t5.000\t7.000")
        self.assertIn("kg", w.stock_panel.lbl_weight.text())
        # Select the cells and Ctrl+C, as on the machining tab.
        from partestimator.ui_common import selection_tsv

        w.stock_panel.table.selectAll()
        self.assertEqual(selection_tsv(w.stock_panel.table), "0.090\t5.000\t7.000")

    def test_the_view_shows_the_stock_not_the_bounding_box(self):
        """Issue 39: the stock drawn by default, the bounding box on a tick."""
        import numpy as np

        w = self.w
        v = w.view3d
        self.assertTrue(w.chk_stock.isChecked())
        self.assertFalse(w.chk_box.isChecked())
        self.assertTrue(v.show_stock)
        self.assertFalse(v.show_box)
        self.assertEqual(w._current_view, "flat")
        # 5 x 7 in sheet round the 4 x 6 blank, concentric with it.
        lo, hi = v._stock
        blo, bhi = v._box
        np.testing.assert_allclose((lo + hi) / 2, (blo + bhi) / 2, atol=1e-6)
        size, bsize = hi - lo, bhi - blo
        long_axis = 0 if bsize[0] >= bsize[1] else 1
        self.assertAlmostEqual(size[long_axis], 7.0 * 25.4, places=3)
        self.assertAlmostEqual(size[1 - long_axis], 5.0 * 25.4, places=3)
        self.assertAlmostEqual(size[2], bsize[2], delta=0.01)
        drawn = len(v._box_actors)
        self.assertGreater(drawn, 0)
        # Both ticked draws both; neither draws nothing.
        w.chk_box.setChecked(True)
        self.assertGreater(len(v._box_actors), drawn)
        w.chk_box.setChecked(False)
        w.chk_stock.setChecked(False)
        self.assertEqual(v._box_actors, [])
        w.chk_stock.setChecked(True)
        # The box follows a size typed in.
        w.controls.stock.spin_l.setValue(9.0)
        lo, hi = v._stock
        self.assertAlmostEqual((hi - lo)[long_axis], 9.0 * 25.4, places=3)
        # Not on the formed part.
        w.show_view("folded")
        self.assertIsNone(v._stock)
        w.show_view("flat")
        self.assertIsNotNone(v._stock)

    def test_snap_and_type_a_size(self):
        from partestimator.machining.geometry import stock as st

        c = self.w.controls.stock
        c.snap(st.MINIMUM)
        self.assertEqual((self.w.stock().width_in, self.w.stock().length_in), (4.0, 6.0))
        c.spin_l.setValue(8.0)
        s = self.w.stock()
        self.assertEqual((s.basis, s.length_in), (st.CUSTOM, 8.0))
        self.assertEqual(self.w.stock_panel.table.item(0, 2).text(), "8.000")
        # A typed size is kept when K moves the blank; too small says so.
        self.w._recompute()
        self.assertEqual(self.w.stock().length_in, 8.0)
        c.spin_b.setValue(3.0)
        self.assertIn("does not hold the blank", c.lbl_status.text())
        c.snap(st.RECOMMENDED)
        self.assertEqual(self.w.stock().basis, st.RECOMMENDED)
        self.assertFalse(c.lbl_status.isVisibleTo(c))

    def test_allowances_follow_settings(self):
        from partestimator.machining.geometry import stock as st

        self.addCleanup(st.set_allowances)
        st.set_allowances(width_in=2.0, length_in=2.0)
        self.w.refresh_stock_allowances()
        self.assertEqual((self.w.stock().width_in, self.w.stock().length_in), (6.0, 8.0))

    def test_machine_flat_writes_the_step_and_hands_it_on(self):
        from PySide6.QtWidgets import QFileDialog, QInputDialog

        w = self.w
        got = []
        w.flatForMachining.connect(lambda *a: got.append(a))
        self.addCleanup(w.flatForMachining.disconnect)
        out = self.tmp / "machined.step"
        from PySide6.QtWidgets import QMessageBox

        with mock.patch.object(QInputDialog, "getDouble", return_value=(0.25, True)), \
                mock.patch.object(QFileDialog, "getSaveFileName",
                                  return_value=(str(out), "")), \
                mock.patch.object(QMessageBox, "information") as info:
            w.machine_flat()
            self.wait()
        info.assert_called_once()                   # on its own: says where it went
        self.assertTrue(out.exists())
        self.assertEqual(w.cut_radius_in, 0.25)
        self.assertEqual(len(got), 1)
        path, summary, material = got[0]
        self.assertEqual(Path(path), out)
        # The 0.375 hole is smaller than a 1/2 in cutter: drilled.
        self.assertIn("1 hole(s) smaller than the cutter", summary)
        self.assertEqual(material, w.opts.material)

    def test_machine_flat_cancelled(self):
        from PySide6.QtWidgets import QInputDialog

        with mock.patch.object(QInputDialog, "getDouble", return_value=(0.1, False)), \
                mock.patch.object(self.w, "start_machine_flat") as start:
            self.w.machine_flat()
        start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
