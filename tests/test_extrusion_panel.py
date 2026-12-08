"""The stock panel's extrusion controls: a size entered by hand (snapped to
the minimum, adjusted, saved to the library) and "Next fit".

Needs Qt; the parts are prisms built in test_extrusion_sections.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication

    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

from .test_extrusion_sections import OFF_CENTRE_TEE, box_of, prism


@unittest.skipUnless(HAVE, "needs Qt")
class TestCustomSize(unittest.TestCase):
    def setUp(self):
        from partestimator.machining.geometry import extrusions as ex
        from partestimator.machining.ui import stock_panel as sp

        QApplication.instance() or QApplication([])
        self.ex, self.sp = ex, sp
        self.w = sp.StockControls()
        self.got = []
        self.w.stockChanged.connect(self.got.append)
        self.pts, self.tris = prism([OFF_CENTRE_TEE], 6.0)
        self.w.set_part(box_of(self.pts), None, "rectilinear", points_mm=self.pts,
                        triangles=self.tris)
        self.w.type_combo.setCurrentText(sp.EXTRUSION)

    def custom_tee(self):
        w = self.w
        w.source_combo.setCurrentText(self.sp.CUSTOM_SIZE)
        w.size_shape.setCurrentIndex(w.size_shape.findData("tee"))
        return self.got[-1]

    def spin(self, label):
        return next(s for lbl, s in self.w.dim_spins if lbl.text() == label)

    def test_a_shape_snaps_to_the_smallest_that_holds_the_part(self):
        s = self.custom_tee()
        self.assertTrue(s.profile.sized)
        self.assertEqual((s.profile.a, s.profile.t, s.profile.t2), (2.4, 0.25, 0.25))
        self.assertTrue(s.fits and s.enough_material)
        self.assertGreater(s.face_planar_in2, 0.0)
        self.assertTrue(self.w.custom_size_box.isVisibleTo(self.w))
        self.assertFalse(self.w.profile.isVisibleTo(self.w))
        self.assertEqual(self.spin("Flange width").value(), 2.4)
        self.assertFalse(self.spin("Root fillet").isHidden())
        hidden = [lbl for lbl, _s in self.w.dim_spins if lbl.isHidden()]
        self.assertEqual(len(hidden), len(self.w.dim_spins) - 5)

    def test_a_dimension_is_adjusted_from_there(self):
        self.custom_tee()
        self.spin("Flange width").setValue(3.0)
        s = self.got[-1]
        self.assertEqual(s.profile.a, 3.0)
        self.assertTrue(s.enough_material)
        before = len(self.got)
        self.spin("Stem").setValue(5.0)                      # thicker than the flange is wide
        self.assertEqual(len(self.got), before)
        self.assertIn("too thick", self.w.lbl_status.text())

    def test_back_to_the_library(self):
        self.custom_tee()
        self.w.source_combo.setCurrentText(self.sp.LIBRARY)
        self.assertFalse(self.got[-1].profile.sized)
        self.assertTrue(self.w.profile.isVisibleTo(self.w))

    def test_set_stock_shows_a_custom_size(self):
        s = self.custom_tee()
        self.w.source_combo.setCurrentText(self.sp.LIBRARY)
        self.w.set_stock(s)
        self.assertEqual(self.w.source_combo.currentText(), self.sp.CUSTOM_SIZE)
        self.assertEqual(self.spin("Flange width").value(), 2.4)

    def test_no_surface_no_snap(self):
        self.w.set_part(box_of(self.pts), None, "rectilinear")
        self.w.type_combo.setCurrentText(self.sp.EXTRUSION)
        self.w.source_combo.setCurrentText(self.sp.CUSTOM_SIZE)
        self.assertIn("Cannot snap", self.w.lbl_status.text())

    def test_saved_to_the_library(self):
        tmp = Path(tempfile.mkdtemp(prefix="panel_lib_"))
        saved = self.ex.CUSTOM_PATH
        self.ex.CUSTOM_PATH = tmp / "custom_extrusions.csv"

        def restore():
            self.ex.CUSTOM_PATH = saved
            self.ex.custom_library(reload=True)
            shutil.rmtree(tmp, True)
        self.addCleanup(restore)
        self.custom_tee()
        with mock.patch("PySide6.QtWidgets.QInputDialog.getText", return_value=("MY-TEE", True)):
            self.w.save_size_to_library()
        s = self.got[-1]
        self.assertEqual((s.profile.name, s.profile.custom), ("MY-TEE", True))
        self.assertEqual(self.w.source_combo.currentText(), self.sp.LIBRARY)
        self.assertEqual(self.w.profile.currentText(), "tee|MY-TEE")
        with mock.patch("PySide6.QtWidgets.QInputDialog.getText", return_value=("MY-TEE", True)):
            self.w.source_combo.setCurrentText(self.sp.CUSTOM_SIZE)
            self.w.save_size_to_library()                    # the name is taken
        self.assertIn("Not saved", self.w.lbl_status.text())


@unittest.skipUnless(HAVE, "needs Qt")
class TestNextFit(unittest.TestCase):
    def test_steps_round_and_back(self):
        from partestimator.machining.geometry import extrusions as ex
        from partestimator.machining.ui import stock_panel as sp

        QApplication.instance() or QApplication([])
        w = sp.StockControls()
        pts, tris = prism([[(0, 0), (2, 0), (2, 0.2), (0, 0.2)]], 6.0)   # fits any wall
        w.set_part(box_of(pts), None, "rectilinear", points_mm=pts, triangles=tris)
        w.set_stock(ex.extrusion_stock(ex.find("rect_tube", "4 x 4 x 1/4"), box_of(pts),
                                       points_mm=ex.surface_samples(pts, tris)))
        w.type_combo.setCurrentText(sp.EXTRUSION)
        w.profile.setCurrentText("rect_tube|4 x 4 x 1/4")
        w._on_profile_changed()
        first = w.stock()
        self.assertGreater(first.pose_count, 1)
        self.assertTrue(w.fit_row.isVisibleTo(w))
        self.assertEqual(w.lbl_fit.text(), f"fit 1 of {first.pose_count}")
        w.next_fit()
        self.assertEqual(w.stock().pose_index, 1)
        self.assertNotEqual(w.stock().placement, first.placement)
        for _k in range(first.pose_count - 1):
            w.next_fit()
        self.assertEqual(w.stock().pose_index, 0)


if __name__ == "__main__":
    unittest.main()
