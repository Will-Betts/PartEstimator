"""Faces left as the stock's own surface (stock_faces.py), on real parts:
a plate from plate of its own thickness, sheet, and a hoop from a bar of its
own OD. Needs the CAD kernel."""
from __future__ import annotations

import contextlib
import io
import math
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import OCP  # noqa: F401

    HAVE = True
except ImportError:
    HAVE = False


def minutes(est, name):
    return sum(t.minutes for t in est.terms if t.name == name)


@unittest.skipUnless(HAVE, "needs the CAD kernel")
class TestStockFaces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partestimator.machining.geometry import pipeline, rates, shop
        from tests import occparts

        cls.tmp = Path(tempfile.mkdtemp())
        cls.table = rates.load_rates()
        cls.profile = shop.load_profile()
        cls.res = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for name, make in (("plate", occparts.machined_plate),
                               ("sheet", occparts.flat_blank),
                               ("hoop", occparts.hoop)):
                cls.res[name] = pipeline.compute_analysis(str(make(cls.tmp)))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def estimate(self, name, stock, removal="mill"):
        from partestimator.machining.geometry import cycle_time as ct

        res = dict(self.res[name])
        res["stock"] = stock
        return ct.estimate_cycle_time(res["derived"], res, self.table,
                                      material="Aluminum 6061-T6", finish_uin=125.0,
                                      removal_type=removal, profile=self.profile)

    def test_the_envelope_is_measured(self):
        plate = self.res["plate"]["derived"]
        self.assertAlmostEqual(plate["envelope_t_in"], 0.5, places=4)
        self.assertAlmostEqual(plate["envelope_w_in"], 4.0, places=4)
        self.assertAlmostEqual(plate["envelope_l_in"], 6.0, places=4)
        # Top less the pocket opening, bottom; both less the two through holes.
        self.assertAlmostEqual(plate["envelope_face_t_in2"], 24 - 6 + 24 - 4 * math.pi * 0.125 ** 2,
                               delta=0.01)
        self.assertAlmostEqual(plate["envelope_face_w_in2"], 2 * 6 * 0.5, places=3)
        # A rectangular part's corners are on its enclosing cylinder; its
        # flat ends are not the OD.
        self.assertEqual(plate["envelope_face_od_in2"], 0.0)
        hoop = self.res["hoop"]["derived"]
        self.assertAlmostEqual(hoop["envelope_od_in"], 3.0, places=3)
        self.assertAlmostEqual(hoop["envelope_face_od_in2"], math.pi * 3.0 * 0.5, delta=0.02)

    def test_plate_of_the_parts_own_thickness(self):
        from partestimator.machining.geometry import stock as st

        recommended = self.estimate("plate", self.res["plate"]["stock"])
        self.assertEqual(recommended.stock_surface_in2, 0.0)
        own = self.estimate("plate", st.custom_rectilinear(0.5, 5.0, 7.0))
        d = self.res["plate"]["derived"]
        self.assertAlmostEqual(own.stock_surface_in2, d["envelope_face_t_in2"])
        self.assertIn("thickness", own.stock_surface_note)
        # Neither faced nor finished as floors: the top and bottom are stock.
        self.assertEqual(minutes(own, "Finishing, facing"), 0.0)
        self.assertGreater(minutes(recommended, "Finishing, facing"), 0.3)
        self.assertLess(minutes(own, "Finishing, planar"),
                        minutes(recommended, "Finishing, planar") + 1e-9)
        self.assertIn("Left as stock", [r[0] for r in own.as_rows()])
        # The part's own box: every outside face is the stock's.
        bare = self.estimate("plate", st.minimum_rectilinear(
            self.res["plate"]["rect_box"].extents_mm))
        self.assertAlmostEqual(bare.stock_surface_in2,
                               d["envelope_face_t_in2"] + d["envelope_face_w_in2"]
                               + d["envelope_face_l_in2"])

    def test_sheet_faces_are_not_machined(self):
        sheet = self.res["sheet"]
        self.assertTrue(sheet["stock"].is_sheet)
        est = self.estimate("sheet", sheet["stock"])
        self.assertAlmostEqual(est.stock_surface_in2, sheet["derived"]["envelope_face_t_in2"])
        self.assertGreater(est.stock_surface_in2, 40.0)

    def test_hoop_from_bar_of_its_own_od(self):
        from partestimator.machining.geometry import stock as st

        recommended = self.estimate("hoop", self.res["hoop"]["stock"], "lathe")
        own = self.estimate("hoop", st.custom_cylindrical(3.0, 1.5), "lathe")
        self.assertEqual(recommended.stock_surface_in2, 0.0)
        self.assertGreater(minutes(recommended, "OD roughing (turn)"), 0.0)
        self.assertEqual(minutes(own, "OD roughing (turn)"), 0.0)
        self.assertAlmostEqual(own.stock_surface_in2, math.pi * 3.0 * 0.5, delta=0.05)
        self.assertIn("bar's own surface", own.stock_surface_note)
        self.assertLess(minutes(own, "Finish turning"), minutes(recommended, "Finish turning"))
        # Milled from the same bar: the OD comes off the curved finishing.
        milled = self.estimate("hoop", st.custom_cylindrical(3.0, 1.5))
        self.assertGreater(milled.stock_surface_in2, 4.0)
        self.assertIn("OD", milled.stock_surface_note)

    def test_the_minimum_bar_is_the_parts_own_diameter(self):
        cyl = self.res["hoop"]["cylinder"]
        self.assertAlmostEqual(2 * cyl.radius_mm / 25.4, 3.0, places=3)


if __name__ == "__main__":
    unittest.main()
