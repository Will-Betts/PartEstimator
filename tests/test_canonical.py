"""Spline faces read as the planes and cylinders they are (canonical.py)."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

try:
    import OCP  # noqa: F401
    HAVE_OCC = True
except ImportError:
    HAVE_OCC = False


def _types(shape):
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    c = Counter()
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        c[BRepAdaptor_Surface(TopoDS.Face_s(ex.Current())).GetType().name] += 1
        ex.Next()
    return c


def _volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    return p.Mass()


@unittest.skipUnless(HAVE_OCC, "needs OpenCASCADE")
class TestRecognize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests import occparts

        cls.tmp = Path(tempfile.mkdtemp())
        cls.plate = occparts.machined_plate(cls.tmp)
        cls.splined = occparts.splined(cls.plate, cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_a_splined_plate_comes_back_as_planes_and_cylinders(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

        from partestimator.cadio import exact
        from partestimator.machining.geometry import canonical

        shape = exact.read_shape(self.plate)
        nurbs = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
        self.assertEqual(set(_types(nurbs)), {"GeomAbs_BSplineSurface"})
        back, n = canonical.recognize(nurbs)
        self.assertEqual(n, sum(_types(nurbs).values()))
        self.assertEqual(_types(back), _types(shape))
        self.assertAlmostEqual(_volume(back), _volume(shape), delta=1e-3 * _volume(shape))

    def test_an_ordinary_file_is_untouched(self):
        from partestimator.cadio import exact
        from partestimator.machining.geometry import canonical

        shape = exact.read_shape(self.plate)
        back, n = canonical.recognize(shape)
        self.assertEqual(n, 0)
        self.assertTrue(back.IsSame(shape))

    def test_a_real_freeform_face_stays_freeform(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
        from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
        from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Elips, gp_Pnt

        from partestimator.machining.geometry import canonical

        loft = BRepOffsetAPI_ThruSections(True, False)
        for z, wire in ((0.0, gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 20.0)),
                        (30.0, gp_Elips(gp_Ax2(gp_Pnt(0, 0, 30), gp_Dir(0, 0, 1)), 30.0, 10.0)),
                        (60.0, gp_Circ(gp_Ax2(gp_Pnt(0, 0, 60), gp_Dir(0, 0, 1)), 15.0))):
            loft.AddWire(BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(wire).Edge()).Wire())
        loft.Build()
        shape = loft.Shape()
        self.assertIn("GeomAbs_BSplineSurface", _types(shape))
        back, _n = canonical.recognize(shape)
        self.assertIn("GeomAbs_BSplineSurface", _types(back))

    def test_the_analysis_of_a_splined_file_matches_the_original(self):
        from partestimator.machining.geometry import pipeline

        a = pipeline.compute_analysis(str(self.plate))
        b = pipeline.compute_analysis(str(self.splined))
        fa, fb = a["derived"], b["derived"]
        self.assertEqual(fb["area_freeform_in2"], 0.0)
        for key in ("area_planar_in2", "area_cylindrical_in2", "volume_in3"):
            self.assertAlmostEqual(fb[key], fa[key], delta=0.01 * max(fa[key], 1.0), msg=key)
        self.assertEqual(fb["hole_count"], fa["hole_count"])
        self.assertTrue(any("spline face" in n for n in b["model_notes"]))
        self.assertFalse(any("spline face" in n for n in a["model_notes"]))


if __name__ == "__main__":
    unittest.main()
