"""The detail measure on real geometry (edge_convexity.py): sharp edges and
face regions, hole faces left out. Needs the CAD kernel."""
from __future__ import annotations

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import OCP  # noqa: F401

    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "needs the CAD kernel")
class TestDetail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partestimator.machining.geometry import pipeline
        from tests import occparts

        cls.tmp = Path(tempfile.mkdtemp())
        cls.derived = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for steps, holes in ((1, False), (20, False), (20, True)):
                path = occparts.staircase(cls.tmp, steps, holes=holes)
                cls.derived[steps, holes] = pipeline.compute_analysis(str(path))["derived"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_many_small_steps_are_much_more_detail(self):
        one, many = self.derived[1, False], self.derived[20, False]
        # Every face is its own region: 2 per step, 4 sides, 2 ends.
        self.assertEqual(one["detail_region_count"], 2 * 1 + 6)
        self.assertEqual(many["detail_region_count"], 2 * 20 + 6)
        # Each extra step adds two 1 in edges across the width.
        self.assertAlmostEqual(many["detail_edge_length_in"] - one["detail_edge_length_in"],
                               2 * 19, places=2)

    def test_holes_are_left_to_the_hole_term(self):
        plain, drilled = self.derived[20, False], self.derived[20, True]
        self.assertEqual(drilled["hole_count"], 2)
        self.assertEqual(drilled["detail_region_count"], plain["detail_region_count"])
        self.assertAlmostEqual(drilled["detail_edge_length_in"],
                               plain["detail_edge_length_in"], places=3)
        # The rims are still there for the deburr.
        self.assertGreater(drilled["convex_edge_length_in"], plain["convex_edge_length_in"] + 3)

    def test_tangent_faces_are_one_region(self):
        from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        from partestimator.machining.geometry import edge_convexity as ec

        box = BRepPrimAPI_MakeBox(50.0, 40.0, 30.0).Shape()
        self.assertEqual(ec.compute_edge_convexity(box).detail_region_count, 6)
        fillet = BRepFilletAPI_MakeFillet(box)
        explorer = TopExp_Explorer(box, TopAbs_EDGE)
        while explorer.More():
            fillet.Add(5.0, TopoDS.Edge_s(explorer.Current()))
            explorer.Next()
        rounded = fillet.Shape()
        res = ec.compute_edge_convexity(rounded)
        # Every face blends into the next: one region, no sharp edge.
        self.assertEqual(res.detail_region_count, 1)
        self.assertAlmostEqual(res.detail_length_mm, 0.0, places=6)
        # Skipped faces (holes) are not counted; a mask of the wrong size
        # is ignored rather than misapplied.
        n = 6 + 12 + 8                    # faces, edge fillets, corner blends
        self.assertEqual(ec.compute_edge_convexity(rounded, skip_faces=[True] * n)
                         .detail_region_count, 0)
        self.assertEqual(ec.compute_edge_convexity(rounded, skip_faces=[True] * 3)
                         .detail_region_count, 1)
        sharp = ec.compute_edge_convexity(box, skip_faces=[True] + [False] * 5)
        self.assertEqual(sharp.detail_region_count, 5)
        # The skipped face's four edges are gone: 12 edges less 4.
        self.assertAlmostEqual(sharp.detail_length_mm,
                               ec.compute_edge_convexity(box).detail_length_mm
                               - _face_perimeter(box, 0), places=3)


def _face_perimeter(shape, index: int) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedMapOfShape

    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, faces)
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(faces.FindKey(index + 1), props)
    return props.Mass()


if __name__ == "__main__":
    unittest.main()
