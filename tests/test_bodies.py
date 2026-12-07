"""Files of several bodies (partestimator.cadio.bodies) and choosing one in
the window: names from the STEP assembly tree, a body taken out to a file
of its own, a mesh's separate pieces, and the window's picker and switcher.
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    import OCP  # noqa: F401
    import scipy  # noqa: F401

    HAVE_OCP = True
except Exception:  # noqa: BLE001
    HAVE_OCP = False

try:
    from PySide6.QtWidgets import QApplication, QDialog

    HAVE_QT = HAVE_OCP
except Exception:  # noqa: BLE001
    HAVE_QT = False

from tests.test_cadio import box_tris, write_stl_binary

MM = 25.4


def make_files(folder: Path) -> dict:
    """named.step (two named bodies), plain.step (three unnamed solids),
    asm.step (an assembly: a plate and the same bolt placed twice), two.stl
    (two separate boxes), and a single-body STEP."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Trsf, gp_Vec
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    from partestimator.cadio import exact
    from partestimator.machining.geometry import fixture_cad

    plate = BRepPrimAPI_MakeBox(100.0, 60.0, 10.0).Shape()
    bolt = BRepPrimAPI_MakeCylinder(3.0, 30.0).Shape()

    def at(x):
        t = gp_Trsf()
        t.SetTranslation(gp_Vec(x, 5.0, 10.0))
        return TopLoc_Location(t)

    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        out["named"] = folder / "named.step"
        fixture_cad.write_step([("Plate", plate), ("Bolt", bolt)], out["named"])
        comp, b = TopoDS_Compound(), BRep_Builder()
        b.MakeCompound(comp)
        b.Add(comp, plate)
        for x in (10.0, 50.0):
            b.Add(comp, bolt.Moved(at(x)))
        out["plain"] = folder / "plain.step"
        exact.write_shape_step(comp, out["plain"])
        out["single"] = folder / "single.step"
        exact.write_shape_step(plate, out["single"])
        doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
        XCAFApp_Application.GetApplication_s().InitDocument(doc)
        st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        asm = st.NewShape()
        TDataStd_Name.Set_s(asm, TCollection_ExtendedString("Assembly"))
        pl = st.AddShape(plate, False)
        TDataStd_Name.Set_s(pl, TCollection_ExtendedString("Plate"))
        bl = st.AddShape(bolt, False)
        TDataStd_Name.Set_s(bl, TCollection_ExtendedString("Bolt"))
        st.AddComponent(asm, pl, TopLoc_Location())
        for x in (10.0, 50.0):
            st.AddComponent(asm, bl, at(x))
        st.UpdateAssemblies()
        w = STEPCAFControl_Writer()
        w.SetNameMode(True)
        w.Transfer(doc, STEPControl_AsIs)
        out["asm"] = folder / "asm.step"
        w.Write(str(out["asm"]))
    p1, t1 = box_tris(4.0, 2.0, 1.0)
    p2, t2 = box_tris(1.0, 1.0, 1.0)
    out["stl"] = folder / "two.stl"
    write_stl_binary(out["stl"], np.vstack([p1, p2 + [10.0, 0, 0]]), np.vstack([t1, t2 + 8]))
    return out


@unittest.skipUnless(HAVE_OCP, "needs the CAD kernel")
class TestBodies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.env = mock.patch.dict(os.environ, {"PE_BODIES_DIR": str(cls.tmp / "bodies")})
        cls.env.start()
        cls.f = make_files(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def names(self, path, units=None):
        from partestimator.cadio import bodies

        return [b.name for b in bodies.list_bodies(path, units)]

    def test_names_from_the_assembly_tree(self):
        from partestimator.cadio import bodies

        self.assertEqual(self.names(self.f["named"]), ["Plate", "Bolt"])
        self.assertEqual(self.names(self.f["asm"]), ["Plate", "Bolt", "Bolt (2)"])
        self.assertEqual(self.names(self.f["plain"]), ["Body 1", "Body 2", "Body 3"])
        self.assertEqual(self.names(self.f["single"]), ["Body 1"])
        b = bodies.list_bodies(self.f["asm"])[0]
        self.assertAlmostEqual(b.volume_mm3, 60000.0, delta=1.0)
        np.testing.assert_allclose(b.extents_mm, [100.0, 60.0, 10.0], atol=1e-6)
        self.assertEqual(bodies.list_bodies_to_dicts(self.f["named"])[1]["name"], "Bolt")

    def test_a_body_on_its_own(self):
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from partestimator import cadio
        from partestimator.cadio import bodies

        out = Path(bodies.extract_body(self.f["asm"], 2))
        self.assertEqual(out.name, "asm - Bolt (2).step")
        self.assertEqual(len(bodies.list_bodies(out)), 1)
        box = Bnd_Box()
        BRepBndLib.Add_s(cadio.load_shape(out), box, True)
        np.testing.assert_allclose(box.Get(), [47, 2, 10, 53, 8, 40], atol=1e-3)   # in place
        before = out.stat().st_mtime_ns
        self.assertEqual(Path(bodies.extract_body(self.f["asm"], 2)), out)         # kept
        self.assertEqual(out.stat().st_mtime_ns, before)
        with self.assertRaises(IndexError):
            bodies.extract_body(self.f["asm"], 3)

    def test_a_mesh_in_pieces(self):
        from partestimator import cadio
        from partestimator.cadio import bodies

        found = bodies.list_bodies(self.f["stl"], "in")
        self.assertEqual([b.name for b in found], ["Body 1", "Body 2"])     # biggest first
        self.assertAlmostEqual(found[0].volume_mm3, 8.0 * MM ** 3, delta=1e-3)
        out = Path(bodies.extract_body(self.f["stl"], 1, "in"))
        self.assertEqual(out.suffix, ".stl")
        m = cadio.load(out, "mm")
        np.testing.assert_allclose(m.mesh.extents_mm, [MM, MM, MM], atol=1e-3)
        self.assertEqual(Path(bodies.extract_body(self.f["stl"], 1, "in")), out)
        with self.assertRaises(IndexError):
            bodies.extract_body(self.f["stl"], 2, "in")

    def test_previews_sit_where_the_file_puts_them(self):
        from partestimator.cadio import bodies

        found =bodies.list_bodies(self.f["asm"], preview=True)
        self.assertEqual(len(found), 3)
        plate, bolt1, bolt2 = (np.asarray(b.preview[0]) for b in found)
        np.testing.assert_allclose(plate.min(axis=0), [0, 0, 0], atol=1e-3)
        np.testing.assert_allclose(plate.max(axis=0), [100, 60, 10], atol=1e-3)
        self.assertAlmostEqual(float(bolt1[:, 0].mean()) + float(bolt2[:, 0].mean()), 60.0,
                               delta=1.0)
        self.assertGreaterEqual(float(bolt1[:, 2].min()), 10.0 - 1e-3)
        for b in found:
            t = np.asarray(b.preview[1])
            self.assertGreater(len(t), 0)
            self.assertLess(int(t.max()), len(b.preview[0]))
        d = bodies.list_bodies_to_dicts(self.f["named"])
        self.assertEqual(d[0]["preview_points"].dtype, np.float32)
        self.assertNotIn("preview", d[0])
        # One body: nothing to choose, so no mesh is made.
        self.assertIsNone(bodies.list_bodies(self.f["single"], preview=True)[0].preview)
        self.assertNotIn("preview_points", bodies.list_bodies_to_dicts(self.f["single"])[0])
        stl = bodies.list_bodies(self.f["stl"], "in", preview=True)
        self.assertTrue(all(b.preview is not None for b in stl))

    def test_fallbacks(self):
        from partestimator.cadio import bodies

        with mock.patch.object(bodies, "_named_step_solids", side_effect=RuntimeError("x")):
            self.assertEqual(self.names(self.f["named"]), ["Body 1", "Body 2"])
        bad = self.tmp / "bad.step"
        bad.write_text("not step", encoding="utf-8")
        self.assertEqual(bodies._named_step_solids(bad), [])
        self.assertEqual([n for n, _s in bodies._unique_names(
            [("Open CASCADE STEP translator 7.9 1", 1), ("Nut", 2), ("Nut", 3), ("", 4)])],
            ["Body 1", "Nut", "Nut (2)", "Body 4"])
        self.assertEqual(bodies._safe('a/b:c*'), "a_b_c_")
        self.assertEqual(bodies._safe("..."), "body")
        with mock.patch.dict(os.environ, {"PE_BODIES_DIR": ""}):
            self.assertEqual(bodies.bodies_dir().name, "bodies")


class TestSimplify(unittest.TestCase):
    """The preview's light mesh (numpy only)."""

    def test_a_dense_mesh_comes_down_to_its_budget(self):
        from partestimator.cadio.bodies import simplify

        n = 120
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0, np.pi, n))
        pts = np.c_[(np.sin(v) * np.cos(u)).ravel(), (np.sin(v) * np.sin(u)).ravel(),
                    np.cos(v).ravel()] * 50.0
        i = np.arange(n - 1)
        a = (i[:, None] * n + i[None, :]).ravel()
        tris = np.vstack([np.c_[a, a + 1, a + n], np.c_[a + 1, a + n + 1, a + n]])
        p, t = simplify(pts, tris, 2000)
        self.assertLessEqual(len(t), 2000)
        self.assertGreater(len(t), 200)
        self.assertEqual((p.dtype, t.dtype), (np.float32, np.int32))
        self.assertLess(int(t.max()), len(p))
        self.assertAlmostEqual(float(np.ptp(p[:, 2])), 100.0, delta=5.0)
        p2, t2 = simplify(pts, tris, 10 ** 6)
        self.assertEqual(len(t2), len(tris))


@unittest.skipUnless(HAVE_QT, "needs the CAD kernel and Qt")
class TestChoosingInTheWindow(unittest.TestCase):
    """The window's open flow, in process, the tools' loading stubbed."""

    @classmethod
    def setUpClass(cls):
        from partestimator import app as app_mod

        cls.mod = app_mod
        cls.app = QApplication.instance() or QApplication([])
        cls.tmp = Path(tempfile.mkdtemp())
        cls.env = mock.patch.dict(os.environ, {"PE_BODIES_DIR": str(cls.tmp / "bodies"),
                                               "PE_SETTINGS": str(cls.tmp / "s.json")})
        cls.env.start()
        cls.f = make_files(cls.tmp)
        cls.w = app_mod.UnifiedWindow()
        cls.saved_pool, cls.w._pool = cls.w._pool, None          # in process: no waiting

    @classmethod
    def tearDownClass(cls):
        cls.w._pool = cls.saved_pool
        cls.w.close()
        cls.env.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        w = self.w
        for target, name in ((w.sheet, "load"), (w.mach, "_load_and_process")):
            p = mock.patch.object(target, name)
            p.start()
            self.addCleanup(p.stop)
        w._future = None

    def pick(self, row=None, accept=True):
        def fake(dlg):
            if row is not None:
                dlg.list.setCurrentRow(row)
            return QDialog.Accepted if accept else QDialog.Rejected
        return mock.patch.object(self.mod.BodyDialog, "exec", fake)

    def test_choose_a_body_then_switch(self):
        w = self.w
        with self.pick():                                        # the biggest: the plate
            w.open_path(self.f["asm"])
        self.assertEqual(w.path.name, "asm - Plate.step")
        self.assertEqual(w.source_path, self.f["asm"])
        self.assertEqual(w.lbl_file.text(), "asm.step : Plate")
        self.assertFalse(w.body_combo.isHidden())
        self.assertEqual(w.body_combo.count(), 4)
        self.assertEqual(w.body_combo.currentIndex(), 1)
        self.assertEqual(w.mode, "machined")                    # a 10 mm plate
        w._body_picked(2)                                        # the bolt
        self.assertEqual(w.path.name, "asm - Bolt.step")
        w._body_picked(2)                                        # the same: nothing
        w._body_picked(0)                                        # all of it
        self.assertEqual(w.path, self.f["asm"])
        self.assertIn("Machined", w.banner.text())
        self.assertEqual(w.lbl_file.text(), "asm.step")

    def test_whole_file_cancel_and_single_body(self):
        w = self.w
        with self.pick(row=0):
            w.open_path(self.f["named"])
        self.assertEqual(w.path, self.f["named"])
        with self.pick(accept=False):
            w.open_path(self.f["plain"])
        self.assertIsNone(w.path)
        self.assertTrue(w.body_combo.isHidden())
        self.assertIn("cancelled", w.banner.text())
        w._body_picked(1)                                        # nothing open: nothing
        with mock.patch.object(self.mod.BodyDialog, "exec") as ex:
            w.open_path(self.f["single"])
        ex.assert_not_called()
        self.assertTrue(w.body_combo.isHidden())
        self.assertEqual(w.path, self.f["single"])

    def test_a_mesh_and_a_failed_extraction(self):
        w = self.w
        with self.pick(row=2), mock.patch("partestimator.ui_common.ask_mesh_units",
                                          return_value=(True, "in")):
            w.open_path(self.f["stl"])
        self.assertEqual(w.path.suffix, ".stl")
        self.assertEqual(w.mach._mesh_units, "mm")              # written out in mm
        with self.pick(row=1), mock.patch.object(self.mod, "extract_body",
                                                 side_effect=OSError("disk full")):
            w.open_path(self.f["named"])
        self.assertEqual(w.path, self.f["named"])
        self.assertIn("whole file is used", w.banner.text())
        self.assertEqual(w.body_combo.currentIndex(), 0)

    def test_the_dialog_shows_every_body_in_3d(self):
        from partestimator.cadio import bodies as bodies_mod

        found = bodies_mod.list_bodies_to_dicts(self.f["asm"])
        dlg = self.mod.BodyDialog("asm.step", found)
        self.addCleanup(dlg.close)
        self.assertIsNotNone(dlg.preview)
        self.assertEqual(len(dlg.preview.meshes), 3)
        self.assertEqual(dlg.preview.selected, 0)                 # the plate, the biggest
        self.assertFalse(dlg.list.item(1).icon().isNull())
        dlg.list.setCurrentRow(0)
        self.assertIsNone(dlg.preview.selected)
        dlg.list.setCurrentRow(3)
        self.assertEqual(dlg.preview.selected, 2)
        dlg.preview.bodyClicked.emit(1)                           # a click in the view
        self.assertEqual(dlg.chosen(), 1)
        self.assertEqual(dlg.preview.selected, 1)
        dlg.show()
        self.app.processEvents()
        self.assertEqual(dlg.preview.body_at_centre(), 0)         # the plate fills the middle
        dlg.reject()

    def test_without_meshes_the_list_alone(self):
        bodies = [{"name": "A", "volume_mm3": 1.0, "extents_mm": (25.4, 25.4, 25.4)},
                  {"name": "B", "volume_mm3": 9.0, "extents_mm": (50.8, 25.4, 1.0)}]
        self.assertIsNone(self.mod.BodyDialog("x.step", bodies).preview)

    def test_the_dialog(self):
        bodies = [{"name": "A", "volume_mm3": 1.0, "extents_mm": (25.4, 25.4, 25.4)},
                  {"name": "B", "volume_mm3": 9.0, "extents_mm": (50.8, 25.4, 1.0)}]
        dlg = self.mod.BodyDialog("x.step", bodies)
        self.assertEqual(dlg.list.count(), 3)
        self.assertEqual(dlg.chosen(), 1)                        # the biggest
        self.assertIn("1.000 x 1.000 x 1.000 in", dlg.list.item(1).text())
        dlg.list.setCurrentRow(0)
        self.assertIsNone(dlg.chosen())
        with mock.patch.object(self.mod.BodyDialog, "exec", return_value=QDialog.Accepted):
            self.assertEqual(self.mod.BodyDialog.choose(None, "x.step", bodies), (1,))


if __name__ == "__main__":
    unittest.main()
