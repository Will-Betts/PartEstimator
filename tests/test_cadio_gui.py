"""Other 3D files in the real window: the units question for a mesh, an STL
opened and estimated on the Machining tab with what needs exact faces
switched off, and Export as STEP.

Needs the CAD kernel and Qt; the machining viewer needs a real display.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HEADLESS = os.environ.get("QT_QPA_PLATFORM") == "offscreen"

try:
    import OCP  # noqa: F401
    from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

from tests.test_cadio import box_tris, write_3mf, write_stl_binary


def answer(units: str, always: bool = False, accept: bool = True):
    """A stand-in for QDialog.exec on the units question."""
    def fake(dlg):
        dlg._buttons[units].setChecked(True)
        dlg._always.setChecked(always)
        return QDialog.Accepted if accept else QDialog.Rejected
    return fake


@unittest.skipUnless(HAVE, "needs OCP and PySide6")
class TestAskMeshUnits(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        p, t = box_tris(4.0, 2.0, 1.0)
        self.stl = self.tmp / "b.stl"
        write_stl_binary(self.stl, p, t)
        write_3mf(self.tmp / "b.3mf", p, t)

    def test_only_unitless_meshes_are_asked_about(self):
        from partestimator import ui_common
        from partestimator.settings import Settings

        self.assertEqual(ui_common.ask_mesh_units(None, self.tmp / "b.step"), (True, None))
        self.assertEqual(ui_common.ask_mesh_units(None, self.tmp / "b.3mf"), (True, None))
        (self.tmp / "bad.stl").write_bytes(b"junk")
        self.assertEqual(ui_common.ask_mesh_units(None, self.tmp / "bad.stl"), (True, None))
        s = Settings()
        s.mesh_units = "cm"
        self.assertEqual(ui_common.ask_mesh_units(None, self.stl, s), (True, "cm"))
        needed, ext = ui_common.mesh_units_needed(self.stl)
        self.assertTrue(needed)
        np.testing.assert_allclose(ext, [4, 2, 1])

    def test_the_question(self):
        from partestimator import ui_common
        from partestimator.settings import Settings

        f = self.tmp / "settings.json"
        with mock.patch.dict(os.environ, {"PE_SETTINGS": str(f)}):
            with mock.patch.object(QDialog, "exec", answer("in")):
                self.assertEqual(ui_common.ask_mesh_units(None, self.stl), (True, "in"))
            self.assertFalse(f.exists())
            with mock.patch.object(QDialog, "exec", answer("mm", accept=False)):
                self.assertEqual(ui_common.ask_mesh_units(None, self.stl), (False, None))
            with mock.patch.object(QDialog, "exec", answer("m", always=True)):
                self.assertEqual(ui_common.ask_mesh_units(None, self.stl), (True, "m"))
            self.assertEqual(json.loads(f.read_text(encoding="utf-8"))["mesh_units"], "m")
            self.assertEqual(Settings.load().mesh_units, "m")
            s = Settings()
            with mock.patch.object(QDialog, "exec", answer("in", always=True)), \
                    mock.patch.object(Settings, "save", side_effect=OSError("ro")):
                self.assertEqual(ui_common.ask_mesh_units(None, self.stl, s), (True, "in"))


@unittest.skipUnless(HAVE, "needs OCP and PySide6")
class TestSettingsTabs(unittest.TestCase):
    def test_mesh_units_and_native_cad(self):
        from partestimator.app import SettingsDialog
        from partestimator.cadio import native
        from partestimator.settings import Settings

        QApplication.instance() or QApplication([])
        s = Settings()
        s.mesh_units = "in"
        s.converter_command = "conv {input} {output}"
        with mock.patch.object(native, "installed_systems", return_value=[native.SOLIDWORKS]):
            dlg = SettingsDialog(s)
        self.assertIn("SolidWorks", dlg.cad_found.text())
        self.assertEqual(dlg.mesh_units.currentData(), "in")
        self.assertEqual(dlg.converter.text(), "conv {input} {output}")
        dlg.mesh_units.setCurrentIndex(dlg.mesh_units.findData("ask"))
        dlg.converter.setText('  "x.exe" "{input}" "{output}"  ')
        dlg.converter_exts.setText(".prt .jt")
        dlg.translate_timeout.setValue(90)
        dlg.apply_to(s)
        self.assertEqual((s.mesh_units, s.converter_command, s.converter_extensions,
                          s.translate_timeout_s),
                         ("ask", '"x.exe" "{input}" "{output}"', ".prt .jt", 90.0))
        with mock.patch.object(native, "installed_systems", return_value=[]):
            dlg = SettingsDialog(Settings())
        self.assertIn("No supported CAD system", dlg.cad_found.text())


@unittest.skipUnless(HAVE, "needs OCP and PySide6")
@unittest.skipIf(HEADLESS, "machining viewer (VTK) needs a real display")
class TestMeshInTheWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partestimator.app import UnifiedWindow
        from partestimator.machining.geometry import mesh_utils
        from partestimator.cadio import exact
        from tests import occparts

        cls.app = QApplication.instance() or QApplication([])
        cls.tmp = Path(tempfile.mkdtemp(prefix="cadio_gui_"))
        with contextlib.redirect_stdout(io.StringIO()):
            step = occparts.machined_plate(cls.tmp)
        shape = exact.read_shape(step)
        mesh_utils.tessellate(shape, 0.05)
        p, t = mesh_utils.extract_mesh(shape, face_map=mesh_utils.face_map_of(shape))
        cls.stl = cls.tmp / "plate.stl"
        write_stl_binary(cls.stl, np.asarray(p), np.asarray(t).reshape(-1, 3))
        cls.step = step
        # No CAD system is driven, even on a PC that has one: the worker
        # processes the window starts inherit this.
        cls._env = mock.patch.dict(os.environ, {"PE_NO_CAD_AUTOMATION": "1"})
        cls._env.start()
        cls.w = UnifiedWindow()

    @classmethod
    def tearDownClass(cls):
        cls.w.close()
        cls.pump(0.3)
        cls._env.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def pump(cls, seconds):
        end = time.time() + seconds
        while time.time() < end:
            cls.app.processEvents()
            time.sleep(0.02)

    def wait(self, busy, timeout=120):
        end = time.time() + timeout
        self.pump(0.3)
        while busy():
            self.assertLess(time.time(), end, "never finished")
            self.pump(0.1)
        self.pump(0.3)

    def window_busy(self):
        w = self.w
        return w._future is not None or w.mach.cancel_button.isEnabled()

    def test_1_an_stl_opens_on_machining(self):
        from partestimator.app import PAGE_MACHINED

        w = self.w
        with mock.patch.object(QDialog, "exec", answer("mm")):
            w.open_path(self.stl)
        self.wait(self.window_busy)
        self.assertEqual(w.stack.currentIndex(), PAGE_MACHINED)
        self.assertIn("STL mesh", w.banner.text())
        m = w.mach
        self.assertTrue(m.is_mesh())
        self.assertFalse(m.thin_wall_button.isEnabled())
        self.assertIn("Not for a mesh", m.thin_wall_button.toolTip())
        self.assertIn("mesh file", m.statusBar().currentMessage())
        self.assertIn("from a mesh file", m.lbl_mesh_stats.text())
        # Tabbed: laid out, but the bodies cannot be cut from a mesh.
        m.fixture_controls.chk.setChecked(True)
        self.pump(0.3)
        if m.results.get("fixture") is not None:
            self.assertFalse(m.fixture_controls.btn_export.isEnabled())
        m._on_fixture_done(None)
        self.assertFalse(m.fixture_controls.btn_export.isEnabled())
        # The turned profile about another bar axis: measured at once, from
        # the faces the analysis recovered (no worker process for a mesh).
        import dataclasses

        cyl = dataclasses.replace(m.results["cylinder"])
        m.results["turning"] = None
        m.results["cylinder"] = cyl
        m._remeasure_turning(cyl)
        self.assertIsNone(m._turn_runner)
        self.assertIsNotNone(m.results["turning"])
        m._remeasure_turning(object())                     # nonsense: reported, not raised
        self.assertIn("not re-measured", m.statusBar().currentMessage())

    def test_2_cancelling_the_units_question_opens_nothing(self):
        w = self.w
        before = w.path
        with mock.patch.object(QDialog, "exec", answer("mm", accept=False)):
            w.open_path(self.stl)
        self.assertEqual(w.path, before)

    def test_3_export_as_step(self):
        from partestimator import cadio

        w = self.w
        if w.path != self.stl:
            with mock.patch.object(QDialog, "exec", answer("mm")):
                w.open_path(self.stl)
            self.wait(self.window_busy)
        out = self.tmp / "plate_out.step"
        with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(out), "")):
            w.export_step()
        self.wait(lambda: not w.act_export_step.isEnabled())
        self.assertTrue(out.exists())
        self.assertTrue(cadio.load(out).is_mesh)
        self.assertIn("Wrote plate_out.step", w.statusBar().currentMessage())
        with mock.patch.object(QFileDialog, "getSaveFileName", return_value=("", "")):
            w.export_step()                                # cancelled: nothing happens
        self.assertTrue(w.act_export_step.isEnabled())

    def test_4_export_failures_and_no_part(self):
        from partestimator.app import UnifiedWindow
        from PySide6.QtWidgets import QMessageBox

        w2 = UnifiedWindow()
        try:
            with mock.patch.object(QMessageBox, "information") as info:
                w2.export_step()
            info.assert_called_once()
        finally:
            w2.close()
        w = self.w
        w.path = self.tmp / "gone.stl"
        out = self.tmp / "x.step"
        with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(out), "")), \
                mock.patch.object(QMessageBox, "warning") as warn:
            w.export_step()
            self.wait(lambda: not w.act_export_step.isEnabled())
        warn.assert_called_once()
        w.path = self.stl

    def test_6_a_native_file_without_a_translator(self):
        from PySide6.QtWidgets import QMessageBox

        w = self.w
        part = self.tmp / "bracket.sldprt"
        part.write_bytes(b"native")
        with mock.patch("partestimator.cadio.native.installed_systems", return_value=[]), \
                mock.patch.object(QMessageBox, "critical") as crit:
            w.open_path(part)
            self.assertIn("Translating bracket.sldprt to STEP", w.banner.text())
            self.assertIn("No translator", w.banner.text())
            self.wait(self.window_busy)
        self.assertIn("no translator", w.banner.text())
        crit.assert_called()                        # the machining side says so too

    def test_5_open_dialogs_and_drops(self):
        from PySide6.QtCore import QMimeData, QUrl

        w = self.w
        with mock.patch.object(QFileDialog, "getOpenFileName", return_value=("", "")):
            w.open_dialog()
            w.mach._on_open_clicked()
        with mock.patch.object(QFileDialog, "getOpenFileName",
                               return_value=(str(self.stl), "")), \
                mock.patch.object(QDialog, "exec", answer("mm", accept=False)):
            w.mach._on_open_clicked()                       # cancelled at the units
        with mock.patch.object(QFileDialog, "getOpenFileName",
                               return_value=(str(self.step), "")):
            w.mach._on_open_clicked()
        self.wait(self.window_busy)
        self.assertFalse(w.mach.is_mesh())
        self.assertIsNone(w.mach._mesh_units)
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(self.tmp / "notes.txt")),
                      QUrl.fromLocalFile(str(self.stl))])
        ev = mock.Mock()
        ev.mimeData.return_value = data
        w.dragEnterEvent(ev)
        ev.acceptProposedAction.assert_called_once()
        with mock.patch.object(w, "open_path") as op:
            w.dropEvent(ev)
        op.assert_called_once_with(self.stl)


if __name__ == "__main__":
    unittest.main()
