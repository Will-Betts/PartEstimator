"""The Bends tab with an in-house tooling library: the auto-pick on open, a
tool or a radius chosen by hand, the flat following it, a bend selected by
clicking the part, and the library editor.

Needs the CAD kernel and Qt; skipped in the light CI environment.
"""
from __future__ import annotations

import contextlib
import io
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
    from PySide6.QtWidgets import QApplication, QMessageBox

    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False


@unittest.skipUnless(HAVE, "needs the CAD kernel and Qt")
class TestBendTooling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partestimator.smt.gui.app import MainWindow
        from tests import occparts

        cls.app = QApplication.instance() or QApplication([])
        cls.tmp = Path(tempfile.mkdtemp())
        with contextlib.redirect_stdout(io.StringIO()):
            cls.part = occparts.countersunk_l_bracket(cls.tmp)
        cls.w = MainWindow()

    @classmethod
    def tearDownClass(cls):
        cls.w.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def pump(self, until=None, timeout=120):
        t0 = time.time()
        while True:
            self.app.processEvents()
            if until is None and not self.w.btn_cancel.isEnabled():
                break
            if until is not None and until():
                break
            self.assertLess(time.time() - t0, timeout, "never finished")
            time.sleep(0.02)
        for _ in range(5):
            self.app.processEvents()

    def open_with(self, tools):
        w = self.w
        w.opts.tooling = list(tools)
        w.load(self.part)
        self.pump()
        self.assertIsNotNone(w.part)
        return next(iter(w.part.bends.values()))

    def cad_radius(self):
        w = self.w
        w.opts.tooling = []
        w.load(self.part)
        self.pump()
        return next(iter(w.part.bends.values())).r_inner

    def test_auto_pick_on_open_and_hand_choice(self):
        from partestimator.smt.gui.bends import COL_TOOL, MANUAL
        from partestimator.smt.tooling import Tool

        r = self.cad_radius()
        w = self.w
        tol = w.opts.radius_match_tol
        tools = [
            Tool("in-range", r + tol / 2, 12.0, "mm"),
            Tool("big", r + 4.0, 40.0, "mm"),
        ]
        w.opts.method = "bottoming"
        with mock.patch.object(w.advanced, "apply_to", side_effect=lambda o: o):
            bend = self.open_with(tools)
            self.assertEqual(bend.tool.name, "in-range")
            self.assertTrue(bend.radius_matched)
            self.assertEqual(w.blank._fields["setups"].text(), "1")
            length_matched = w.flat2d.blank_length

            # Choose the out-of-range tool from the table, as a user would.
            combo = w.t_bends.cellWidget(0, COL_TOOL)
            labels = [combo.itemText(i) for i in range(combo.count())]
            self.assertTrue(labels[0].startswith("CAD radius"))
            self.assertIn("in-range", labels[1])
            self.assertTrue(any("out of range" in s for s in labels))
            combo.setCurrentIndex(combo.findData("big"))
            self.pump(until=lambda: w._flat_job is None and bend.tool is not None
                      and bend.tool.name == "big")
            self.assertAlmostEqual(bend.r_actual, r + 4.0)
            self.assertAlmostEqual(bend.v_die, 40.0)
            self.assertNotAlmostEqual(w.flat2d.blank_length, length_matched, places=3)
            # The 3D flat was redrawn for the new radius.
            self.pump(until=lambda: w._flat_job is None)
            self.assertIsNotNone(w.part.flat_solid)

            # Manual: the radius cell unlocks and drives the flat.
            combo = w.t_bends.cellWidget(0, COL_TOOL)
            combo.setCurrentIndex(combo.findData(MANUAL))
            self.pump(until=lambda: bend.r_manual is not None)
            spin = w.t_bends.cellWidget(0, 4)
            self.assertTrue(spin.isEnabled())
            spin.setValue(w.controls._unit.from_mm(r) if w.controls._unit else r)
            spin.editingFinished.emit()
            self.pump(until=lambda: abs((bend.r_manual or 0) - r) < 0.01)   # display rounding
            self.assertEqual(bend.radius_source, "manual")

            # Re-match puts it back on the in-range tool.
            w.rematch_tooling()
            self.pump(until=lambda: w._flat_job is None)
            self.assertEqual(bend.tool.name, "in-range")
        w.opts.method = "air"

    def test_no_tool_in_range_is_flagged(self):
        from partestimator.smt.report import manufacturability_warnings
        from partestimator.smt.tooling import Tool

        r = self.cad_radius()
        bend = self.open_with([Tool("far", r + 10.0, 60.0, "mm")])
        self.assertIsNone(bend.tool)
        self.assertIs(bend.radius_matched, False)
        warns = manufacturability_warnings(self.w.part, self.w.opts)
        self.assertTrue(any("no in-house tool" in s for s in warns))
        self.assertIn("no tool in range", self.w.bends_page.summary.text())

    def test_click_a_bend_on_the_formed_part(self):
        self.open_with([])
        w = self.w
        bend = next(iter(w.part.bends.values()))
        face = bend.inner_face.faces[0].index
        w.show_view("folded")
        w.t_bends.clearSelection()
        w._face_picked(face)
        self.assertIs(w.tabs.currentWidget(), w.bends_page)
        self.assertEqual(w.t_bends.selected_bend(), bend.id)

    def test_click_a_bend_on_the_flat(self):
        self.open_with([])
        w = self.w
        a, b, bid, _d = w.flat2d.bend_lines[0]
        w.show_view("flat")
        w.t_bends.clearSelection()
        w.view3d.last_pick_point = [(a[0] + b[0]) / 2 + 0.5, (a[1] + b[1]) / 2, 0.0]
        w._face_picked(0)
        self.assertEqual(w.t_bends.selected_bend(), bid)

    def test_tooling_editor_saves_and_validates(self):
        from partestimator.smt.gui.bends import ToolingDialog
        from partestimator.smt.tooling import Tool, load_tools

        path = self.tmp / "tooling.csv"
        dlg = ToolingDialog([Tool("A", 0.0625 * 25.4, 0.5 * 25.4, "in")], path)
        self.assertEqual(dlg.table.item(0, 1).text(), "0.0625")
        dlg._add_row(None)
        dlg.table.item(1, 0).setText("B")
        dlg.table.item(1, 1).setText("1")
        dlg.table.item(1, 2).setText("8")
        dlg.table.cellWidget(1, 3).setCurrentText("mm")
        dlg._add_row(None)                       # left empty: ignored
        dlg._save()
        tools, problems = load_tools(path)
        self.assertEqual(problems, [])
        self.assertEqual([t.name for t in tools], ["A", "B"])
        self.assertAlmostEqual(tools[1].v_opening, 8.0)

        bad = ToolingDialog([], path)
        bad._add_row(None)
        bad.table.item(0, 0).setText("C")
        bad.table.item(0, 1).setText("x")
        with mock.patch.object(QMessageBox, "warning") as warn:
            bad._save()
        warn.assert_called_once()
        self.assertEqual(len(load_tools(path)[0]), 2)       # not overwritten

    def test_edit_tooling_keeps_tools_by_name(self):
        from partestimator.smt import tooling
        from partestimator.smt.gui import app as app_mod
        from partestimator.smt.tooling import Tool

        r = self.cad_radius()
        bend = self.open_with([Tool("T", r, 12.0, "mm")])
        self.assertEqual(bend.tool.name, "T")
        w = self.w

        class Fake:
            Accepted = 1

            def __init__(self, *_a, **_k):
                self.tools = [Tool("T", r, 20.0, "mm")]

            def exec(self):
                return 1

        with mock.patch.object(app_mod, "ToolingDialog", Fake), \
                mock.patch.object(tooling, "DATA_PATH", self.tmp / "t.csv"), \
                mock.patch.object(QMessageBox, "question", return_value=QMessageBox.No):
            w.edit_tooling()
        self.pump(until=lambda: w._flat_job is None)
        self.assertAlmostEqual(bend.tool.v_opening, 20.0)
        self.assertAlmostEqual(bend.v_die, 20.0)


if __name__ == "__main__":
    unittest.main()
