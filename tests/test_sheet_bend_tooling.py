"""The Bends tab with in-house punches and dies: the auto-pick on open, a pair
or a radius chosen by hand, any punch with any die, the flat following it, a
bend selected by clicking the part, and the library editor.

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

    def setUp(self):
        self.w.opts.method = "bottoming"      # radius = punch radius: exact numbers

    def tearDown(self):
        self.w.opts.method = "air"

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

    def open_with(self, lib):
        w = self.w
        w.opts.tooling = lib
        with mock.patch.object(w.advanced, "apply_to", side_effect=lambda o: o):
            w.load(self.part)
            self.pump()
        self.assertIsNotNone(w.part)
        return next(iter(w.part.bends.values()))

    def geometry(self):
        """CAD radius and thickness of the test part's bend (mm)."""
        from partestimator.smt.tooling import Library

        b = self.open_with(Library())
        return b.r_inner, b.thickness

    def lib(self, punch_radii, dies):
        from partestimator.smt.tooling import Die, Library, Punch

        return Library([Punch(f"P{i}", r, units="mm") for i, r in enumerate(punch_radii)],
                       [Die(name, v, units="mm") for name, v in dies])

    def test_auto_pick_on_open_and_hand_choice(self):
        from partestimator.smt.gui.bends import COL_TOOL, MANUAL

        r, t = self.geometry()
        w = self.w
        tol = w.opts.radius_match_tol
        lib = self.lib([r + tol / 2, r + 4.0], [("V8t", 8 * t), ("V5t", 5 * t)])
        with mock.patch.object(w.advanced, "apply_to", side_effect=lambda o: o):
            bend = self.open_with(lib)
            self.assertEqual(bend.tool.name, "P0 / V8t")
            self.assertTrue(bend.radius_matched)
            self.assertEqual(w.blank._fields["setups"].text(), "1")
            length_matched = w.flat2d.blank_length

            combo = w.t_bends.cellWidget(0, COL_TOOL)
            labels = [combo.itemText(i) for i in range(combo.count())]
            self.assertTrue(labels[0].startswith("CAD radius"))
            self.assertIn("P0 / V8t", labels[1])
            self.assertTrue(any("P1 / V8t" in s and "out of range" in s for s in labels))
            # The 5t die does not suit: not offered in the list at all.
            self.assertFalse(any("V5t" in s for s in labels))

            combo.setCurrentIndex(combo.findData("P1 / V8t"))
            self.pump(until=lambda: w._flat_job is None and bend.tool is not None
                      and bend.tool.punch.name == "P1")
            self.assertAlmostEqual(bend.r_actual, r + 4.0)
            self.assertAlmostEqual(bend.v_die, 8 * t)
            self.assertNotAlmostEqual(w.flat2d.blank_length, length_matched, places=3)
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

            w.rematch_tooling()
            self.pump(until=lambda: w._flat_job is None)
            self.assertEqual(bend.tool.name, "P0 / V8t")

    def test_best_choice_lists_and_applies(self):
        r, t = self.geometry()
        w = self.w
        w.opts.method = "air"
        lib = self.lib([r + 6.0], [("V8t", 8 * t)])      # nothing near the CAD radius
        with mock.patch.object(w.advanced, "apply_to", side_effect=lambda o: o):
            bend = self.open_with(lib)
            seen = {}

            def run(dlg):
                seen["rows"] = dlg.table.rowCount()
                seen["texts"] = [dlg.table.item(0, c).text() for c in range(dlg.table.columnCount())]
                dlg.btn_all.click()
                return dlg.result()

            from partestimator.smt.gui.bends import BestChoiceDialog

            with mock.patch.object(BestChoiceDialog, "exec", lambda self: run(self)):
                dlg = w.best_choice()
            self.assertEqual(seen["rows"], len(w.part.bends))
            self.assertTrue(seen["texts"][3].startswith("punch R"), seen["texts"])
            self.assertTrue(seen["texts"][4].startswith("die V"))
            self.assertIn("buy or make", seen["texts"][8])
            self.assertEqual(dlg.applied, 1)
            self.pump(until=lambda: w._flat_job is None)
            self.assertTrue(bend.tool.punch.recommended)
            self.assertLessEqual(abs(bend.r_actual - r), w.opts.radius_match_tol + 1e-6)

    def test_other_punch_and_die(self):
        from partestimator.smt.gui import bends as bends_mod
        from partestimator.smt.gui.bends import COL_TOOL, OTHER, PairDialog
        from partestimator.smt.report import manufacturability_warnings
        from partestimator.smt.tooling import ToolPair

        r, t = self.geometry()
        w = self.w
        lib = self.lib([r], [("V8t", 8 * t), ("V5t", 5 * t)])
        with mock.patch.object(w.advanced, "apply_to", side_effect=lambda o: o):
            bend = self.open_with(lib)

            # The picker shows why an unsuitable pair is unsuitable.
            dlg = PairDialog(bend, lib, w.part, w.opts, w.controls._unit)
            dlg.die.setCurrentText("V5t")
            self.assertIn("too narrow", dlg.result.text())
            dlg.die.setCurrentText("V8t")
            self.assertIn("Suits this bend", dlg.result.text())

            bad = ToolPair(lib.punches[0], lib.die("V5t"))
            with mock.patch.object(bends_mod.BendTable, "choose_other",
                                   return_value=bad):
                combo = w.t_bends.cellWidget(0, COL_TOOL)
                combo.setCurrentIndex(combo.findData(OTHER))
                self.pump(until=lambda: bend.tool is not None
                          and bend.tool.die.name == "V5t")
            # Still listed for the bend, marked; and warned.
            combo = w.t_bends.cellWidget(0, COL_TOOL)
            self.assertIn("does not suit", combo.currentText())
            warns = manufacturability_warnings(w.part, w.opts)
            self.assertTrue(any("does not suit" in s for s in warns))

            # Cancelling the picker leaves the bend as it was.
            with mock.patch.object(bends_mod.BendTable, "choose_other",
                                   return_value=None):
                combo.setCurrentIndex(combo.findData(OTHER))
            self.assertEqual(bend.tool.die.name, "V5t")
            self.assertEqual(combo.currentData(), bend.tool.name)

    def test_no_pair_in_range_is_flagged(self):
        r, t = self.geometry()
        bend = self.open_with(self.lib([r + 10.0], [("V8t", 8 * t)]))
        self.assertIsNone(bend.tool)
        self.assertIs(bend.radius_matched, False)
        self.assertIn("no tooling in range", self.w.bends_page.summary.text())

    def test_recommended_tooling_can_be_chosen(self):
        from partestimator.smt.gui.bends import COL_TOOL

        r, t = self.geometry()
        w = self.w
        with mock.patch.object(w.advanced, "apply_to", side_effect=lambda o: o):
            # A punch that works and a die far too wide for it.
            bend = self.open_with(self.lib([r], [("V30t", 30 * t)]))
            self.assertIsNone(bend.tool)
            self.assertTrue(any(f.code == "tool_none" and "Recommended: die" in f.text
                                for f in w.findings))
            combo = w.t_bends.cellWidget(0, COL_TOOL)
            recs = [i for i in range(combo.count())
                    if combo.itemText(i).startswith("Recommended:")]
            self.assertTrue(recs)
            self.assertIn("for your punch P0", combo.itemText(recs[0]))
            combo.setCurrentIndex(recs[0])
            self.pump(until=lambda: w._flat_job is None and bend.tool is not None)
            self.assertTrue(bend.tool.die.recommended)
            self.assertTrue(any(f.code == "tool_new" for f in w.findings))
            combo = w.t_bends.cellWidget(0, COL_TOOL)
            self.assertTrue(combo.currentText().startswith("Recommended"),
                            combo.currentText())

    def test_click_a_bend_on_the_formed_part(self):
        from partestimator.smt.tooling import Library

        self.open_with(Library())
        w = self.w
        bend = next(iter(w.part.bends.values()))
        w.show_view("folded")
        w.t_bends.clearSelection()
        w._face_picked(bend.inner_face.faces[0].index)
        self.assertIs(w.tabs.currentWidget(), w.bends_page)
        self.assertEqual(w.t_bends.selected_bend(), bend.id)

    def test_click_a_bend_on_the_flat(self):
        from partestimator.smt.tooling import Library

        self.open_with(Library())
        w = self.w
        a, b, bid, _d = w.flat2d.bend_lines[0]
        w.show_view("flat")
        w.t_bends.clearSelection()
        w.view3d.last_pick_point = [(a[0] + b[0]) / 2 + 0.5, (a[1] + b[1]) / 2, 0.0]
        w._face_picked(0)
        self.assertEqual(w.t_bends.selected_bend(), bid)

    def test_tooling_editor_saves_and_validates(self):
        from partestimator.smt.gui.bends import ToolingDialog
        from partestimator.smt.tooling import Die, Library, Punch, load_library

        folder = self.tmp / "editor"
        lib = Library([Punch("A", 0.0625 * 25.4, 88.0, None, "in")],
                      [Die("V1", 0.5 * 25.4, 88.0, None, "in")])
        dlg = ToolingDialog(lib, folder)
        self.assertEqual(dlg.punches.item(0, 1).text(), "0.0625")
        dlg.tabs.setCurrentWidget(dlg.dies)
        dlg.dies.add_row(None)
        dlg.dies.item(1, 0).setText("V2")
        dlg.dies.item(1, 1).setText("12")
        dlg.dies.item(1, 3).setText("40")
        dlg.dies.cellWidget(1, 4).setCurrentText("mm")
        dlg.punches.add_row(None)                    # left empty: ignored
        dlg._save()
        back, problems = load_library(folder)
        self.assertEqual(problems, [])
        self.assertEqual([p.name for p in back.punches], ["A"])
        self.assertEqual([d.name for d in back.dies], ["V1", "V2"])
        self.assertAlmostEqual(back.dies[1].v_opening, 12.0)
        self.assertIsNotNone(back.dies[1].max_load)

        bad = ToolingDialog(Library(), folder)
        bad.punches.add_row(None)
        bad.punches.item(0, 0).setText("C")
        bad.punches.item(0, 1).setText("x")
        with mock.patch.object(QMessageBox, "warning") as warn:
            bad._save()
        warn.assert_called_once()
        self.assertEqual(len(load_library(folder)[0].punches), 1)   # not overwritten

    def test_edit_tooling_keeps_pairs_by_name(self):
        from partestimator.smt import tooling
        from partestimator.smt.gui import app as app_mod
        from partestimator.smt.tooling import Die, Library, Punch

        r, t = self.geometry()
        bend = self.open_with(self.lib([r], [("V", 8 * t)]))
        self.assertEqual(bend.tool.name, "P0 / V")
        w = self.w

        class Fake:
            Accepted = 1

            def __init__(self, *_a, **_k):
                self.lib = Library([Punch("P0", r, units="mm")],
                                   [Die("V", 9 * t, units="mm")])

            def exec(self):
                return 1

        with mock.patch.object(app_mod, "ToolingDialog", Fake), \
                mock.patch.object(tooling, "library_dir", return_value=self.tmp), \
                mock.patch.object(QMessageBox, "question", return_value=QMessageBox.No), \
                mock.patch.object(w.advanced, "apply_to", side_effect=lambda o: o):
            w.edit_tooling()
            self.pump(until=lambda: w._flat_job is None)
        self.assertAlmostEqual(bend.tool.die.v_opening, 9 * t)
        self.assertAlmostEqual(bend.v_die, 9 * t)

    def test_shop_folder_files_are_created(self):
        from partestimator.smt.tooling import library_dir

        self.w.reload_tooling()
        self.assertTrue((library_dir() / "punches.csv").is_file())
        self.assertTrue((library_dir() / "dies.csv").is_file())


if __name__ == "__main__":
    unittest.main()
