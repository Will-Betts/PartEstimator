"""Shop tuning in the real window: real STEP files analysed in worker
processes and captured, the Tuning window driven as a user would, and the
Machining tab's "Save to tuning library" and "Open in Machining tab".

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
class TestTuningLibrary(unittest.TestCase):
    """One library, built up step by step: the tests run in name order."""

    @classmethod
    def setUpClass(cls):
        from partestimator.machining import tuning
        from partestimator.machining.geometry import rates
        from tests import occparts

        cls.app = QApplication.instance() or QApplication([])
        cls.tmp = Path(tempfile.mkdtemp())
        cls.folder = cls.tmp / "lib"
        cls.env = mock.patch.dict(os.environ, {tuning.ENV_DIR: str(cls.folder)})
        cls.env.start()
        # Tabbed fixturing sets a plate part's setups from its procedure; these
        # tests are about the library, so they run without it (test_fixture_gui
        # covers tabbed parts in the library).
        from partestimator.machining.geometry import fixture

        cls.fixture = fixture
        fixture.set_standard(fixture.FixtureSettings(enabled=False))
        src = cls.tmp / "src"
        src.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.files = [occparts.machined_plate(src), occparts.block(src),
                         occparts.turned_part(src), occparts.l_bracket(src)]
            cls.extra = occparts.plate_with_spotface(src)
        cls.table = rates.load_rates()
        cls.tuning = tuning

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.fixture.set_standard(None)
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def spin(self, busy, timeout=300):
        t0 = time.time()
        while busy():
            self.app.processEvents()
            time.sleep(0.02)
            self.assertLess(time.time() - t0, timeout, "never finished")
        self.app.processEvents()

    def window(self):
        from partestimator.machining.ui.tuning_window import TuningWindow

        defaults = {"material": "Aluminum 6061-T6", "finish_uin": 63.0, "operations": 2}
        return TuningWindow(self.table, defaults=lambda: defaults, folder=self.folder)

    def test_1_add_captures_and_keeps_no_step_files(self):
        from partestimator.machining.ui import tuning_window as tw

        w = self.window()
        w.add_paths(self.files)
        self.spin(w.is_busy)
        lib = w.library
        self.assertEqual(len(lib.entries), 4, w.lbl_busy.text())
        self.assertTrue(all(lib.has_snapshot(e) for e in lib.entries))
        self.assertEqual(list(self.folder.rglob("*.step")), [])
        self.assertEqual({e.material for e in lib.entries}, {"Aluminum 6061-T6"})
        self.assertEqual({e.operations for e in lib.entries}, {2})
        turned = next(e for e in lib.entries if e.part == "turned")
        self.assertEqual((turned.process, turned.stock_type), ("lathe", "round"))
        self.assertEqual(w.parts.item(0, tw.C_STATUS).text(), "no measured time")
        self.assertTrue(w.parts.item(0, tw.C_EST).text())
        # The same files again add nothing.
        w.add_paths(self.files[:2])
        self.spin(w.is_busy)
        self.assertEqual(len(w.library.entries), 4)
        self.assertIn("Already in the library", w.lbl_busy.text())

    def test_2_edit_in_the_table(self):
        from partestimator.machining.ui import tuning_window as tw

        w = self.window()
        for r in range(w.parts.rowCount()):
            est = float(w.parts.item(r, tw.C_EST).text().replace(",", ""))
            w.parts.item(r, tw.C_MEASURED).setText(f"{est * 1.5:.2f}")
        before = w.parts.item(1, tw.C_EST).text()
        w.parts.item(1, tw.C_OPS).setText("3")
        w.parts.item(1, tw.C_TAPPED).setText("nonsense")       # put back as it was
        w.parts.item(0, tw.C_STOCK).setText("plate 1 x 6 x 8")
        w.parts.item(3, tw.C_STOCK).setText("plate 1 x 6")     # refused, kept
        lib = self.tuning.Library.load(self.folder)            # saved as it goes
        self.assertTrue(all(e.measured_min for e in lib.entries))
        self.assertEqual(lib.entries[1].operations, 3)
        self.assertIsNone(lib.entries[1].tapped_holes)
        self.assertEqual((lib.entries[0].stock_type, lib.entries[0].stock_size),
                         ("plate", "1 x 6 x 8"))
        self.assertNotEqual(lib.entries[3].stock_size, "1 x 6")
        self.assertIn("T x W x L", w.lbl_busy.text())
        self.assertNotEqual(w.parts.item(1, tw.C_EST).text(), before)
        self.assertEqual(w.parts.item(2, tw.C_STATUS).text(), "ready")
        # Measured = 1.5 x the shown (rounded) estimate: -33%, give or take
        # the rounding.
        self.assertIn(w.parts.item(2, tw.C_ERR).text(), ("-33%", "-34%", "-32%"))

    def test_3_fit_and_save(self):
        w = self.window()
        w.run_fit()
        self.spin(w.is_busy)
        self.assertIsNotNone(w._fit, w.lbl_busy.text())
        self.assertEqual(len(w._fit.parts), 4)
        self.assertLess(w._fit.after.median_error_pct, w._fit.before.median_error_pct)
        seen = []
        w.tuningChanged.connect(lambda: seen.append(1))
        w.save_fit()
        self.assertEqual(seen, [1])
        prof, state = self.tuning.load_tuned_profile(self.folder)
        self.assertIn("tuned to 4 parts", state.describe())
        self.assertGreater(prof.get("calibrate_roughing"), 1.0)

    def test_4_machining_tab_save_and_open(self):
        from partestimator.machining.geometry import pipeline
        from partestimator.machining.ui import tuning_window as tw
        from partestimator.machining.ui.main_window import MainWindow

        m = MainWindow()
        self.addCleanup(m.close)
        self.assertIn("tuned to 4 parts", m.lbl_tuning.text())
        res = pipeline.compute_analysis(str(self.extra), options=m._analysis_options())
        m._current_path = str(self.extra)
        m._on_analysis_finished(res)
        m.material_combo.setCurrentText("Aluminum 7075-T6")
        m.operations_spin.setValue(3)
        m.stock_controls.spin_l.setValue(m.stock_controls.spin_l.value() + 1.0)
        stock_rows = m.stock_controls.stock().table_rows()
        on_screen = m._current_estimate().door_to_door_minutes

        def accept(dlg):
            dlg.measured.setValue(42.0)
            return 1

        with mock.patch.object(tw.SaveToLibraryDialog, "exec", accept):
            m.save_to_library()
        lib = self.tuning.Library.load(self.folder)
        e = lib.entries[-1]
        self.assertEqual((e.material, e.operations, e.measured_min, e.stock_type),
                         ("Aluminum 7075-T6", 3, 42.0, "plate"))
        self.assertEqual(Path(e.source_file), self.extra.resolve())
        self.assertEqual(list(self.folder.rglob("*.step")), [])
        # The library estimates it exactly as the window did.
        prof, _state = self.tuning.load_tuned_profile(self.folder)
        prep = self.tuning.prepare(e, lib.load_snapshot(e), prof)
        self.assertAlmostEqual(self.tuning.estimate(prep, self.table, prof).door_to_door_minutes,
                               on_screen, places=6)

        # Change everything, then open it back from the library.
        m.material_combo.setCurrentText("Aluminum 6061-T6")
        m.operations_spin.setValue(1)
        opened = []
        m.fileOpened.connect(opened.append)
        m.open_library_entry(e, lib)
        self.spin(lambda: m._runner is not None)
        self.assertEqual(opened, [e.source_file])
        self.assertEqual(m.material_combo.currentText(), "Aluminum 7075-T6")
        self.assertEqual(m.operations_spin.value(), 3)
        self.assertEqual(m.stock_controls.stock().table_rows(), stock_rows)

        # Saving again updates the same entry rather than adding one.
        with mock.patch.object(tw.SaveToLibraryDialog, "exec", accept):
            m.save_to_library()
        self.assertEqual(len(self.tuning.Library.load(self.folder).entries), len(lib.entries))

    def test_5_a_moved_step_file_still_fits(self):
        w = self.window()
        e = w.library.entries[0]
        e.source_file = str(self.tmp / "gone.step")
        w.library.save()
        w.reload()
        from partestimator.machining.ui import tuning_window as tw

        self.assertEqual(w.parts.item(0, tw.C_STATUS).text(), "ready")
        with mock.patch("partestimator.machining.ui.tuning_window.QMessageBox.information") as info:
            w.parts.selectRow(0)
            w.open_selected()
        info.assert_called_once()

    def test_6_back_to_shipped(self):
        w = self.window()
        with mock.patch("partestimator.machining.ui.tuning_window.QMessageBox.question",
                        return_value=QMessageBox.Yes):
            w.clear_fit()
        _prof, state = self.tuning.load_tuned_profile(self.folder)
        self.assertFalse(state.active)

    def test_7_command_line_add(self):
        from partestimator import __main__ as cli

        folder = self.tmp / "cli"
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = cli.main(["tune", "--dir", str(folder), "--add", str(self.files[1]),
                           "--material", "Aluminum 6061-T6", "--operations", "2"])
        self.assertEqual(rc, 0, out.getvalue())
        lib = self.tuning.Library.load(folder)
        self.assertEqual([(e.part, e.material, e.operations) for e in lib.entries],
                         [("block", "Aluminum 6061-T6", 2)])
        self.assertTrue(lib.has_snapshot(lib.entries[0]))
        self.assertEqual(list(folder.rglob("*.step")), [])


try:
    from PySide6.QtWidgets import QApplication as _QApp  # noqa: F401

    HAVE_QT = True
except Exception:  # noqa: BLE001
    HAVE_QT = False


@unittest.skipUnless(HAVE_QT, "needs Qt")
class TestDeepTuneWindow(unittest.TestCase):
    """The deep tune, tolerance column and grouped settings, on a library
    of hand-built captured parts (no CAD kernel needed)."""

    def setUp(self):
        from partestimator.machining import tuning
        from partestimator.machining.geometry import rates
        from PySide6.QtWidgets import QApplication as App

        from tests.timing.support import prismatic_features

        self.app = App.instance() or App([])
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.tuning = tuning
        lib = tuning.Library(self.tmp / "lib")
        for i in range(10):
            mat = "Stainless 304" if i % 3 == 0 else "Aluminum 6061-T6"
            lib.add(tuning.Entry(part=f"p{i}", id=f"id{i}", material=mat,
                                 stock_size=f"{1 + i * 0.25} x 4 x 6",
                                 measured_min=(30.0 if mat.startswith("Stainless") else 10.0)
                                 + 2 * i),
                    {"format": tuning.CAPTURE_FORMAT,
                     "features": prismatic_features(volume_in3=3.0 + i), "holes": [],
                     "turning": None})
        lib.save()
        from partestimator.machining.ui.tuning_window import TuningWindow

        self.w = TuningWindow(rates.load_rates(), folder=self.tmp / "lib")
        self.addCleanup(self.w.close)

    def spin(self, busy, timeout=600):
        t0 = time.time()
        while busy():
            self.app.processEvents()
            time.sleep(0.02)
            self.assertLess(time.time() - t0, timeout, "never finished")
        self.app.processEvents()

    def test_tolerance_is_edited_in_the_table(self):
        from partestimator.machining.ui import tuning_window as tw

        self.w.parts.item(1, tw.C_TOL).setText("0.001")
        self.assertEqual(self.w.library.entries[1].tolerance_in, 0.001)
        again = self.tuning.Library.load(self.tmp / "lib")
        self.assertEqual(again.entries[1].tolerance_in, 0.001)
        self.w.parts.item(1, tw.C_TOL).setText("")
        self.assertIsNone(self.w.library.entries[1].tolerance_in)

    def test_hold_near_shipped_is_passed_to_the_fit(self):
        self.assertEqual(self.w.cmb_hold.currentData(), "normal")
        self.w.cmb_hold.setCurrentIndex(self.w.cmb_hold.findData("firm"))
        calls = []
        real = self.tuning.fit

        def spy(*a, **kw):
            calls.append(kw.get("hold"))
            return real(*a, **kw)

        with mock.patch.object(self.tuning, "fit", spy):
            self.w.run_fit()
            self.spin(lambda: self.w._thread is not None)
        self.assertEqual(calls, ["firm"])
        self.assertEqual(self.w._fit.hold, "firm")
        self.assertIn("Away from shipped", self.w.lbl_summary.text())

    def test_settings_are_grouped_and_ticks_kept(self):
        rows = self.w._knob_rows
        self.assertIn("Material", rows)
        self.assertIn("Tolerance", rows)
        labels = [k.label for k in rows if not isinstance(k, str)]
        self.assertIn("Machinability, Stainless ×", labels)
        self.assertIn("Machinability, Aluminum 6061-T6 ×", labels)
        self.assertEqual(sorted(self.w.selected_keys()),
                         sorted(k.key for k in self.tuning.KNOBS if k.default))
        r = next(i for i, k in enumerate(rows)
                 if not isinstance(k, str) and k.key == "machinability_stainless")
        from PySide6.QtCore import Qt

        self.w.knobs.item(r, 0).setCheckState(Qt.Checked)
        self.w._fill_knobs()
        self.assertIn("machinability_stainless", self.w.selected_keys())

    def test_a_value_typed_into_in_use_is_set_by_hand(self):
        def row(key):
            return next(i for i, k in enumerate(self.w._knob_rows)
                        if not isinstance(k, str) and k.key == key)

        from PySide6.QtCore import Qt

        key = "between_operations_min"
        cell = self.w.knobs.item(row(key), 2)
        self.assertTrue(cell.flags() & Qt.ItemIsEditable)
        cell.setText("5")
        self.spin(lambda: key not in self.w.state.manual, timeout=10)
        self.assertEqual(self.w.profile.values[key], 5.0)
        self.assertEqual(self.tuning.hand_set_keys(self.tmp / "lib"), {key})
        self.assertIn("held", self.w.knobs.item(row(key), 5).text())
        self.w.knobs.item(row(key), 2).setText("")
        self.spin(lambda: key in self.w.state.manual, timeout=10)
        self.assertEqual(self.w.profile.values[key], 0.0)
        from partestimator.machining.ui import tuning_window as tw

        with mock.patch.object(tw.QMessageBox, "warning") as warn:
            self.w.knobs.item(row(key), 2).setText("lots")
            self.spin(lambda: not warn.called, timeout=10)
        self.assertEqual(self.tuning.hand_set_keys(self.tmp / "lib"), set())

    def test_the_tuning_becomes_the_starting_values(self):
        from partestimator.machining.ui import tuning_window as tw

        self.assertFalse(self.w.btn_start.isEnabled())       # nothing saved yet
        self.w.run_fit()
        self.spin(lambda: self.w._thread is not None)
        self.w.save_fit()
        self.w._update_buttons()
        self.assertTrue(self.w.btn_start.isEnabled())
        in_use = dict(self.w.profile.values)
        fitted = dict(self.w.state.fitted)
        self.w.make_start()
        self.assertEqual(self.w.profile.values, in_use)        # estimates unchanged
        self.assertEqual(self.w.state.start, fitted)
        self.assertEqual(self.w.state.fitted, {})
        self.assertEqual(self.w.knobs.horizontalHeaderItem(1).text(), "Start")
        self.assertFalse(self.w.btn_start.isEnabled())
        self.assertTrue(self.w.btn_clear.isEnabled())

        def pick(label):
            return lambda box: next(b for b in box.buttons() if b.text() == label)

        with mock.patch.object(tw.QMessageBox, "exec", lambda box: 0), \
                mock.patch.object(tw.QMessageBox, "clickedButton", pick("Fitted values only")):
            self.w.clear_fit()
        self.assertEqual(self.w.state.start, fitted)          # kept
        with mock.patch.object(tw.QMessageBox, "exec", lambda box: 0), \
                mock.patch.object(tw.QMessageBox, "clickedButton", pick("Starting values too")):
            self.w.clear_fit()
        self.assertEqual(self.w.state.start, {})
        self.assertEqual(self.w.knobs.horizontalHeaderItem(1).text(), "Shipped")

    def test_load_unload_is_set_by_hand_only(self):
        from PySide6.QtCore import Qt

        for key in ("load_unload_base_min", "lathe_load_unload_min"):
            r = next(i for i, k in enumerate(self.w._knob_rows)
                     if not isinstance(k, str) and k.key == key)
            self.assertFalse(self.w.knobs.item(r, 0).flags() & Qt.ItemIsUserCheckable)
            self.assertTrue(self.w.knobs.item(r, 2).flags() & Qt.ItemIsEditable)
            self.assertIn("set by hand only", self.w.knobs.item(r, 5).text())
            self.assertNotIn(key, self.w.selected_keys())

    def test_starting_values_are_loaded_from_a_file(self):
        from partestimator.machining.ui import tuning_window as tw

        self.tuning.set_by_hand("load_unload_base_min", 3.0, self.tmp / "lib")
        self.w.profile, self.w.state = self.tuning.load_tuned_profile(self.tmp / "lib")
        path = self.tmp / "ideal_start.csv"
        path.write_text("key,value,source,notes\ncalibrate_roughing,1.5,start,\n"
                        "load_unload_base_min,1.5,start,\n", encoding="utf-8")
        self.assertTrue(self.w.btn_load_start.isEnabled())
        with mock.patch.object(tw.QMessageBox, "question",
                               return_value=tw.QMessageBox.Yes) as asked:
            self.w.load_start(str(path))
        self.assertTrue(asked.called)                          # the hand-set clash
        self.assertEqual(self.w.state.start, {"calibrate_roughing": 1.5,
                                              "load_unload_base_min": 1.5})
        self.assertEqual(self.w.state.manual, {})
        self.assertEqual(self.w.profile.values["calibrate_roughing"], 1.5)
        self.assertEqual(self.w.knobs.horizontalHeaderItem(1).text(), "Start")
        path.write_text("key,value\nno_such_setting,1\n", encoding="utf-8")
        with mock.patch.object(tw.QMessageBox, "warning") as warned:
            self.w.load_start(str(path))
        self.assertTrue(warned.called)
        self.assertEqual(self.w.state.start["calibrate_roughing"], 1.5)   # unchanged

    def test_split_figures_are_set_by_hand_from_the_button(self):
        from PySide6.QtCore import Qt

        from partestimator.machining.ui import tuning_window as tw

        self.assertFalse(self.w.btn_split.isEnabled())       # no deep tune yet
        T = self.tuning.SplitTerm
        split = self.tuning.Split([T("Per operation, mill", "min", 0.5, 2.5, 1.0, 4.0, 10),
                                   T("Per operation, lathe", "min", 0.35, 2.0, 1.0, 3.0, 4)],
                                  10, 0.5, 0.4)
        deep = self.tuning.DeepInfo([], 1.0, [], [], None, [], [], split=split)
        self.w._fit = self.tuning.Fit([], [], self.tuning.Stats(), self.tuning.Stats(),
                                      None, [], deep=deep)
        self.w._update_buttons()
        self.assertTrue(self.w.btn_split.isEnabled())

        dlg = tw.SplitSettingsDialog(self.w._split_settings(), self.w)
        self.assertEqual(dlg.table.rowCount(), 2)
        dlg.table.item(1, 0).setCheckState(Qt.Unchecked)     # not the lathe
        with mock.patch.object(tw, "SplitSettingsDialog", return_value=dlg), \
                mock.patch.object(dlg, "exec", return_value=tw.QDialog.Accepted):
            self.w.use_split()
        self.assertEqual(self.tuning.hand_set_keys(self.tmp / "lib"),
                         {"load_unload_base_min"})
        self.assertEqual(self.w.profile.values["load_unload_base_min"], 2.5)
        self.assertIn("Load / unload, mill (min) 2.5", self.w.lbl_busy.text())

    def test_a_block_of_cells_copies_as_a_spreadsheet_range(self):
        from PySide6.QtCore import QEvent, QItemSelection, QItemSelectionModel, Qt
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtWidgets import QApplication as App

        from partestimator.machining.ui import tuning_window as tw

        t = self.w.parts
        model = t.model()
        block = QItemSelection(model.index(0, tw.C_PART), model.index(2, tw.C_MEASURED))
        t.selectionModel().select(block, QItemSelectionModel.ClearAndSelect)
        App.sendEvent(t, QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.ControlModifier))
        rows = [r.split("\t") for r in App.clipboard().text().split("\n")]
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(rows[0]), tw.C_MEASURED - tw.C_PART + 1)
        self.assertEqual(rows[1][0], "p1")
        self.assertEqual(rows[0][tw.C_MAT - tw.C_PART], "Stainless 304")   # a dropdown
        self.assertEqual(rows[2][-1], "14")
        # Just the estimates, with the header, from the right-click menu's action.
        est = QItemSelection(model.index(0, tw.C_EST), model.index(9, tw.C_EST))
        t.selectionModel().select(est, QItemSelectionModel.ClearAndSelect)
        from partestimator.ui_common import copy_selection

        text = copy_selection(t, headers=True)
        lines = text.split("\n")
        self.assertEqual(lines[0], "Estimate min")
        self.assertEqual(len(lines), 11)
        self.assertTrue(all(float(x.replace(",", "")) > 0 for x in lines[1:]))
        # The fit's tables copy too.
        self.assertEqual(self.w.knobs.contextMenuPolicy(), Qt.CustomContextMenu)
        self.assertEqual(self.w.fit_parts.contextMenuPolicy(), Qt.CustomContextMenu)

    def test_import_and_an_older_capture(self):
        from partestimator.machining.ui import tuning_window as tw

        other = self.tuning.Library(self.tmp / "other")
        snap = {"format": 1, "features": {"volume_in3": 2.0}, "holes": [], "turning": None}
        other.add(self.tuning.Entry(part="old-part", id="old1", material="Aluminum 6061-T6",
                                    stock_size="1 x 4 x 6", measured_min=12.0), snap)
        other.save()
        self.w.import_from(self.tmp / "other")
        self.assertIn("Imported 1 part", self.w.lbl_busy.text())
        r = next(i for i, e in enumerate(self.w.library.entries) if e.part == "old-part")
        self.assertIn("older version", self.w.parts.item(r, tw.C_STATUS).text())
        self.assertIn("captured by an older version", self.w.lbl_parts.text())
        # Refresh with nothing selected takes the older ones; this one has no file.
        self.w.parts.clearSelection()
        self.w.refresh_selected()
        self.spin(self.w.is_busy)
        self.assertIn("no longer there", self.w.lbl_busy.text())

    def test_an_empty_library_offers_one_found_elsewhere(self):
        from unittest import mock

        from partestimator.machining.ui.tuning_window import TuningWindow
        from partestimator.machining.geometry import rates

        with mock.patch.object(self.tuning, "other_libraries",
                               return_value=[self.tmp / "lib"]):
            w = TuningWindow(rates.load_rates(), folder=self.tmp / "empty")
            self.addCleanup(w.close)
            self.assertFalse(w.lbl_found.isHidden())
            self.assertIn("Import it", w.lbl_found.text())
            w.lbl_found.linkActivated.emit(str(self.tmp / "lib"))
        self.assertEqual(len(w.library.entries), 10)
        self.assertTrue(w.lbl_found.isHidden())

    def test_deep_tune_runs_shows_findings_and_saves(self):
        self.w.run_deep()
        self.assertFalse(self.w.btn_fit.isEnabled())
        self.spin(self.w.is_busy)
        fit = self.w._fit
        self.assertIsNotNone(fit, self.w.lbl_busy.text())
        self.assertIsNotNone(fit.deep)
        self.assertNotAlmostEqual(fit.values()["machinability_stainless"], 1.0, places=2)
        self.assertFalse(self.w.findings.isHidden())
        self.assertIn("relative std dev", self.w.findings.toPlainText())
        self.assertIn("On parts it did not see", self.w.lbl_summary.text())
        self.assertTrue(all(self.w.fit_parts.item(r, 5).text()
                            for r in range(self.w.fit_parts.rowCount())))
        self.w.save_fit()
        _prof, state = self.tuning.load_tuned_profile(self.tmp / "lib")
        self.assertIn("machinability_stainless", state.fitted)


if __name__ == "__main__":
    unittest.main()
