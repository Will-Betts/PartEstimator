"""The sheet metal window as manufacturing instructions: the warning banner,
the Notes tab by severity, flagged rows on the Bends tab, the drawing and
warning marks on the flat and the formed part, the check settings, and the
setup sheet PDF.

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
    from PySide6.QtWidgets import QApplication, QFileDialog

    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False


@unittest.skipUnless(HAVE, "needs the CAD kernel and Qt")
class TestManufacturingWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partestimator.smt.gui.app import MainWindow
        from tests import occparts

        cls.app = QApplication.instance() or QApplication([])
        cls.tmp = Path(tempfile.mkdtemp())
        with contextlib.redirect_stdout(io.StringIO()):
            cls.path = occparts.z_section(cls.tmp)
        cls.w = MainWindow()
        with mock.patch.object(cls.w.advanced, "apply_to", side_effect=lambda o: o):
            cls.w.load(cls.path)
            t0 = time.time()
            while cls.w.part is None or cls.w.btn_cancel.isEnabled():
                cls.app.processEvents()
                time.sleep(0.02)
                if time.time() - t0 > 120:
                    raise RuntimeError("never finished")
        for _ in range(10):
            cls.app.processEvents()

    @classmethod
    def tearDownClass(cls):
        cls.w.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_banner_counts_the_findings(self):
        from partestimator.smt.checks import counts

        w = self.w
        e, c = counts(w.findings)
        self.assertTrue(e + c > 0, "the Z-section should have at least a caution")
        self.assertFalse(w.banner.isHidden())
        self.assertIn(f"{c} caution", w.banner.text.text())
        self.assertIn("Notes (", w.tabs.tabText(2))
        w._show_warnings()
        self.assertIs(w.tabs.currentWidget(), w.t_notes)

    def test_notes_list_errors_first_and_jump_to_the_bend(self):
        w = self.w
        sev = [w.t_notes.item(r, 0).text() for r in range(w.t_notes.rowCount())]
        flagged = [s for s in sev if s in ("ERROR", "CAUTION")]
        self.assertEqual(flagged, sorted(flagged, key=lambda s: s != "ERROR"))
        row = next(r for r in range(w.t_notes.rowCount())
                   if w.t_notes.finding(r) is not None and w.t_notes.finding(r).bends)
        f = w.t_notes.finding(row)
        w.t_bends.clearSelection()
        w.t_notes._clicked(row, 1)
        self.assertEqual(w.t_bends.selected_bend(), f.bends[0])
        self.assertIs(w._focus, f)

    def test_bends_table_marks_flagged_bends_and_setups(self):
        from partestimator.smt.checks import by_bend

        w = self.w
        flagged = by_bend(w.findings)
        ids = sorted(w.part.bends)
        for r, bid in enumerate(ids):
            mark = w.t_bends.item(r, 0).text()
            self.assertEqual(mark.startswith(("⚠", "⛔")), bid in flagged, mark)
            self.assertEqual(w.t_bends.item(r, 10).text(), "A")

    def test_drawing_on_the_flat_and_marks_on_the_formed_part(self):
        w = self.w
        w.show_view("flat")
        ov = w.view3d._overlay
        self.assertIsNotNone(ov)
        self.assertTrue(any(lb.text.startswith("1  A:") for lb in ov.labels))
        self.assertTrue(any(lb.text.startswith("SETUP A") for lb in ov.labels))
        # Off by default, for a clean view.
        self.assertFalse(w.chk_drawing.isChecked())
        hidden = len(w.view3d._overlay_actors)
        w.chk_drawing.setChecked(True)
        self.assertGreater(len(w.view3d._overlay_actors), hidden)
        w.chk_drawing.setChecked(False)
        w.show_view("folded")
        self.assertIsNone(w.view3d._overlay)
        self.assertTrue(w.view3d._marks)
        w.show_view("flat")

    def test_grain_arrow_on_the_flat_with_the_drawing_off(self):
        w = self.w
        w.show_view("flat")
        saved = w.opts.grain_deg
        try:
            w.opts.grain_deg = 45
            w._apply_marks()
            labels = [lb for lb in w.view3d._overlay.labels if lb.text.startswith("GRAIN")]
            self.assertEqual([lb.text for lb in labels], ["GRAIN 45°"])
            self.assertTrue(all(lb.always for lb in labels))
            w.opts.grain_deg = None
            w._apply_marks()
            self.assertFalse(any(lb.text.startswith("GRAIN")
                                 for lb in w.view3d._overlay.labels))
        finally:
            w.opts.grain_deg = saved
            w._apply_marks()

    def test_check_settings_apply_straight_away(self):
        w = self.w
        before = len(w.findings)
        w.set_check_rules(cut_clearance_t=3.0, min_segment_v=1000.0)
        self.assertTrue(any(f.code == "short_segment" for f in w.findings))
        self.assertGreater(len(w.findings), before)
        w.set_check_rules(cut_clearance_t=2.0, min_segment_v=1.0)
        self.assertFalse(any(f.code == "short_segment" for f in w.findings))

    def test_setup_sheet_pdf(self):
        from partestimator.smt.gui import sheet_dialog
        from partestimator.smt.gui.setup_sheet import SheetInfo

        w = self.w
        out = self.tmp / "sheet.pdf"
        entered = SheetInfo("PN-7", "C", "Test bracket", "12", self.path.name)
        with mock.patch.object(sheet_dialog.SetupSheetDialog, "exec",
                               return_value=1), \
                mock.patch.object(sheet_dialog.SetupSheetDialog, "info",
                                  return_value=entered), \
                mock.patch.object(QFileDialog, "getSaveFileName",
                                  return_value=(str(out), "PDF (*.pdf)")):
            w.setup_sheet()
        self.assertTrue(out.is_file())
        self.assertEqual(out.read_bytes()[:5], b"%PDF-")
        self.assertEqual(w._sheet_info.part_no, "PN-7")

    def test_setup_sheet_image_is_a_full_page(self):
        from partestimator.smt.gui.setup_sheet import SheetInfo, render_setup_sheet_image

        w = self.w
        img = render_setup_sheet_image(w.part, w.opts, w.flat2d, SheetInfo("X"), dpi=50)
        self.assertEqual((img.width(), img.height()), (550, 425))
        # Not blank: the title block and drawing put dark pixels on the page.
        dark = sum(1 for x in range(0, 550, 5) for y in range(0, 425, 5)
                   if img.pixelColor(x, y).lightness() < 128)
        self.assertGreater(dark, 50)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE, "needs the CAD kernel and Qt")
class TestBendSequenceWindow(unittest.TestCase):
    """The bend sequence on the Bends tab: Step and Back gauge columns, Move
    up / Move down, Re-sequence, the press settings, and page 2 of the sheet."""

    @classmethod
    def setUpClass(cls):
        TestManufacturingWindow.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        cls.w.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _steps(self):
        from partestimator.smt.gui.bends import COL_STEP

        t = self.w.t_bends
        return [t.item(r, COL_STEP).text() for r in range(t.rowCount())]

    def test_step_and_gauge_columns(self):
        from partestimator.smt.gui.bends import COL_GAUGE, COLUMNS

        w = self.w
        self.assertIsNotNone(w.sequence)
        self.assertEqual(COLUMNS[-2:], ("Step", "Back gauge"))
        steps = self._steps()
        self.assertEqual(sorted(s.split()[0] for s in steps), ["1", "2"])
        self.assertTrue(any("flip over" in s for s in steps), steps)
        self.assertTrue(all(w.t_bends.item(r, COL_GAUGE).text()
                            for r in range(w.t_bends.rowCount())))
        self.assertIn("2 steps", w.bends_page.seq_summary.text())

    def test_move_and_resequence(self):
        w = self.w
        auto = w.sequence.order()
        w.t_bends.select_bend(auto[1])
        w.move_bend(-1)
        self.assertEqual(w.sequence.order(), auto[::-1])
        self.assertTrue(w.sequence.manual)
        self.assertIn("set by hand", w.bends_page.seq_summary.text())
        self.assertTrue(w.bends_page.btn_reseq.isEnabled())
        w.move_bend(-1)                              # already first: no change
        self.assertEqual(w.sequence.order(), auto[::-1])
        w.resequence()
        self.assertFalse(w.sequence.manual)
        self.assertEqual(w.sequence.order(), auto)
        self.assertFalse(w.bends_page.btn_reseq.isEnabled())

    def test_press_too_low_is_an_error(self):
        w = self.w
        try:
            w.set_check_rules(cut_clearance_t=2.0, min_segment_v=1.0,
                              press_open_height=150.0)
            self.assertTrue(any(f.code == "collision" and f.is_error
                                for f in w.findings))
            self.assertIn("Collides", w.bends_page.seq_summary.text())
        finally:
            w.set_check_rules(cut_clearance_t=2.0, min_segment_v=1.0,
                              press_open_height=381.0)
        self.assertFalse(any(f.code == "collision" for f in w.findings))
        with self.assertRaises(TypeError):
            w.set_check_rules(2.0, 1.0, press_bogus=1.0)

    def test_sheet_has_a_sequence_page(self):
        from partestimator.smt.gui.setup_sheet import (SheetInfo, page_count,
                                                       render_setup_sheet_image)

        w = self.w
        # Page 1, the steps, and the setups on the bed.
        self.assertEqual(page_count(w.sequence), 3)
        pages = page_count(w.sequence, w.findings)
        img = render_setup_sheet_image(w.part, w.opts, w.flat2d, SheetInfo("X"),
                                       findings=w.findings, dpi=50, sequence=w.sequence,
                                       page=2)
        self.assertEqual((img.width(), img.height()), (550, 425))
        dark = sum(1 for x in range(0, 550, 5) for y in range(0, 425, 5)
                   if img.pixelColor(x, y).lightness() < 128)
        self.assertGreater(dark, 50)
        self.assertIsNotNone(w.sequence.plan)
        bed = render_setup_sheet_image(w.part, w.opts, w.flat2d, SheetInfo("X"),
                                       findings=w.findings, dpi=50, sequence=w.sequence,
                                       page=3)
        dark = sum(1 for x in range(0, 550, 5) for y in range(0, 425, 5)
                   if bed.pixelColor(x, y).lightness() < 128)
        self.assertGreater(dark, 20)
        with self.assertRaises(ValueError):
            render_setup_sheet_image(w.part, w.opts, w.flat2d, SheetInfo("X"),
                                     findings=w.findings, sequence=w.sequence,
                                     page=pages + 1)

    def test_pages_steps_and_the_whole_warnings_list(self):
        from types import SimpleNamespace

        from partestimator.smt.checks import CAUTION, Finding
        from partestimator.smt.gui import setup_sheet as ss

        seq = SimpleNamespace(steps=list(range(9)))
        few = [Finding(CAUTION, "x", "short", (), None)]
        plan = ss._pages(seq, few)
        self.assertEqual(plan, [("main",), ("steps", 0, 3), ("steps", 3, 6),
                                ("steps", 6, 9)])
        many = [Finding(CAUTION, "x", f"warning {i} " + "word " * 40, (), None)
                for i in range(80)]
        plan = ss._pages(seq, many)
        warn = [pg for pg in plan if pg[0] == "warnings"]
        self.assertGreater(len(warn), 1)
        covered = [i for _k, a, b in warn for i in range(a, b)]
        self.assertEqual(covered, list(range(80)))      # every one, once, in order

    def test_every_page_is_marked_for_reference_only(self):
        PAGE_BOTTOM_BAND_Y = 413          # 8.27 in down the page at 50 dpi
        from partestimator.smt.gui.setup_sheet import (REFERENCE, SheetInfo, page_count,
                                                       render_setup_sheet_image)

        w = self.w
        self.assertEqual(REFERENCE, "FOR REFERENCE ONLY")      # just that: no explanation
        for page in range(1, page_count(w.sequence, w.findings) + 1):
            img = render_setup_sheet_image(w.part, w.opts, w.flat2d, SheetInfo("X"),
                                           findings=w.findings, dpi=50,
                                           sequence=w.sequence, page=page)
            # A pink band across the top and another across the bottom.
            def pink(y):
                return sum(1 for x in range(30, 520, 5)
                           if (c := img.pixelColor(x, y)).red() - c.green() > 15)
            self.assertGreater(pink(8), 80, page)
            self.assertGreater(pink(PAGE_BOTTOM_BAND_Y), 80, page)
            # and no watermark over the middle of the page
            self.assertLess(sum(1 for x in range(100, 450, 5) for y in range(150, 280, 5)
                                if (c := img.pixelColor(x, y)).red() - c.green() > 40
                                and c.lightness() > 150), 20, page)
