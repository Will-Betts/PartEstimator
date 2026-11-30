"""The system specification builds (tools/system_spec/build.py): its live
numbers come from the estimator, and it renders to a PDF.

Needs the CAD kernel and Qt.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import OCP  # noqa: F401
    import PySide6  # noqa: F401

    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAVE, "needs the CAD kernel and Qt")
class TestSystemSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partestimator.machining.geometry import stock

        sys.path.insert(0, str(ROOT / "tools" / "system_spec"))
        import build

        cls.build = build
        # A PC set to other allowances still gets the shipped document.
        stock.set_allowances(length_in=5.0, width_in=5.0)
        try:
            cls.live = build.Live()
        finally:
            stock.set_allowances()
        cls.html = build.build_html(cls.live)

    def test_as_shipped(self):
        from partestimator.machining.geometry import shop

        s = self.live.mill["res"]["stock"]
        self.assertEqual((s.width_in, s.length_in), (5.0, 7.0))     # 4 + 1, 6 + 1
        self.assertEqual(self.live.profile.values, shop.load_profile().values)
        self.assertIn("As shipped.", self.html)
        self.assertTrue((ROOT / "PartEstimator_System_Spec.pdf").is_file(),
                        "the shipped PDF is missing: run tools/system_spec/build.py")

    def test_help_menu_opens_it(self):
        from unittest import mock

        from PySide6.QtWidgets import QMessageBox

        from partestimator import app as app_mod

        with mock.patch("PySide6.QtGui.QDesktopServices.openUrl", return_value=True) as url:
            app_mod.UnifiedWindow.open_spec(mock.Mock())
        self.assertTrue(url.call_args[0][0].toLocalFile().endswith(app_mod.SPEC_FILE))
        with mock.patch("PySide6.QtGui.QDesktopServices.openUrl", return_value=False), \
                mock.patch.object(QMessageBox, "information") as info:
            app_mod.UnifiedWindow.open_spec(mock.Mock())
        info.assert_called_once()

    def test_the_document(self):
        h = self.html
        for heading in ("Executive summary", "Cycle time: milling", "Cycle time: turning",
                        "Worked example", "Tabbed fixturing", "Sheet metal",
                        "Appendix A. Shop profile"):
            self.assertIn(heading, h)
        # The worked examples are the estimator's own numbers.
        est = self.live.mill["est"]
        self.assertIn(f"{est.door_to_door_minutes:,.2f} min", h)
        self.assertEqual(self.live.lathe["removal"], "lathe")
        r = self.live.mill_rates()
        self.assertAlmostEqual(r["mrr_open"], min(r["tool"], r["power"]) * r["duty"])
        self.assertNotIn("&lt;b&gt;", h)                  # markup not escaped twice

    def test_helpers(self):
        b = self.build
        self.assertEqual(b.num(2.0), "2")
        self.assertEqual(b.num(2.5), "2.50")
        long = "Fraction of open roughing time the tool is actually at full depth"
        self.assertEqual(b.short_note(f"THE BIG ONE. {long}. More words here."),
                         f"THE BIG ONE. {long}.")
        self.assertEqual(b.short_note("Short. Also short."), "Short. Also short.")
        self.assertEqual(b.short_note(""), "")
        self.assertEqual(b.stock_text(None), "")

    def test_renders_a_pdf(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        out = tmp / "spec.pdf"
        self.build.render(self.html, out)
        data = out.read_bytes()
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertGreater(len(data), 50_000)


if __name__ == "__main__":
    unittest.main()
