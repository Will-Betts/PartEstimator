"""ui_common.make_copyable: a block of table cells copied out as the range a
spreadsheet pastes. Needs Qt."""
from __future__ import annotations

import os
import unittest

if os.name != "nt" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QEvent, QItemSelection, QItemSelectionModel, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication, QComboBox, QTableWidget, QTableWidgetItem

    HAVE_QT = True
except Exception:  # noqa: BLE001
    HAVE_QT = False


@unittest.skipUnless(HAVE_QT, "needs Qt")
class TestTableCopy(unittest.TestCase):
    def setUp(self):
        from partestimator import ui_common

        self.app = QApplication.instance() or QApplication([])
        self.ui = ui_common
        t = QTableWidget(4, 4)
        t.setHorizontalHeaderLabels(["Use", "Name", "Kind", "Minutes"])
        for r in range(4):
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            use.setCheckState(Qt.Checked if r % 2 == 0 else Qt.Unchecked)
            t.setItem(r, 0, use)
            t.setItem(r, 1, QTableWidgetItem(f"part\t{r}\n"))
            combo = QComboBox()
            combo.addItems(["mill", "lathe"])
            combo.setCurrentIndex(r % 2)
            t.setCellWidget(r, 2, combo)
            t.setItem(r, 3, QTableWidgetItem(f"{10 * (r + 1):,.1f}"))
        self.t = ui_common.make_copyable(t)
        self.addCleanup(t.deleteLater)

    def select(self, *blocks):
        m = self.t.model()
        sel = QItemSelection()
        for r0, c0, r1, c1 in blocks:
            sel.select(m.index(r0, c0), m.index(r1, c1))
        self.t.selectionModel().select(sel, QItemSelectionModel.ClearAndSelect)

    def test_a_block(self):
        self.select((0, 0, 1, 3))
        self.assertEqual(self.ui.selection_tsv(self.t),
                         "yes\tpart 0\tmill\t10.0\nno\tpart 1\tlathe\t20.0")

    def test_headers_gaps_and_hidden_columns(self):
        self.select((0, 1, 0, 1), (2, 3, 2, 3))
        self.assertEqual(self.ui.selection_tsv(self.t, headers=True),
                         "Name\tKind\tMinutes\npart 0\t\t\n\t\t\n\t\t30.0")
        self.t.setColumnHidden(2, True)
        self.assertEqual(self.ui.selection_tsv(self.t).split("\n")[0], "part 0\t")

    def test_ctrl_c_copies_the_whole_selection(self):
        self.select((0, 3, 3, 3))
        QApplication.sendEvent(self.t, QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.ControlModifier))
        self.assertEqual(QApplication.clipboard().text(), "10.0\n20.0\n30.0\n40.0")

    def test_nothing_selected(self):
        self.t.clearSelection()
        self.assertEqual(self.ui.selection_tsv(self.t), "")
        QApplication.clipboard().setText("kept")
        self.ui.copy_selection(self.t)
        self.assertEqual(QApplication.clipboard().text(), "kept")


if __name__ == "__main__":
    unittest.main()
