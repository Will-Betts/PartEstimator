"""Stock for the flat blank, the same way the machining tab shows it.

SheetStockControls sits in Part Inputs: OD/ST, W and L in inches, opening
on the recommended size, with Snap to recommended and Snap to minimum and
any size typed in. StockPanel is the "Stock Size" box: the size as a
one-row table that copies into Excel as three cells (select it and Ctrl+C,
or Copy row / Copy with header), and the stock's volume and weight.

The recommended sheet is the blank plus the shop's work-holding allowances
on W and L (Settings...), up to the next 1/4 in, at the sheet's own
thickness: geometry.stock.sheet_stock. Stock is in inches whatever the
display unit, as on the machining tab: the allowance rules are imperial.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from partestimator.machining.geometry import stock as st

MM_PER_INCH = 25.4
MM3_PER_IN3 = MM_PER_INCH ** 3


def blank_stock(blank_length_mm: float, blank_width_mm: float, thickness_mm: float,
                basis: str = st.RECOMMENDED) -> st.StockSize:
    """The sheet for a blank of this size (mm in, inches out)."""
    return st.sheet_stock(thickness_mm / MM_PER_INCH, blank_width_mm / MM_PER_INCH,
                          blank_length_mm / MM_PER_INCH, basis=basis)


def _spin(tip: str) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setDecimals(3)
    s.setRange(0.0, 1000.0)
    s.setSingleStep(0.125)
    s.setSuffix(' "')
    s.setToolTip(tip)
    return s


class SheetStockControls(QWidget):
    """OD/ST, W, L of the sheet the blank is cut from, and the snap buttons."""

    stockChanged = Signal(object)          # StockSize

    def __init__(self, parent=None):
        super().__init__(parent)
        self._blank = None                 # (length mm, width mm, thickness mm)
        self._stock: st.StockSize | None = None
        self._updating = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        self.spin_a = _spin("Sheet thickness: the part's own, as bought to gauge.")
        self.spin_b = _spin("Width.")
        self.spin_l = _spin("Length.")
        for col, (text, spin) in enumerate((("OD/ST", self.spin_a), ("W", self.spin_b),
                                            ("L", self.spin_l))):
            lbl = QLabel(text)
            lbl.setAlignment(Qt.AlignCenter)
            grid.addWidget(lbl, 0, col)
            grid.addWidget(spin, 1, col)
        lay.addLayout(grid)

        row = QHBoxLayout()
        self.btn_recommended = QPushButton("Snap to recommended")
        self.btn_recommended.setToolTip(
            "The blank plus the work-holding allowance on W and L (Settings...),\n"
            "rounded up to the next 1/4\"; ST is the sheet's own thickness.")
        self.btn_minimum = QPushButton("Snap to minimum")
        self.btn_minimum.setToolTip("The blank itself: no allowance, no rounding.")
        row.addWidget(self.btn_recommended)
        row.addWidget(self.btn_minimum)
        row.addStretch(1)
        lay.addLayout(row)

        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setVisible(False)
        self.lbl_status.setStyleSheet("color: #b45309;")
        lay.addWidget(self.lbl_status)

        self.btn_recommended.clicked.connect(lambda: self.snap(st.RECOMMENDED))
        self.btn_minimum.clicked.connect(lambda: self.snap(st.MINIMUM))
        for s in (self.spin_a, self.spin_b, self.spin_l):
            s.valueChanged.connect(lambda _v: self._on_edited())
        self.setEnabled(False)

    # -- API -----------------------------------------------------------------

    def stock(self) -> st.StockSize | None:
        return self._stock

    def set_blank(self, length_mm: float, width_mm: float, thickness_mm: float,
                  new_part: bool = False) -> None:
        """The blank changed (a new part, or K moved it). A new part opens on
        the recommended sheet; otherwise a size snapped to a rule follows the
        blank, and one typed in is kept."""
        self._blank = (float(length_mm), float(width_mm), float(thickness_mm))
        self.setEnabled(True)
        basis = st.RECOMMENDED if new_part or self._stock is None else self._stock.basis
        if basis in (st.RECOMMENDED, st.MINIMUM):
            self.snap(basis)
        else:
            self._apply(self._stock, reflect=False)

    def clear(self) -> None:
        self._blank = None
        self._stock = None
        self._updating = True
        for s in (self.spin_a, self.spin_b, self.spin_l):
            s.setValue(0.0)
        self._updating = False
        self.lbl_status.setVisible(False)
        self.setEnabled(False)

    def snap(self, basis: str) -> None:
        if self._blank is None:
            return
        self._apply(blank_stock(*self._blank, basis=basis))

    def refresh_allowances(self) -> None:
        """The allowances changed (Settings...): resize a rule-sized sheet."""
        if self._blank is not None and self._stock is not None \
                and self._stock.basis == st.RECOMMENDED:
            self.snap(st.RECOMMENDED)

    # -- internals -------------------------------------------------------------

    def _on_edited(self) -> None:
        if self._updating or self._blank is None:
            return
        typed = st.custom_rectilinear(self.spin_a.value(), self.spin_b.value(),
                                      self.spin_l.value())
        # Typing the recommended or minimum numbers back in reads as that.
        for basis in (st.RECOMMENDED, st.MINIMUM):
            ref = blank_stock(*self._blank, basis=basis)
            if st.same_size(typed, ref):
                typed = ref
                break
        self._apply(typed, reflect=False)

    def _apply(self, stock, reflect: bool = True) -> None:
        if stock is None:
            return
        self._stock = stock
        if reflect:
            self._updating = True
            self.spin_a.setValue(stock.thickness_or_diameter_in)
            self.spin_b.setValue(stock.width_in or 0.0)
            self.spin_l.setValue(stock.length_in)
            self._updating = False
        problems = self.problems()
        self.lbl_status.setText(" ".join(problems))
        self.lbl_status.setVisible(bool(problems))
        self.stockChanged.emit(stock)

    def problems(self) -> list[str]:
        """The sheet does not hold the blank."""
        if self._blank is None or self._stock is None:
            return []
        need = blank_stock(*self._blank, basis=st.MINIMUM)
        s = self._stock
        have = (s.length_in, s.width_in or 0.0)
        want = (need.length_in, need.width_in or 0.0)
        out = []
        if any(h + st.SAME_SIZE_TOL_IN < w for h, w in zip(have, want)):
            out.append(f'{have[1]:.3f}" x {have[0]:.3f}" does not hold the blank '
                       f'({want[1]:.3f}" x {want[0]:.3f}").')
        if abs(s.thickness_or_diameter_in - need.thickness_or_diameter_in) > 0.0015:
            out.append(f'ST {s.thickness_or_diameter_in:.3f}" is not the sheet\'s '
                       f'{need.thickness_or_diameter_in:.3f}".')
        return out


class StockPanel(QGroupBox):
    """The "Stock Size" box: the size to copy out, its volume and weight."""

    def __init__(self, parent=None):
        super().__init__("Stock Size", parent)
        self._stock: st.StockSize | None = None
        layout = QVBoxLayout(self)

        # A real table, so the three values select and paste into Excel as
        # three cells, as on the machining tab.
        self.table = QTableWidget(1, 3)
        self.table.setHorizontalHeaderLabels(["OD/ST", "W", "L"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.ContiguousSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setFixedHeight(self.table.horizontalHeader().height()
                                  + self.table.rowHeight(0) + 4)
        from partestimator.ui_common import make_copyable

        make_copyable(self.table)
        layout.addWidget(self.table)

        row = QHBoxLayout()
        self.btn_copy = QPushButton("Copy row")
        self.btn_copy.setToolTip("Copy OD/ST, W, L to the clipboard as tab-separated text.\n"
                                 "Pastes into Excel as three cells.")
        self.btn_copy.clicked.connect(lambda: self.copy(with_header=False))
        self.btn_copy_hdr = QPushButton("Copy with header")
        self.btn_copy_hdr.setToolTip("Same, with the OD/ST, W, L header line above it.")
        self.btn_copy_hdr.clicked.connect(lambda: self.copy(with_header=True))
        row.addWidget(self.btn_copy)
        row.addWidget(self.btn_copy_hdr)
        row.addStretch(1)
        layout.addLayout(row)

        form = QFormLayout()
        self.lbl_volume = QLabel("—")
        self.lbl_weight = QLabel("—")
        form.addRow("Stock volume:", self.lbl_volume)
        form.addRow("Stock weight:", self.lbl_weight)
        layout.addLayout(form)
        self.show_stock(None)

    def show_stock(self, stock: st.StockSize | None,
                   density_kg_mm3: float | None = None) -> None:
        self._stock = stock
        self.btn_copy.setEnabled(stock is not None)
        self.btn_copy_hdr.setEnabled(stock is not None)
        if stock is None:
            for col in range(3):
                self.table.setItem(0, col, QTableWidgetItem("—"))
            self.table.setToolTip("—")
            self.lbl_volume.setText("—")
            self.lbl_weight.setText("—")
            return
        for col, (_label, value) in enumerate(stock.table_rows()):
            item = QTableWidgetItem(value)
            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(0, col, item)
        if stock.basis == st.MINIMUM:
            tip = "Minimum: the blank itself, no allowance. Chosen in Part Inputs."
        elif stock.basis == st.CUSTOM:
            tip = "Custom size, entered in Part Inputs."
        else:
            a = st.allowances()
            tip = (f'Sheet. ST is the sheet thickness as-is: sheet is bought to gauge '
                   f'and the faces are not machined. W and L: the blank + '
                   f'{a["width_in"]:.2f}" / {a["length_in"]:.2f}", rounded up to the '
                   f'next 1/4".')
        self.table.setToolTip(tip)
        self.lbl_volume.setText(f"{stock.volume_in3:,.3f} in³")
        if density_kg_mm3:
            kg = stock.volume_in3 * MM3_PER_IN3 * density_kg_mm3
            self.lbl_weight.setText(f"{kg:,.3f} kg ({kg / 0.45359237:,.3f} lb)")
        else:
            self.lbl_weight.setText("—")

    def copy(self, with_header: bool = False) -> str:
        if self._stock is None:
            return ""
        text = self._stock.tsv(include_header=with_header)
        QApplication.clipboard().setText(text)
        return text
