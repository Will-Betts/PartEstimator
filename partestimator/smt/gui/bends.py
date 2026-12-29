"""The Bends tab: which tool forms each bend, and the in-house tooling library.

Every bend's ACTUAL radius is chosen here (see `smt.tooling`). The Tool column
lists the library tools that fall within the auto-pick tolerance of the CAD
radius first, then every other tool -- picking one outside the range is allowed,
it is simply not done automatically -- then "Manual radius", which unlocks the
Actual R cell for a radius typed in by hand, and "CAD radius" to go back to the
model.

A change emits `bendChanged`; the window recomputes the flat from it, the same
fast path the K-factor slider takes.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import tooling
from ..tooling import Tool

#: Combo item data for the two choices that are not library tools.
CAD = "__cad__"
MANUAL = "__manual__"

COLUMNS = ("#", "Angle", "CAD R", "Tool", "Actual R", "Dir", "Length", "K",
           "Allowance", "V-die")
COL_TOOL, COL_ACTUAL = 3, 4


class BendTable(QTableWidget):
    """The bends, with the tool and actual radius of each editable."""

    bendChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(0, len(COLUMNS), parent)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setSelectionMode(QTableWidget.SingleSelection)
        self.setAlternatingRowColors(True)
        self.setHorizontalHeaderLabels(COLUMNS)
        self.horizontalHeader().setStretchLastSection(True)
        self._bend_ids: list[int] = []
        self._library: list[Tool] = []

    # -- filling ----------------------------------------------------------

    def show_part(self, part, opts, unit) -> None:
        from ..materials import get_material
        from ..report import bend_table

        mat = get_material(opts.material)
        rows = bend_table(part, opts)
        bends = sorted(part.bends.values(), key=lambda b: b.id)
        conv, dp = unit.from_mm, unit.decimals

        self._library = list(opts.tooling)
        selected = self.selected_bend()
        self.clearContents()
        self.setRowCount(len(bends))
        self._bend_ids = [b.id for b in bends]

        for r, (b, row) in enumerate(zip(bends, rows)):
            cells = {
                0: str(row.n),
                1: f"{row.angle_deg:.1f} deg",
                2: f"{conv(b.r_inner):.{dp}f}",
                5: str(row.direction).lower(),
                6: f"{conv(row.length):.{dp}f}",
                7: f"{row.k_factor:.3f}",
                8: f"{conv(row.bend_allowance):.{dp}f}",
                9: f"{conv(row.v_die):.{dp}f}",
            }
            for c, text in cells.items():
                item = QTableWidgetItem(text)
                if c == 2 and b.radius_matched is False and b.tool is None \
                        and b.r_manual is None:
                    item.setForeground(Qt.darkRed)
                    item.setToolTip(
                        "No in-house tool within "
                        f"{unit.length(opts.radius_match_tol)} of this radius.")
                self.setItem(r, c, item)
            self.setCellWidget(r, COL_TOOL, self._tool_combo(b, mat, opts, unit))
            self.setCellWidget(r, COL_ACTUAL, self._radius_spin(b, unit))

        self.resizeColumnsToContents()
        self.horizontalHeader().setSectionResizeMode(len(COLUMNS) - 1,
                                                     QHeaderView.Stretch)
        if selected is not None:
            self.select_bend(selected)

    def _tool_combo(self, bend, mat, opts, unit) -> QComboBox:
        combo = QComboBox()
        combo.addItem(f"CAD radius ({unit.length(bend.r_inner, False)})", CAD)
        ranked = tooling.ranked(bend.r_inner, opts.tooling, mat, opts.method,
                                opts.radius_match_tol)
        in_range = [row for row in ranked if row[3]]
        out_range = [row for row in ranked if not row[3]]
        for t, r, _d, _ok in in_range:
            combo.addItem(f"{t.name}  R{unit.length(r, False)}", t.name)
        if out_range:
            combo.insertSeparator(combo.count())
            for t, r, _d, _ok in out_range:
                combo.addItem(f"{t.name}  R{unit.length(r, False)}  (out of range)",
                              t.name)
        combo.insertSeparator(combo.count())
        combo.addItem("Manual radius", MANUAL)

        if bend.tool is not None:
            key = bend.tool.name
        elif bend.r_manual is not None:
            key = MANUAL
        else:
            key = CAD
        combo.setCurrentIndex(max(0, combo.findData(key)))
        combo.setToolTip(
            "The punch and die this bend is formed with. Tools whose radius is "
            "within the match tolerance of the CAD radius are listed first; "
            "any tool can be chosen.")
        combo.currentIndexChanged.connect(
            lambda _i, b=bend, c=combo: self._tool_chosen(b, c))
        return combo

    def _radius_spin(self, bend, unit) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(unit.decimals)
        inch = unit.name == "in"
        spin.setRange(0.001 if inch else 0.01, 10.0 if inch else 250.0)
        spin.setSingleStep(0.005 if inch else 0.1)
        spin.setValue(unit.from_mm(bend.r_actual_or_cad))
        manual = bend.r_manual is not None
        spin.setEnabled(manual)
        spin.setToolTip("The inside radius this bend is developed at. Choose "
                        "'Manual radius' in the Tool column to type one in.")
        spin.setKeyboardTracking(False)
        spin.editingFinished.connect(
            lambda b=bend, s=spin, u=unit: self._radius_entered(b, s, u))
        return spin

    # -- edits ------------------------------------------------------------

    def _tool_chosen(self, bend, combo: QComboBox) -> None:
        key = combo.currentData()
        if key == CAD:
            tooling.set_tool(bend, None)
        elif key == MANUAL:
            # Start from the radius it is at now; the cell unlocks for editing.
            tooling.set_manual(bend, bend.r_actual_or_cad)
        else:
            tool = next((t for t in self._library if t.name == key), None)
            if tool is None:
                return
            tooling.set_tool(bend, tool)
        self.select_bend(bend.id)
        self._changed()

    def _radius_entered(self, bend, spin: QDoubleSpinBox, unit) -> None:
        if bend.r_manual is None:
            return
        mm = unit.to_mm(spin.value())
        if abs(mm - bend.r_manual) < 1e-9:
            return
        tooling.set_manual(bend, mm)
        self._changed()

    def _changed(self) -> None:
        # Deferred: the window rebuilds this table in response, and that
        # deletes the very combo or spin box whose signal is still running.
        QTimer.singleShot(0, self.bendChanged.emit)

    # -- selection --------------------------------------------------------

    def select_bend(self, bend_id: int) -> None:
        if bend_id in self._bend_ids:
            row = self._bend_ids.index(bend_id)
            self.selectRow(row)
            self.scrollToItem(self.item(row, 0))

    def selected_bend(self) -> int | None:
        rows = self.selectionModel().selectedRows() if self.selectionModel() else []
        if rows and rows[0].row() < len(self._bend_ids):
            return self._bend_ids[rows[0].row()]
        return None


class BendsPage(QWidget):
    """The Bends tab: the table, and the buttons for the library."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        row = QHBoxLayout()
        self.btn_tooling = QPushButton("Tooling...")
        self.btn_tooling.setToolTip("Edit the in-house punch and die library "
                                    "(data/tooling.csv).")
        self.btn_rematch = QPushButton("Re-match")
        self.btn_rematch.setToolTip(
            "Put every bend back on the closest in-house tool within the match "
            "tolerance, discarding the choices made here.")
        self.summary = QLabel("")
        self.summary.setStyleSheet("color:#555;")
        row.addWidget(self.btn_tooling)
        row.addWidget(self.btn_rematch)
        row.addWidget(self.summary, 1)
        lay.addLayout(row)
        self.table = BendTable()
        lay.addWidget(self.table, 1)


# ---------------------------------------------------------------------------
# the library editor
# ---------------------------------------------------------------------------


class ToolingDialog(QDialog):
    """Add, edit and delete the punch/die sets in tooling.csv."""

    HEAD = ("Name", "Punch radius", "V-opening", "Units", "Notes")

    def __init__(self, tools: list[Tool], path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("In-house tooling")
        self.resize(720, 420)
        self.path = path
        self.tools: list[Tool] = list(tools)

        lay = QVBoxLayout(self)
        note = QLabel(
            "One row per punch and die set. The radius each forms is worked out "
            "from these: air bending gives the larger of the punch radius and "
            "the material's natural radius for the V-opening; bottoming and "
            "coining give the punch radius.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555;")
        lay.addWidget(note)

        self.table = QTableWidget(0, len(self.HEAD))
        self.table.setHorizontalHeaderLabels(self.HEAD)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        for t in self.tools:
            self._add_row(t)
        lay.addWidget(self.table, 1)

        row = QHBoxLayout()
        add = QPushButton("Add")
        add.clicked.connect(lambda: self._add_row(None))
        delete = QPushButton("Delete")
        delete.clicked.connect(self._delete_row)
        row.addWidget(add)
        row.addWidget(delete)
        row.addStretch(1)
        row.addWidget(QLabel(f"Saved to {path}"))
        lay.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _add_row(self, tool: Tool | None) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        units = tool.units if tool else "in"
        conv = (lambda mm: mm / tooling.MM_PER_IN) if units == "in" else (lambda mm: mm)
        values = (
            tool.name if tool else "",
            f"{conv(tool.punch_radius):.6g}" if tool else "",
            f"{conv(tool.v_opening):.6g}" if tool else "",
            None,
            tool.notes if tool else "",
        )
        for c, v in enumerate(values):
            if c == 3:
                combo = QComboBox()
                combo.addItems(["in", "mm"])
                combo.setCurrentText(units)
                self.table.setCellWidget(r, c, combo)
            else:
                self.table.setItem(r, c, QTableWidgetItem(v))
        if tool is None:
            self.table.setCurrentCell(r, 0)
            self.table.editItem(self.table.item(r, 0))

    def _delete_row(self) -> None:
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def _records(self) -> list[dict]:
        out = []
        for r in range(self.table.rowCount()):
            def text(c):
                item = self.table.item(r, c)
                return item.text().strip() if item else ""
            rec = {
                "name": text(0),
                "punch_radius": text(1),
                "v_opening": text(2),
                "units": self.table.cellWidget(r, 3).currentText(),
                "notes": text(4),
            }
            if not any(rec[k] for k in ("name", "punch_radius", "v_opening", "notes")):
                continue                     # an empty row added and never used
            out.append(rec)
        return out

    def parsed(self) -> tuple[list[Tool], list[str]]:
        tools, problems, seen = [], [], set()
        for i, rec in enumerate(self._records(), start=1):
            try:
                t = tooling.parse_row(rec, i)
            except tooling.ToolingError as exc:
                problems.append(str(exc).replace("line", "row", 1))
                continue
            if t.name in seen:
                problems.append(f"row {i}: duplicate name {t.name!r}")
                continue
            seen.add(t.name)
            tools.append(t)
        return tools, problems

    def _save(self) -> None:
        tools, problems = self.parsed()
        if problems:
            QMessageBox.warning(self, "Tooling", "Fix these rows first:\n\n"
                                + "\n".join(problems))
            return
        try:
            tooling.save_tools(tools, self.path)
        except OSError as exc:
            QMessageBox.warning(self, "Tooling", f"Could not save: {exc}")
            return
        self.tools = tools
        self.accept()
