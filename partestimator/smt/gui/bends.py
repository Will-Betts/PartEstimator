"""The Bends tab: which punch and die form each bend, and the tooling library.

Every bend's ACTUAL radius is chosen here (see `smt.tooling`). The Tooling
column lists the punch/die pairs that suit the bend -- those whose radius is
within the match tolerance of the CAD radius first, then the rest that suit
it -- and then:

    Other punch/die...   any punch with any die, suitable or not, with the
                         reasons shown; an unsuitable choice is also warned
    Manual radius        unlocks the Actual R cell for a radius typed in
    CAD radius           back to the model

A change emits `bendChanged`; the window recomputes the flat from it, the same
fast path the K-factor slider takes.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import tooling
from ..tooling import Library, Rules, ToolPair

#: Combo item data for the choices that are not a library pair.
CAD = "__cad__"
MANUAL = "__manual__"
OTHER = "__other__"

COLUMNS = ("#", "Angle", "CAD R", "Tooling", "Actual R", "Dir", "Length", "K",
           "Allowance", "V-die", "Setup", "Step", "Back gauge")
COL_STEP, COL_GAUGE = 11, 12
COL_TOOL, COL_ACTUAL = 3, 4


def _context(opts, part=None):
    from ..materials import get_material

    return get_material(opts.material), opts.method, Rules.from_opts(opts, part)


class BendTable(QTableWidget):
    """The bends, with the tooling and actual radius of each editable."""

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
        # Step and Back gauge are read first at the brake: shown next to #.
        head = self.horizontalHeader()
        head.moveSection(head.visualIndex(COL_STEP), 1)
        head.moveSection(head.visualIndex(COL_GAUGE), 2)
        self._bend_ids: list[int] = []
        self._part = None
        self._opts = None
        self._unit = None

    # -- filling ----------------------------------------------------------

    def show_part(self, part, opts, unit, findings=(), sequence=None) -> None:
        """Fill the table. A bend a finding is about gets the warning sign
        in its # cell and its row tinted (red for an error, amber for a
        caution), with the findings as the tooltip. With a `sequence`, each
        bend's step, the handling before it and its back gauge setting."""
        from ..checks import ERROR, by_bend
        from ..drawing import setup_letters
        from ..report import bend_table
        from .findings import severity_tint

        self._part, self._opts, self._unit = part, opts, unit
        mat, method, rules = _context(opts)
        lib = opts.tooling or Library()
        rows = bend_table(part, opts)
        bends = sorted(part.bends.values(), key=lambda b: b.id)
        conv, dp = unit.from_mm, unit.decimals

        selected = self.selected_bend()
        self.clearContents()
        self.setRowCount(len(bends))
        self._bend_ids = [b.id for b in bends]

        flagged = by_bend(findings)
        letters = setup_letters(part)
        for r, (b, row) in enumerate(zip(bends, rows)):
            mine = flagged.get(b.id, [])
            sev = None
            if mine:
                sev = ERROR if any(f.severity == ERROR for f in mine) else "caution"
            cells = {
                0: (("⛔ " if sev == ERROR else "⚠ ") if sev else "") + str(row.n),
                10: letters.get(b.id, ""),
                1: f"{row.angle_deg:.1f} deg",
                2: f"{conv(b.r_inner):.{dp}f}",
                5: str(row.direction).lower(),
                6: f"{conv(row.length):.{dp}f}",
                7: f"{row.k_factor:.3f}",
                8: f"{conv(row.bend_allowance):.{dp}f}",
                9: f"{conv(row.v_die):.{dp}f}",
            }
            st = sequence.step_of(b.id) if sequence is not None else None
            if st is not None:
                how = st.handling_text()
                cells[COL_STEP] = f"{st.number}" + (f"  ({how})" if how else "")
                cells[COL_GAUGE] = (f"{conv(st.gauge):.{dp}f}"
                                    if st.gauge is not None else "")
            for c, text in cells.items():
                item = QTableWidgetItem(text)
                if c == 2 and b.radius_matched is False and b.tool is None \
                        and b.r_manual is None:
                    item.setForeground(Qt.darkRed)
                    item.setToolTip(
                        "No suitable punch and die within "
                        f"{unit.length(opts.radius_match_tol)} of this radius.")
                if sev is not None:
                    item.setBackground(QColor(severity_tint(sev)))
                    if c == 0:
                        item.setToolTip("\n\n".join(
                            ("ERROR: " if f.severity == ERROR else "CAUTION: ") + f.text
                            for f in mine))
                if c == COL_STEP:
                    item.setToolTip(
                        "The order the bends are made in. 'flip over': turn the "
                        "part over first; 'turn round': turn it end for end or "
                        "round 90°.")
                elif c == COL_GAUGE:
                    item.setToolTip("Back gauge: from the die's center line to "
                                    "the edge of the part on the fingers.")
                self.setItem(r, c, item)
            cands = tooling.candidates(b, lib, part, mat, method, rules)
            recs = []
            if not any(c.pickable and c.in_range for c in cands):
                from ..recommend import recommend

                recs = recommend(b, lib, part, mat, method, rules,
                                 "in" if unit.name == "in" else "mm")
            self.setCellWidget(r, COL_TOOL, self._tool_combo(b, cands, unit, recs))
            self.setCellWidget(r, COL_ACTUAL, self._radius_spin(b, unit))

        self.resizeColumnsToContents()
        head = self.horizontalHeader()
        head.setSectionResizeMode(head.logicalIndex(len(COLUMNS) - 1),
                                  QHeaderView.Stretch)
        if selected is not None:
            self.select_bend(selected)

    def _tool_combo(self, bend, cands, unit, recs=()) -> QComboBox:
        combo = QComboBox()
        combo._pairs = {}                    # item data -> ToolPair
        combo.addItem(f"CAD radius ({unit.length(bend.r_inner, False)})", CAD)

        def add(c, suffix=""):
            why = []
            if any("sharp bend" in x for x in c.cautions):
                why.append("sharp tip")
            if any("acute" in x for x in c.cautions):
                why.append("acute")
            if why and not suffix:
                suffix = f"  ({', '.join(why)})"
            combo.addItem(f"{c.pair.name}  R{unit.length(c.radius, False)}{suffix}",
                          c.pair.name)
            combo._pairs[c.pair.name] = c.pair
            if c.cautions:
                combo.setItemData(combo.count() - 1, "Not auto-picked: "
                                  + "; ".join(c.cautions) + ".", Qt.ToolTipRole)

        suit = [c for c in cands if c.ok]
        for c in (c for c in suit if c.in_range):
            add(c)
        rest = [c for c in suit if not c.in_range]
        if rest:
            combo.insertSeparator(combo.count())
            for c in rest:
                add(c, "  (out of range)")
        # Tooling to buy or make, when nothing in the library suits.
        if recs:
            combo.insertSeparator(combo.count())
            for rec in recs:
                combo.addItem(f"Recommended: {rec.text(unit)}", rec.pair.name)
                combo._pairs[rec.pair.name] = rec.pair
                combo.setItemData(combo.count() - 1,
                                  "Not in the library: buy or make "
                                  + " and ".join(t.name for t in rec.new_tools)
                                  + ". Choosing it shows the flat with it.",
                                  Qt.ToolTipRole)
        # A pair chosen through "Other..." that does not suit: still shown.
        if bend.tool is not None and bend.tool.name not in combo._pairs:
            combo.insertSeparator(combo.count())
            bad = next((c for c in cands if c.pair.name == bend.tool.name), None)
            new = [t for t in (bend.tool.punch, bend.tool.die) if t.recommended]
            if bad is not None:
                add(bad, "  (does not suit)")
            elif new:
                from ..recommend import describe

                combo.addItem("Recommended (chosen): "
                              + " and ".join(describe(t) for t in new)
                              + f"  R{unit.length(bend.r_actual_or_cad, False)}",
                              bend.tool.name)
                combo._pairs[bend.tool.name] = bend.tool
            else:
                combo.addItem(bend.tool.name, bend.tool.name)
                combo._pairs[bend.tool.name] = bend.tool
        combo.insertSeparator(combo.count())
        combo.addItem("Other punch/die...", OTHER)
        combo.addItem("Manual radius", MANUAL)

        if bend.tool is not None:
            key = bend.tool.name
        elif bend.r_manual is not None:
            key = MANUAL
        else:
            key = CAD
        combo.setCurrentIndex(max(0, combo.findData(key)))
        combo._current = combo.currentIndex()
        combo.setToolTip(
            "The punch and die this bend is formed with. Pairs that suit the bend "
            "and land within the match tolerance of the CAD radius come first. "
            "When none does, 'Recommended' entries are tooling to buy or make -- "
            "the mate for a tool you have where one works. 'Other punch/die...' "
            "allows any combination.")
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
        spin.setEnabled(bend.r_manual is not None)
        spin.setToolTip("The inside radius this bend is developed at. Choose "
                        "'Manual radius' in the Tooling column to type one in.")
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
        elif key == OTHER:
            pair = self.choose_other(bend)
            if pair is None:
                combo.blockSignals(True)
                combo.setCurrentIndex(combo._current)
                combo.blockSignals(False)
                return
            tooling.set_tool(bend, pair)
        else:
            pair = combo._pairs.get(key)
            if pair is None:
                return
            tooling.set_tool(bend, pair)
        self.select_bend(bend.id)
        self._changed()

    def choose_other(self, bend) -> ToolPair | None:
        """The any-punch-any-die picker."""
        lib = self._opts.tooling or Library()
        if not lib:
            QMessageBox.information(
                self, "Tooling", "Add punches and dies with Tooling... first.")
            return None
        dlg = PairDialog(bend, lib, self._part, self._opts, self._unit, self)
        return dlg.pair() if dlg.exec() == QDialog.Accepted else None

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


class PairDialog(QDialog):
    """Any punch with any die for one bend, with what is wrong with it."""

    def __init__(self, bend, lib: Library, part, opts, unit, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Other punch and die")
        self.bend, self.lib, self.part, self.unit = bend, lib, part, unit
        self.mat, self.method, self.rules = _context(opts)

        form = QFormLayout(self)
        form.addRow(QLabel(
            f"Bend at {bend.angle_deg:.1f} deg, CAD radius "
            f"{unit.length(bend.r_inner)}, t {unit.length(bend.thickness)}"))
        self.punch = QComboBox()
        for p in lib.punches:
            self.punch.addItem(p.name)
        self.die = QComboBox()
        for d in lib.dies:
            self.die.addItem(d.name)
        if bend.tool is not None:
            self.punch.setCurrentText(bend.tool.punch.name)
            self.die.setCurrentText(bend.tool.die.name)
        form.addRow("Punch", self.punch)
        form.addRow("Die", self.die)
        self.result = QLabel()
        self.result.setWordWrap(True)
        form.addRow(self.result)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.punch.currentIndexChanged.connect(self._update)
        self.die.currentIndexChanged.connect(self._update)
        self._update()

    def pair(self) -> ToolPair | None:
        p = self.lib.punch(self.punch.currentText())
        d = self.lib.die(self.die.currentText())
        return ToolPair(p, d) if p and d else None

    def _update(self) -> None:
        pair = self.pair()
        if pair is None:
            self.result.setText("")
            return
        r = pair.radius(self.mat, self.method)
        why = tooling.pair_problems(self.bend, pair, self.part, self.mat, self.rules)
        diff = abs(r - self.bend.r_inner)
        lines = [f"Forms R{self.unit.length(r, False)} "
                 f"({'within' if diff <= self.rules.tol_mm + 1e-9 else 'outside'} "
                 f"the match tolerance)."]
        if why:
            lines.append("<span style='color:#a00'>Does not suit this bend: "
                         + "; ".join(why) + ".</span>")
        else:
            lines.append("Suits this bend.")
        self.result.setText("<br>".join(lines))


class BestChoiceDialog(QDialog):
    """The ideal punch and die for every bend (recommend.best_choice): the
    standard sizes the auto-pick's own rules like best, whether you have them
    or not, and the library pair that matches where there is one."""

    HEAD = ("Bend", "Angle", "CAD R", "Ideal punch", "Ideal die", "Forms R", "V / t",
            "Force", "In the library")

    def __init__(self, part, opts, unit, parent=None):
        super().__init__(parent)
        from ..drawing import bend_numbers
        from ..recommend import best_choice, describe

        self.setWindowTitle("Best choice of punch and die")
        self.resize(900, 420)
        self.part = part
        mat, method, rules = _context(opts, part)
        lib = opts.tooling or Library()
        units = "in" if unit.name == "in" else "mm"
        nums = bend_numbers(part)
        self.choices = []
        lay = QVBoxLayout(self)
        how = {"die": "the die sets the radius", "punch": "the punch sets the radius",
               }.get(rules.radius_from, "die or punch, the tip close to the die's "
                                        "natural radius")
        lay.addWidget(QLabel(
            "The ideal tooling for each bend from standard sizes -- closest radius, "
            f"then load and flange margin, then tip and angle fit ({how}) -- "
            "with the library pair that matches it."))
        self.table = QTableWidget(0, len(self.HEAD))
        self.table.setHorizontalHeaderLabels(self.HEAD)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        lay.addWidget(self.table, 1)
        for b in sorted(part.bends.values(), key=lambda x: nums.get(x.id, x.id)):
            bc = best_choice(b, lib, part, mat, method, rules, units)
            r = self.table.rowCount()
            self.table.insertRow(r)
            cells = [str(nums.get(b.id, b.id)), f"{b.angle_deg:.1f}°",
                     unit.drawing_length(b.r_inner)]
            if bc is None:
                cells += ["nothing standard forms it within the tolerance",
                          "", "", "", "", ""]
            else:
                self.choices.append((b, bc))
                cells += [describe(bc.pair.punch), describe(bc.pair.die),
                          unit.drawing_length(bc.radius),
                          f"{bc.pair.v_opening / b.thickness:.1f}",
                          f"{bc.force_n / unit.newtons_per_force_unit:.1f} "
                          f"{unit.force_label}",
                          bc.library.name if bc.library is not None else "no -- buy or make"]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c == 8 and bc is not None and bc.library is None:
                    item.setForeground(QColor("#a05a00"))
                self.table.setItem(r, c, item)
        buttons = QDialogButtonBox()
        self.btn_have = buttons.addButton("Use those in the library",
                                          QDialogButtonBox.AcceptRole)
        self.btn_all = buttons.addButton("Use all", QDialogButtonBox.AcceptRole)
        self.btn_all.setToolTip("Bends whose ideal tooling is not in the library get it "
                                "as recommended tooling, flagged to buy or make.")
        buttons.addButton(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        self.btn_have.clicked.connect(lambda: self._apply(False))
        self.btn_all.clicked.connect(lambda: self._apply(True))
        lay.addWidget(buttons)
        self.applied = 0

    def _apply(self, all_of_them: bool) -> None:
        n = 0
        for b, bc in self.choices:
            if bc.library is not None or all_of_them:
                tooling.set_tool(b, bc.use)
                n += 1
        self.applied = n
        self.accept()


class BendsPage(QWidget):
    """The Bends tab: the table, and the buttons for the library."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        row = QHBoxLayout()
        self.btn_tooling = QPushButton("Tooling...")
        self.btn_tooling.setToolTip("Edit the in-house punches and dies "
                                    "(punches.csv and dies.csv in the shop folder).")
        self.btn_rematch = QPushButton("Re-match")
        self.btn_rematch.setToolTip(
            "Put every bend back on its best punch and die within the match "
            "tolerance, discarding the choices made here.")
        self.btn_best = QPushButton("Best choice...")
        self.btn_best.setToolTip(
            "The ideal punch and die for every bend, from standard sizes, and the "
            "library pair that matches each.")
        self.summary = QLabel("")
        self.summary.setStyleSheet("color:#555;")
        row.addWidget(self.btn_tooling)
        row.addWidget(self.btn_rematch)
        row.addWidget(self.btn_best)
        row.addWidget(self.summary, 1)
        lay.addLayout(row)

        seq = QHBoxLayout()
        self.btn_up = QPushButton("Move up")
        self.btn_up.setToolTip("Make the selected bend one step earlier.")
        self.btn_down = QPushButton("Move down")
        self.btn_down.setToolTip("Make the selected bend one step later.")
        self.btn_reseq = QPushButton("Re-sequence")
        self.btn_reseq.setToolTip(
            "Work out the bend order again, discarding the order set here.")
        self.seq_summary = QLabel("")
        self.seq_summary.setWordWrap(True)
        self.seq_summary.setStyleSheet("color:#555;")
        for w in (self.btn_up, self.btn_down, self.btn_reseq):
            seq.addWidget(w)
        seq.addWidget(self.seq_summary, 1)
        lay.addLayout(seq)
        self.table = BendTable()
        lay.addWidget(self.table, 1)


# ---------------------------------------------------------------------------
# the library editor
# ---------------------------------------------------------------------------


class _LibTable(QTableWidget):
    """One editable list: punches or dies."""

    def __init__(self, head, size_key, parse, items, extra=(), parent=None):
        """`extra`: the optional columns after Notes, as (key, label, kind)
        with kind "len" (a length in the row's units), "style" or
        "sections" (the pieces on the rack, tooling.parse_sections)."""
        self.extra = tuple(extra)
        head = tuple(head) + tuple(lbl for _k, lbl, _kind in self.extra)
        super().__init__(0, len(head), parent)
        self.head, self.size_key, self.parse = head, size_key, parse
        self.setHorizontalHeaderLabels(head)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setStretchLastSection(True)
        for item in items:
            self.add_row(item)

    def add_row(self, item=None) -> None:
        from ..tooling import _from_mm, _rating_from

        r = self.rowCount()
        self.insertRow(r)
        units = item.units if item else "in"
        size = None
        if item is not None:
            size = getattr(item, "tip_radius", None)
            if size is None:
                size = item.v_opening
        values = (
            item.name if item else "",
            f"{_from_mm(size, units):.6g}" if item else "",
            f"{item.angle:g}" if item else "",
            (f"{_rating_from(item.max_load, units):.6g}"
             if item and item.max_load is not None else ""),
            None,
            item.notes if item else "",
        )
        for c, v in enumerate(values):
            if c == 4:
                combo = QComboBox()
                combo.addItems(["in", "mm"])
                combo.setCurrentText(units)
                self.setCellWidget(r, c, combo)
            else:
                self.setItem(r, c, QTableWidgetItem(v))
        for i, (key, _lbl, kind) in enumerate(self.extra):
            c = len(values) + i
            v = getattr(item, key, None) if item is not None else None
            if kind == "style":
                combo = QComboBox()
                combo.addItems(list(tooling.PUNCH_STYLES))
                combo.setCurrentText(v or "straight")
                self.setCellWidget(r, c, combo)
            elif kind == "sections":
                self.setItem(r, c, QTableWidgetItem(tooling.format_sections(v, units)))
            else:
                self.setItem(r, c, QTableWidgetItem(
                    "" if v is None else f"{_from_mm(v, units):.6g}"))
        if item is None:
            self.setCurrentCell(r, 0)
            self.editItem(self.item(r, 0))

    def delete_row(self) -> None:
        r = self.currentRow()
        if r >= 0:
            self.removeRow(r)

    def parsed(self, kind: str) -> tuple[list, list[str]]:
        items, problems, seen = [], [], set()
        keys = ("name", self.size_key, "angle", "max_tons_per_ft", "units", "notes")
        n = 0
        for r in range(self.rowCount()):
            def text(c):
                it = self.item(r, c)
                return it.text().strip() if it else ""
            rec = {k: text(c) for c, k in enumerate(keys) if c != 4}
            rec["units"] = self.cellWidget(r, 4).currentText()
            if not any(v for k, v in rec.items() if k != "units"):
                continue                     # an empty row added and never used
            for i, (key, _lbl, kind) in enumerate(self.extra):
                c = len(keys) + i
                rec[key] = (self.cellWidget(r, c).currentText() if kind == "style"
                            else text(c))
            n += 1
            try:
                item = self.parse(rec, n)
            except tooling.ToolingError as exc:
                problems.append(str(exc).replace("line", "row", 1))
                continue
            if item.name in seen:
                problems.append(f"{kind} row {n}: duplicate name {item.name!r}")
                continue
            seen.add(item.name)
            items.append(item)
        return items, problems


class ToolingDialog(QDialog):
    """Add, edit and delete punches and dies."""

    def __init__(self, lib: Library, folder, parent=None):
        super().__init__(parent)
        self.setWindowTitle("In-house tooling")
        self.resize(1280, 460)
        self.folder = folder
        self.lib = lib

        lay = QVBoxLayout(self)
        note = QLabel(
            "Punches and dies are kept separately; the program pairs them for each "
            "bend. Angle blank = 88°. Max load blank = not checked. Max load is tons "
            "per foot on an inch row, metric tons per meter on a millimeter row. Height, "
            "style, relief and width are the tools' shape for the bend sequence's "
            "collision check; blank = a standard shape. Sections are the pieces you "
            "own, separated by spaces: a length, xN for N of them, L / R for a horn "
            "piece at the operator's left / right end (25x2 30 100L 100R 500); blank "
            "= any length. Horn: how far a horn's nose reaches past its body; blank "
            "= 40 mm.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555;")
        lay.addWidget(note)

        self.tabs = QTabWidget()
        self.punches = _LibTable(
            ("Name", "Tip radius", "Angle", "Max load", "Units", "Notes"),
            "tip_radius", tooling.parse_punch, lib.punches,
            extra=(("height", "Height", "len"), ("style", "Style", "style"),
                   ("relief", "Gooseneck relief", "len"),
                   ("sections", "Sections", "sections"), ("horn", "Horn", "len")))
        self.dies = _LibTable(
            ("Name", "V-opening", "Angle", "Max load", "Units", "Notes"),
            "v_opening", tooling.parse_die, lib.dies,
            extra=(("width", "Width", "len"), ("height", "Height", "len"),
                   ("sections", "Sections", "sections")))
        self.tabs.addTab(self.punches, "Punches")
        self.tabs.addTab(self.dies, "Dies")
        lay.addWidget(self.tabs, 1)

        row = QHBoxLayout()
        add = QPushButton("Add")
        add.clicked.connect(lambda: self._current().add_row(None))
        delete = QPushButton("Delete")
        delete.clicked.connect(lambda: self._current().delete_row())
        row.addWidget(add)
        row.addWidget(delete)
        row.addStretch(1)
        row.addWidget(QLabel(f"Saved in {folder}"))
        lay.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _current(self) -> _LibTable:
        return self.tabs.currentWidget()

    def parsed(self) -> tuple[Library, list[str]]:
        punches, p1 = self.punches.parsed("punch")
        dies, p2 = self.dies.parsed("die")
        return Library(punches, dies), p1 + p2

    def _save(self) -> None:
        lib, problems = self.parsed()
        if problems:
            QMessageBox.warning(self, "Tooling", "Fix these rows first:\n\n"
                                + "\n".join(problems))
            return
        try:
            tooling.save_library(lib, self.folder)
        except OSError as exc:
            QMessageBox.warning(self, "Tooling", f"Could not save: {exc}")
            return
        self.lib = lib
        self.accept()
