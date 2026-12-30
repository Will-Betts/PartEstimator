"""The window. One file in, one blank out.

WHAT THIS VERSION IS TRYING TO BE
---------------------------------
Open a STEP file and the blank is on the screen. That is the whole design.

v6 through v9 grew the other way. Opening a file showed you the folded part and
what had been recognized; you then pressed Flatten, waited again, and switched
views to see the answer. The reasoning was sound -- check the tool understood
the geometry before committing to an unfold -- and in daily use it put two
clicks and a second wait between a file and a number you already knew you
wanted.

So the order is inverted. Opening does the whole job and lands on the FLAT
solid, because the blank is what the tool is for. The folded part is one button
away, which is the right way round: the as-modeled shape is the reference, not
the goal.

Alongside that, eleven always-visible controls became four. Nothing was removed
-- V-die, press capacity, cost, grain, method and blank placement all still work
and still reach the report. They are behind Advanced, closed, out of the way of
the common case.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..config import UnfoldOptions
from ..diag import APP_NAME, LOGGER, name_only
from ..features import Role
from .panels import (
    ActivityLog,
    AdvancedPanel,
    BlankPanel,
    DetailTable,
    SimpleControls,
)
from .bends import BendsPage, ToolingDialog
from .colors import ROLE_COLORS
from .findings import FindingsTable, WarningBanner, build_overlay, face_marks
from .stock import StockPanel
from .view3d_vtk import View3D
from .worker import (
    ExportWorker,
    FlatRebuildWorker,
    MachineFlatWorker,
    OpenWorker,
    run_in_thread,
)

#: The minimum cut radius "Machine flat..." offers first: a 1/8 in end mill.
DEFAULT_CUT_RADIUS_IN = 0.0625



STALL_SECONDS = 30


class MainWindow(QMainWindow):
    #: "Machine flat...": (STEP file written, what was done, material name).
    #: The combined tool opens the file on the Machining tab.
    flatForMachining = Signal(object, str, str)

    def __init__(self, opts: UnfoldOptions | None = None):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} -- Sheet Metal Tool")
        self.resize(1280, 820)
        # No window-level style: the combined tool applies one light theme
        # to both tabs (partestimator/theme.py). SMTv13's dark sheet is gone.

        self.opts = opts or UnfoldOptions()
        self.part = None
        self.flat2d = None
        self.result = None
        self.findings: list = []      # checks.Finding, errors first
        self._sheet_info = None       # the last title block entered
        self._focus = None            # the finding last clicked
        self.sequence = None          # sequence.Sequence for the bends as set
        self._order = None            # bend ids in an order set by hand, or None
        self._seq_key = None          # what self.sequence was worked out for
        self.scenes = {}          # "flat" / "folded" -> (scene, roles)
        self.stem = "part"
        self.current_path: Path | None = None
        self.source_dir: Path | None = None
        self._job = None
        self._table = None
        self._picking = False
        self._new_part = True             # the next refresh opens on recommended stock
        self.cut_radius_in = DEFAULT_CUT_RADIUS_IN
        # Coloring is remembered PER VIEW. The formed part is a reference --
        # you want it to look like the model, plain and quick to read. The flat
        # is where the feature colors earn their keep, because that is where
        # you check a countersink came out on the side you meant.
        self._color_pref = {"folded": False, "flat": True}
        self._current_view = "flat"
        # Bumped by every recompute; a flat redrawn in the background is only
        # adopted if nothing changed while it was being built.
        self._flat_gen = 0
        self._flat_job = None
        self._tooling_problems: list[str] = []

        # BEFORE anything that could touch it. `_set_busy` and `log` both start
        # and stop this timer, and `_build_ui` calls `status`, so creating it
        # after them is an AttributeError on the first line of the constructor
        # that does any real work. Every attribute the constructor's own helpers
        # rely on has to exist before those helpers are called.
        self._stall = QTimer(self)
        self._stall.setInterval(STALL_SECONDS * 1000)
        self._stall.setSingleShot(True)
        self._stall.timeout.connect(self._warn_stalled)

        self._build_ui()
        self.reload_tooling()
        from partestimator.ui_common import guard_wheel

        guard_wheel(self)
        self._set_busy(False)
        self._enable(False)

    # -- construction ---------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)
        outer.addLayout(self._toolbar())

        split = QSplitter(Qt.Horizontal)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(5)

        self.banner = WarningBanner()
        self.banner.clicked.connect(self._show_warnings)
        lv.addWidget(self.banner)

        self.view3d = View3D()
        self.view3d.picked.connect(self._face_picked)
        lv.addWidget(self.view3d, 1)
        lv.addLayout(self._view_controls())

        self.legend = _Legend()
        lv.addWidget(self.legend)

        # Panels on the LEFT, viewer on the right -- the same arrangement as
        # the machining tab, so both halves of the tool read the same way.
        from PySide6.QtWidgets import QScrollArea

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setMinimumWidth(420)
        right = QWidget()
        right_scroll.setWidget(right)
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(6)

        # Inputs first, in one place, then the results -- the same order as
        # the machining tab.
        self.controls = SimpleControls()
        self.controls.changed.connect(self._recompute)
        self.controls.rescan.connect(self._reopen)
        self.controls.pick_sheet.connect(self._arm_picking)
        self.controls.stock.stockChanged.connect(self._on_stock_changed)
        rv.addWidget(self.controls)

        self.advanced = AdvancedPanel()
        self.advanced.changed.connect(self._recompute)
        rv.addWidget(self.advanced)

        self.blank = BlankPanel()
        blank_box = QGroupBox("Flat Pattern")
        blank_box.setStyleSheet("QGroupBox { font-weight: bold; }")
        bl = QVBoxLayout(blank_box)
        bl.setContentsMargins(4, 4, 4, 4)
        bl.addWidget(self.blank)
        rv.addWidget(blank_box)

        self.stock_panel = StockPanel()
        self.stock_panel.setStyleSheet("QGroupBox { font-weight: bold; }"
                                       "QGroupBox * { font-weight: normal; }")
        rv.addWidget(self.stock_panel)

        self.tabs = QTabWidget()
        self.t_features = DetailTable()
        self.bends_page = BendsPage()
        self.t_bends = self.bends_page.table
        self.t_bends.bendChanged.connect(self._bend_changed)
        self.bends_page.btn_tooling.clicked.connect(self.edit_tooling)
        self.bends_page.btn_rematch.clicked.connect(self.rematch_tooling)
        self.bends_page.btn_best.clicked.connect(self.best_choice)
        self.bends_page.btn_up.clicked.connect(lambda: self.move_bend(-1))
        self.bends_page.btn_down.clicked.connect(lambda: self.move_bend(+1))
        self.bends_page.btn_reseq.clicked.connect(self.resequence)
        self.t_notes = FindingsTable()
        self.t_notes.activated.connect(self._go_to_finding)
        self.activity = ActivityLog()
        self.tabs.addTab(self.t_features, "Features")
        self.tabs.addTab(self.bends_page, "Bends")
        self.tabs.addTab(self.t_notes, "Notes")
        self.tabs.addTab(self.activity, "Log")
        self.tabs.setMinimumHeight(260)
        rv.addWidget(self.tabs, 1)

        split.addWidget(right_scroll)
        split.addWidget(left)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([440, 1000])
        outer.addWidget(split, 1)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.status("Open a STEP file.")
        self._menu()

    def _toolbar(self):
        row = QHBoxLayout()

        self.btn_open = QPushButton("Open STEP...")
        self.btn_open.setObjectName("primary")
        self.btn_open.clicked.connect(self.open_file)
        row.addWidget(self.btn_open)

        row.addSpacing(14)

        # Flat is the default and Form is the alternative, which is the whole
        # point of this version: the blank is the answer, the folded part is
        # the reference.
        self._views = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for key, label, tip in (
            ("flat", "Flat", "The unfolded part, with its machined features."),
            ("folded", "Form", "The part as modeled."),
        ):
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, k=key: self.show_view(k))
            group.addButton(b)
            self._views[key] = b
            row.addWidget(b)
        self._views["flat"].setChecked(True)

        row.addStretch(1)

        self.btn_machine = QPushButton("Machine flat...")
        self.btn_machine.setToolTip(
            "Make the flat pattern a STEP part to machine, with an obround\n"
            "dogbone relief in every inside corner a cutter of your minimum\n"
            "cut radius cannot reach, and open it on the Machining tab.")
        self.btn_machine.clicked.connect(self.machine_flat)
        row.addWidget(self.btn_machine)

        self.btn_sheet = QPushButton("Setup sheet...")
        self.btn_sheet.setToolTip(
            "A one-page PDF for the shop: the flat with its dimensions and grain,\n"
            "the bend table with each bend's punch and die, a sketch of each\n"
            "setup, the warnings and a title block.")
        self.btn_sheet.clicked.connect(self.setup_sheet)
        row.addWidget(self.btn_sheet)

        self.btn_export = QPushButton("Export...")
        self.btn_export.clicked.connect(self.export)
        row.addWidget(self.btn_export)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self._cancel)
        row.addWidget(self.btn_cancel)
        return row

    def _view_controls(self):
        row = QHBoxLayout()
        for label, name in (
            ("Iso", "iso"), ("Top", "top"), ("Front", "front"), ("Right", "right"),
        ):
            b = QToolButton()
            b.setText(label)
            b.clicked.connect(lambda _c=False, n=name: self.view3d.set_view(n))
            row.addWidget(b)

        fit = QToolButton()
        fit.setText("Fit")
        fit.clicked.connect(self.view3d.fit)
        row.addWidget(fit)

        row.addSpacing(12)
        self.chk_color = QCheckBox("Color features")
        self.chk_color.setChecked(True)
        self.chk_color.setToolTip(
            "Color every face by what the tool decided it is.\n\n"
            "Remembered separately for each view: off for the formed part, "
            "which reads better plain, and on for the flat, where it is how "
            "you check a countersink came out on the side you meant."
        )
        self.chk_color.toggled.connect(self._color_toggled)
        row.addWidget(self.chk_color)

        # As on the machining tab: the stock on, the bounding box off.
        self.chk_box = QCheckBox("Bounding box")
        self.chk_box.setChecked(False)
        self.chk_box.setToolTip("Gray dashed outline of the flat blank's bounding box.")
        self.chk_box.toggled.connect(self.view3d.set_show_box)
        row.addWidget(self.chk_box)

        self.chk_stock = QCheckBox("Stock size")
        self.chk_stock.setChecked(True)
        self.chk_stock.setToolTip(
            "Translucent blue sheet the flat is cut from (Stock in Part Inputs),\n"
            "drawn concentric with the blank.")
        self.chk_stock.toggled.connect(self.view3d.set_show_stock)
        row.addWidget(self.chk_stock)

        # Off by default, for a clean view; the grain arrow and warnings
        # are drawn either way.
        self.chk_drawing = QCheckBox("Drawing")
        self.chk_drawing.setChecked(False)
        self.view3d.show_overlay = False
        self.chk_drawing.setToolTip(
            "On the flat: bend lines, flange dimensions, the punch and die at\n"
            "each bend and a sketch of each setup -- what the DXF's drawing\n"
            "layers and the setup sheet carry. Warnings are always marked.")
        self.chk_drawing.toggled.connect(self.view3d.set_show_overlay)
        row.addWidget(self.chk_drawing)

        row.addStretch(1)
        self.hint = QLabel("left-drag rotate   middle-drag pan   wheel zoom   click to pick")
        self.hint.setStyleSheet("color:#555; font-size:11px;")
        row.addWidget(self.hint)
        return row

    def _menu(self) -> None:
        m = self.menuBar().addMenu("&File")
        for text, shortcut, slot in (
            ("&Open STEP...", QKeySequence.Open, self.open_file),
            ("&Export...", "Ctrl+E", self.export),
        ):
            a = QAction(text, self)
            a.setShortcut(shortcut)
            a.triggered.connect(slot)
            m.addAction(a)
        m.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.Quit)
        quit_action.triggered.connect(self.close)
        m.addAction(quit_action)

        h = self.menuBar().addMenu("&Help")
        about = QAction("&About", self)
        about.triggered.connect(self._about)
        h.addAction(about)

    # -- state ----------------------------------------------------------

    def _enable(self, on: bool) -> None:
        self.btn_export.setEnabled(on)
        self.btn_sheet.setEnabled(on)
        self.btn_machine.setEnabled(on)
        for b in self._views.values():
            b.setEnabled(on)

    def _set_busy(self, busy: bool) -> None:
        self.btn_open.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self.controls.setEnabled(not busy)
        self.advanced.setEnabled(not busy)
        self.bends_page.setEnabled(not busy)
        if busy:
            self._stall.start()
        else:
            self._stall.stop()

    def status(self, text: str) -> None:
        self.statusBar().showMessage(text)

    def log(self, text: str) -> None:
        self.activity.append(text)
        self.status(text)
        self._stall.start()

    def _warn_stalled(self) -> None:
        self.status(
            f"Still working -- the last step has been running over "
            f"{STALL_SECONDS}s. See the Log tab."
        )

    # -- opening --------------------------------------------------------

    def open_file(self) -> None:
        start = str(self.source_dir) if self.source_dir else ""
        from ... import cadio

        # Exact geometry only: a mesh has no faces to unfold.
        path, _f = QFileDialog.getOpenFileName(
            self, "Open CAD file", start, cadio.dialog_filter((cadio.EXACT,)),
        )
        if not path:
            return
        # A new file means the old face index means nothing: indices are per
        # shape, so keeping it would apply one part's answer to another.
        self.opts.sheet_face = None
        self.view3d.set_highlight(None)
        self.load(Path(path))

    def load(self, path: Path) -> None:
        self.activity.clear()
        self.blank.clear()
        self.log(f"Opening {name_only(path)}")
        self._new_part = True
        self.controls.stock.clear()
        self.stock_panel.show_stock(None)
        self.source_dir = path.parent
        self.current_path = path
        self.stem = path.stem
        self.scenes = {}
        self.findings, self._focus = [], None
        self.sequence, self._order, self._seq_key = None, None, None
        self.banner.show_findings([])
        self.view3d.set_overlay(None)
        self.view3d.set_marks(None)
        self.view3d.clear()
        self._flat_gen += 1                 # any redraw in flight is for the old part
        self._enable(False)
        self._set_busy(True)

        self._apply_options()
        worker = OpenWorker(path, self.opts, self._table, {"stop": False})
        self._job = run_in_thread(worker, self._opened, self._failed, self.log)

    def _reopen(self) -> None:
        """A control changed that detection itself depends on."""
        if self.current_path is not None and not self.btn_cancel.isEnabled():
            self.load(self.current_path)

    def _apply_options(self):
        self.controls.apply_to(self.opts)
        self.advanced.apply_to(self.opts)
        return self.opts

    def _opened(self, res) -> None:
        self._set_busy(False)
        self.part = res.part
        self.flat2d = res.flat2d
        self.result = res.result
        self.stem = res.stem

        if res.flat_scene is not None:
            self.scenes["flat"] = (res.flat_scene, res.flat_roles)
        if res.folded_scene is not None:
            self.scenes["folded"] = (res.folded_scene, res.folded_roles)

        from ..units import choose_display_unit

        unit = choose_display_unit(self.opts.display_units, res.file_units)
        self.controls.set_unit(unit)
        self.controls.show_detected_thickness(self.part.thickness)

        self._enable(True)

        # THE VIEW FIRST, AND SEPARATELY.
        #
        # v11 refreshed the panels and then showed the model. A single
        # exception anywhere in the results panels -- and there was one, a
        # string compared to an integer in the bend table -- aborted the rest
        # of this method, so the viewport stayed empty until you clicked a view
        # button and went down a different code path. The symptom looked like a
        # rendering problem and was nothing of the kind.
        #
        # Drawing the part is the one thing that must not depend on anything
        # else working.
        self.show_view("flat" if "flat" in self.scenes else "folded")

        try:
            self._refresh()
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("results panels failed to refresh")
            self.log(f"WARNING: the results panels failed to update: {exc}")

        if res.is_blank:
            self.log("Flat blank -- no bends. Measured directly.")
        else:
            self.log(f"{len(self.part.bends)} bend(s).")
        if res.extruded:
            self.log(
                "NOTE: the flat is an extruded blank, so countersinks and "
                "chamfers are not on it. Dimensions are unaffected -- see Notes."
            )

    # -- views ----------------------------------------------------------

    def _color_toggled(self, on: bool) -> None:
        self._color_pref[self._current_view] = bool(on)
        self.view3d.set_color_by_feature(on)

    def show_view(self, key: str) -> None:
        if key not in self.scenes:
            key = next(iter(self.scenes), None)
            if key is None:
                return
        if key in self._views:
            self._views[key].setChecked(True)

        self._current_view = key
        want_color = self._color_pref.get(key, True)
        self.chk_color.blockSignals(True)
        self.chk_color.setChecked(want_color)
        self.chk_color.blockSignals(False)
        self.view3d.set_color_by_feature(want_color)

        scene, roles = self.scenes[key]
        # The camera is kept across the swap on purpose: watching the part fold
        # and unfold in place, from the angle you already chose, is most of the
        # value of having both.
        self.view3d.set_scene(scene, roles, keep_camera=True)
        self.legend.show_roles(set(roles.values()) if want_color else set())
        if key == "flat":
            self._apply_box(scene)
        else:
            self.view3d.set_box(None)
            self.view3d.set_stock_box(None)
        self._apply_marks()

    def _apply_box(self, scene) -> None:
        if self.part is None:
            return
        from ..report import resolve_unit

        lo, hi = scene.bounds()
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        size = hi - lo
        unit = resolve_unit(self.part, self.opts)
        labels = [unit.length(float(v)) for v in size]

        # Measured, not assumed. If the box is not snug on the blank, something
        # upstream is wrong and it should be visible rather than hidden by a
        # box drawn to the number it is supposed to be checking.
        measured, expected = float(size[2]), float(self.part.thickness)
        if expected > 0 and abs(measured - expected) > max(0.02 * expected, 1e-4):
            labels[2] += f"  (detected {unit.length(expected, False)})"
        self.view3d.set_box(lo, hi, tuple(labels))
        self._apply_stock_box(lo, hi, unit)

    def _apply_stock_box(self, lo=None, hi=None, unit=None) -> None:
        """The stock round the flat, concentric with its box: L along the
        blank's long side (as blank_length is), W across it, ST through it."""
        if lo is None:
            if self.part is None or self._current_view != "flat" \
                    or "flat" not in self.scenes:
                return
            from ..report import resolve_unit

            lo, hi = (np.asarray(v, float) for v in self.scenes["flat"][0].bounds())
            unit = resolve_unit(self.part, self.opts)
        stock = self.stock()
        if stock is None:
            self.view3d.set_stock_box(None)
            return
        mm = 25.4
        length = stock.length_in * mm
        width = (stock.width_in or 0.0) * mm
        thick = stock.thickness_or_diameter_in * mm
        size = hi - lo
        ext = np.array([length, width, thick]) if size[0] >= size[1] \
            else np.array([width, length, thick])
        center = (lo + hi) / 2.0
        labels = tuple(unit.length(float(v)) for v in ext)
        self.view3d.set_stock_box(center - ext / 2.0, center + ext / 2.0, labels)

    # -- results --------------------------------------------------------

    def _recompute(self) -> None:
        """The fast path: K, material and the advanced settings.

        Detection does not depend on any of them, so the cached boundary loops
        are simply re-transformed. That is what makes the K slider live.
        """
        if self.part is None or self.flat2d is None:
            return
        from ..model2d import recompute

        self._apply_options()
        self._flat_gen += 1
        try:
            self.flat2d, self.result = recompute(self.part, self.opts, self._table)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("recompute failed")
            self.status(f"Recompute failed: {exc}")
            return

        # The kernel products are now stale: K changed, so the bend zones are a
        # different width and the solid would be wrong.
        self.part.flat = None
        self.part.flat_solid = None
        try:
            self._refresh()
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("results panels failed to refresh")
            self.status(f"The results panels failed to update: {exc}")

    def _refresh(self) -> None:
        from ..materials import get_material
        from ..report import resolve_unit

        part, flat = self.part, self.flat2d
        unit = resolve_unit(part, self.opts)
        self.controls.set_unit(unit)

        area = flat.polygon_area()
        weight = area * part.thickness * get_material(self.opts.material).density

        gauge = ""
        if part.nominal_thickness:
            gauge = f"  (stock {unit.length(part.nominal_thickness, False)})"
        self.blank.set_headline(
            f"{unit.length(flat.blank_length, False)} x "
            f"{unit.length(flat.blank_width)}",
            f"t {unit.length(part.thickness)}{gauge}",
        )
        # The sheet it is cut from: a new part opens on the recommended size.
        self.controls.stock.set_blank(
            flat.blank_length, flat.blank_width,
            part.thickness, new_part=self._new_part)     # measured, as on machining
        self._new_part = False
        self.blank.set("area", unit.area(area))
        self.blank.set("weight", f"{weight:.3f} kg")
        self.blank.set("bends", str(len(part.bends)) or "0")
        self.blank.set("features", str(len(getattr(part, "feature_groups", []))))
        self.blank.set(
            "cut",
            unit.length(part.flat.perimeter, False)
            if part.flat is not None else "on export",
        )
        self.blank.set(
            "cost",
            f"{weight * self.opts.cost_per_kg:,.2f}"
            if self.opts.cost_per_kg else "--",
        )

        # The box drawn round the flat carries its size as text, so it follows
        # the Units setting along with everything else on screen.
        if self._current_view == "flat" and "flat" in self.scenes:
            self._apply_box(self.scenes["flat"][0])

        from ..tooling import setup_count

        setups = setup_count(part) if part.bends else 0
        self.blank.set("setups", str(setups))
        if not self.opts.tooling:
            self.bends_page.summary.setText(
                "No punches and dies yet: add them with Tooling...")
        else:
            unmatched = sum(1 for b in part.bends.values()
                            if b.radius_matched is False and b.tool is None
                            and b.r_manual is None)
            self.bends_page.summary.setText(
                f"{len(part.bends)} bend(s), {setups} tool setup(s)"
                + (f", {unmatched} with no tooling in range" if unmatched else ""))
        self.t_features.show_features(part, unit)

        from ..checks import counts, find_problems, sequence_findings, sort_findings

        self.sequence = self._work_out_sequence()
        self._show_sequence(unit)
        self.findings = sort_findings(find_problems(part, self.opts, flat)
                                      + sequence_findings(part, self.sequence, self.opts))
        self._focus = None
        self.t_notes.show_findings(self.findings, part.notes)
        e, c = counts(self.findings)
        self.tabs.setTabText(
            2, "Notes" if not (e or c) else
            f"Notes ({e} error{'s' if e != 1 else ''}, {c} caution{'s' if c != 1 else ''})"
            if e else f"Notes ({c} caution{'s' if c != 1 else ''})")
        self.tabs.tabBar().setTabTextColor(
            2, QColor("#c81a1a" if e else "#b86e00" if c else "#000000"))
        self.banner.show_findings(self.findings)
        self.t_bends.show_part(part, self.opts, unit, self.findings, self.sequence)
        self._apply_marks()

        if flat.missing_outlines:
            self.log(
                f"WARNING: {len(flat.missing_outlines)} flange(s) have no "
                f"outline and are missing from the flat pattern."
            )

    # -- the bend sequence -----------------------------------------------------

    def _sequence_key(self):
        """Everything the sequence depends on: the bends' tooling and radii,
        the press, the base flange and an order set by hand."""
        o = self.opts
        bends = tuple(
            (bid, b.tool.name if b.tool is not None else None,
             round(b.r_actual_or_cad, 4), round(b.v_die, 4), round(b.angle, 5))
            for bid, b in sorted(self.part.bends.items()))
        press = tuple(getattr(o, k) for k in ("press_bed_length", "press_housing_gap",
                                              "press_throat_depth", "press_open_height"))
        return (id(self.part), bends, press, o.base_face,
                tuple(self._order) if self._order else None)

    def _work_out_sequence(self):
        part = self.part
        if part is None or not part.bends:
            return None
        if self._order is not None and sorted(self._order) != sorted(part.bends):
            self._order = None
        key = self._sequence_key()
        if key == self._seq_key and self.sequence is not None:
            return self.sequence
        from .. import sequence as seqmod

        try:
            if self._order is not None:
                out = seqmod.evaluate(part, self.opts, list(self._order))
            else:
                out = seqmod.find(part, self.opts, budget_s=self.opts.sequence_budget_s)
        except Exception:  # noqa: BLE001
            LOGGER.exception("bend sequence failed")
            self._seq_key = None
            return None
        self._seq_key = key
        return out

    def _show_sequence(self, unit) -> None:
        page, seq = self.bends_page, self.sequence
        has = self.part is not None and bool(self.part.bends)
        for b in (page.btn_up, page.btn_down):
            b.setEnabled(has and seq is not None)
        page.btn_reseq.setEnabled(has and self._order is not None)
        if not has:
            page.seq_summary.setText("")
            return
        if seq is None:
            page.seq_summary.setText("The bend sequence could not be worked out "
                                     "(see the activity log).")
            page.seq_summary.setStyleSheet("color:#c81a1a;")
            return
        bad = [s.number for s in seq.steps if s.hits]
        text = (f"Sequence{' (set by hand)' if seq.manual else ''}: "
                f"{len(seq.steps)} steps, {seq.setups} setup(s), "
                f"{seq.handling} turn(s) of the part.")
        if bad:
            text += " Collides at step " + ", ".join(map(str, bad)) + "."
        elif seq.note:
            text += " " + seq.note
        page.seq_summary.setText(text)
        page.seq_summary.setStyleSheet("color:#c81a1a;" if bad else "color:#555;")

    def move_bend(self, delta: int) -> None:
        """Move the selected bend one step earlier (-1) or later (+1). The
        order is then the one set by hand, checked as it stands."""
        if self.part is None or self.sequence is None:
            return
        bid = self.t_bends.selected_bend()
        order = list(self._order or self.sequence.order())
        if bid is None or bid not in order:
            return
        i = order.index(bid)
        j = i + delta
        if not 0 <= j < len(order):
            return
        order[i], order[j] = order[j], order[i]
        self._order = order
        self._refresh()
        self.t_bends.select_bend(bid)

    def resequence(self) -> None:
        """Back to the worked-out order."""
        self._order = None
        if self.part is not None:
            self._refresh()

    # -- stock ----------------------------------------------------------

    def _on_stock_changed(self, stock) -> None:
        from ..materials import get_material

        try:
            density = get_material(self.opts.material).density
        except Exception:  # noqa: BLE001 -- the size still stands
            density = None
        self.stock_panel.show_stock(stock, density)
        try:
            self._apply_stock_box()
        except Exception:  # noqa: BLE001 -- the drawing is a convenience
            LOGGER.exception("stock box failed to draw")

    def stock(self):
        return self.controls.stock.stock()

    def refresh_stock_allowances(self) -> None:
        """The stock allowances changed (Settings...)."""
        self.controls.stock.refresh_allowances()

    # -- sheet face picking ---------------------------------------------

    def _arm_picking(self) -> None:
        if self.part is None:
            return
        self._picking = True
        self.show_view("folded")
        self.status("Click the face that is the sheet surface.")

    def _face_picked(self, index: int) -> None:
        if not self._picking:
            self._bend_picked(index)
            return
        if self.current_path is None:
            return
        self._picking = False
        # Coloring is remembered PER VIEW. The formed part is a reference --
        # you want it to look like the model, plain and quick to read. The flat
        # is where the feature colors earn their keep, because that is where
        # you check a countersink came out on the side you meant.
        self._color_pref = {"folded": False, "flat": True}
        self._current_view = "flat"
        self.view3d.set_highlight(index)
        self.opts.sheet_face = index
        self.log(f"Face {index} set as the sheet surface; re-reading the file.")
        # Re-read rather than patch: thickness is upstream of which cylinders
        # are bends and which planes are sheet, so a patched number would leave
        # a part whose bends were still chosen against the old one.
        self.load(self.current_path)

    # -- bends and tooling ----------------------------------------------

    def reload_tooling(self) -> None:
        """Read punches.csv and dies.csv from the shop folder into the options,
        writing header-only files first where there are none. Bad rows are
        skipped and logged."""
        from ..tooling import Library, ensure_files, load_library

        try:
            ensure_files()
            self.opts.tooling, self._tooling_problems = load_library()
        except OSError as exc:
            self.opts.tooling, self._tooling_problems = Library(), [f"tooling: {exc}"]
        for msg in self._tooling_problems:
            LOGGER.warning("%s", msg)
            self.log(f"WARNING: {msg}")

    def set_tooling_rules(self, tol_mm: float, vt_min: float, vt_max: float,
                          vt_pref: float, springback_deg: float,
                          sharp_tip_t: float = 0.63, radius_from: str = "either",
                          springback_auto: bool = True,
                          springback_measured: dict | None = None) -> None:
        """The pairing rules (Settings). Apply from the next file opened, or
        now with Re-match; the tooling already chosen is left alone."""
        self.opts.sharp_tip_t = float(sharp_tip_t)
        self.opts.radius_from = str(radius_from)
        self.opts.radius_match_tol = float(tol_mm)
        self.opts.vt_min, self.opts.vt_max = float(vt_min), float(vt_max)
        self.opts.vt_pref = float(vt_pref)
        self.opts.springback_deg = float(springback_deg)
        self.opts.springback_auto = bool(springback_auto)
        self.opts.springback_measured = dict(springback_measured or {})
        if self.part is not None:
            try:
                self._refresh()
            except Exception:  # noqa: BLE001
                LOGGER.exception("results panels failed to refresh")

    def set_check_rules(self, cut_clearance_t: float, min_segment_v: float,
                        dxf_drawing_layers: bool = True, **press) -> None:
        """The manufacturability check thresholds, the DXF drawing layers and
        the press brake (`press_*`, mm) from Settings. The warnings and the
        bend sequence are worked out again straight away."""
        self.opts.cut_clearance_t = float(cut_clearance_t)
        self.opts.min_segment_v = float(min_segment_v)
        self.opts.dxf_drawing_layers = bool(dxf_drawing_layers)
        for key, value in press.items():
            if not key.startswith("press_") or not hasattr(self.opts, key):
                raise TypeError(f"unknown press setting {key!r}")
            setattr(self.opts, key, float(value))
        if self.part is not None:
            try:
                self._refresh()
            except Exception:  # noqa: BLE001
                LOGGER.exception("results panels failed to refresh")

    def edit_tooling(self) -> None:
        from ..tooling import Library, ToolPair, library_dir

        lib = self.opts.tooling or Library()
        dlg = ToolingDialog(lib, library_dir(), self)
        if dlg.exec() != ToolingDialog.Accepted:
            return
        lib = self.opts.tooling = dlg.lib
        self.log(f"Tooling saved: {len(lib.punches)} punch(es), "
                 f"{len(lib.dies)} die(s).")
        if self.part is None:
            return
        # Bends keep their punch and die by NAME, so an edited V-opening takes
        # effect; a bend whose punch or die was deleted goes back to its CAD
        # radius.
        lost = []
        for b in self.part.bends.values():
            if b.tool is not None:
                p, d = lib.punch(b.tool.punch.name), lib.die(b.tool.die.name)
                b.tool = ToolPair(p, d) if p and d else None
                if b.tool is None:
                    lost.append(b.id)
        if lost:
            self.log(f"Bend(s) {', '.join(map(str, lost))} lost their punch or die "
                     f"and are back at the CAD radius.")
        if QMessageBox.question(
                self, "Tooling",
                "Re-match every bend to the updated library?\n\n"
                "Choices made on the Bends tab are replaced.") == QMessageBox.Yes:
            self._auto_assign()
        self._bend_changed()

    def best_choice(self):
        """The ideal tooling for every bend; the user may apply it."""
        from ..report import resolve_unit
        from .bends import BestChoiceDialog

        if self.part is None:
            return None
        self._apply_options()
        dlg = BestChoiceDialog(self.part, self.opts, resolve_unit(self.part, self.opts),
                               self)
        if dlg.exec() == BestChoiceDialog.Accepted and dlg.applied:
            self.log(f"Best choice applied to {dlg.applied} bend(s).")
            self._bend_changed()
        return dlg

    def rematch_tooling(self) -> None:
        if self.part is None:
            return
        self._auto_assign()
        self._bend_changed()

    def _auto_assign(self) -> None:
        from ..tooling import Library, Rules, auto_assign

        self._apply_options()
        auto_assign(self.part, self.opts.tooling or Library(), self.opts.material,
                    self.opts.method, Rules.from_opts(self.opts, self.part))

    def _bend_changed(self) -> None:
        """A bend's tool or radius changed: new numbers now, new solid soon."""
        self._recompute()
        if self.part is None or self.result is None or self.part.is_blank:
            return
        self._start_flat_rebuild()

    def _start_flat_rebuild(self) -> None:
        if self._flat_job is not None:
            # One at a time. Whatever is running is now stale; its finish
            # handler sees the generation moved on and starts the next.
            self._flat_job.cancel()
            return
        gen = self._flat_gen
        self.status("Redrawing the flat...")
        worker = FlatRebuildWorker(self.part, self.result, self.opts, gen,
                                   {"stop": False})
        self._flat_job = run_in_thread(worker, self._flat_rebuilt,
                                       self._flat_rebuild_failed)

    def _flat_rebuilt(self, out) -> None:
        self._flat_job = None
        if out.generation != self._flat_gen or self.part is None:
            if self.part is not None and not self.btn_cancel.isEnabled():
                self._start_flat_rebuild()
            return
        self.part.flat_solid = out.solid
        self.part.flat_is_extruded = out.extruded
        if out.flat is not None:
            self.part.flat = out.flat
        self.scenes["flat"] = (out.scene, out.roles)
        if self._current_view == "flat":
            self.show_view("flat")
        self.status("Flat redrawn at the new bend radii.")

    def _flat_rebuild_failed(self, message: str, _tb: str) -> None:
        self._flat_job = None
        if message == "Canceled.":
            if self.part is not None and not self.btn_cancel.isEnabled():
                self._start_flat_rebuild()
            return
        self.log(f"WARNING: the flat view could not be redrawn: {message}. "
                 f"The numbers and the export are unaffected.")

    def _bend_picked(self, index: int) -> None:
        """A click on the part: select that bend's row on the Bends tab."""
        if self.part is None:
            return
        bend_id = None
        if self._current_view == "folded":
            bend_id = self.part.bend_of_face(index)
        elif self.flat2d is not None and self.view3d.last_pick_point is not None:
            bend_id = self.flat2d.bend_at(self.view3d.last_pick_point[:2])
        if bend_id is None:
            return
        self.tabs.setCurrentWidget(self.bends_page)
        self.t_bends.select_bend(bend_id)
        self.status(f"Bend {self._bend_number(bend_id)} selected.")

    # -- warnings on the part --------------------------------------------

    def _apply_marks(self) -> None:
        """Mark the warnings on whichever view is showing: the flat gets the
        drawing and a ring at each finding, the formed part its flagged
        bends colored."""
        try:
            if self.part is None or self.flat2d is None:
                self.view3d.set_overlay(None)
                self.view3d.set_marks(None)
                return
            if self._current_view == "flat":
                from ..report import resolve_unit

                self.view3d.set_marks(None)
                self.view3d.set_overlay(build_overlay(
                    self.part, self.flat2d, self.findings,
                    resolve_unit(self.part, self.opts), focus=self._focus,
                    grain_deg=getattr(self.opts, "grain_deg", None)))
            else:
                self.view3d.set_overlay(None)
                self.view3d.set_marks(face_marks(self.part, self.findings))
        except Exception:  # noqa: BLE001 -- the marks are a convenience
            LOGGER.exception("warnings could not be drawn on the part")

    def _show_warnings(self) -> None:
        self.tabs.setCurrentWidget(self.t_notes)
        if self.findings:
            self.t_notes.selectRow(0)

    def _go_to_finding(self, finding) -> None:
        """A finding clicked on the Notes tab: select its bend and ring it."""
        self._focus = finding
        if finding.bends:
            self.t_bends.select_bend(finding.bends[0])
        if finding.xy is not None and self._current_view != "flat" \
                and "flat" in self.scenes:
            self.show_view("flat")
        else:
            self._apply_marks()
        self.status(("ERROR: " if finding.is_error else "CAUTION: ") + finding.text)

    def setup_sheet(self) -> None:
        """Ask for the title block, then write the setup sheet PDF."""
        if self.part is None or self.flat2d is None:
            return
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        from .setup_sheet import SheetInfo, write_setup_sheet
        from .sheet_dialog import SetupSheetDialog

        source = self.current_path.name if self.current_path is not None else ""
        info = self._sheet_info
        if info is None or info.source != source:
            info = SheetInfo(part_no=self.stem, source=source)
        dlg = SetupSheetDialog(info, self)
        if not dlg.exec():
            return
        self._sheet_info = info = dlg.info()
        start = str((self.source_dir or Path.home()) / f"{self.stem}_setup.pdf")
        path, _ = QFileDialog.getSaveFileName(self, "Save setup sheet", start,
                                              "PDF (*.pdf)")
        if not path:
            return
        try:
            out = write_setup_sheet(path, self.part, self.opts, self.flat2d, info,
                                    self.findings, self.sequence)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("setup sheet failed")
            QMessageBox.warning(self, "Setup sheet", f"The setup sheet was not written:\n{exc}")
            return
        self.log(f"Setup sheet written: {name_only(out)}")
        self.status(f"Setup sheet saved: {out}")

    def _bend_number(self, bend_id: int) -> int:
        ids = sorted(self.part.bends)
        return ids.index(bend_id) + 1 if bend_id in ids else bend_id

    # -- export ---------------------------------------------------------

    def export(self) -> None:
        if self.part is None:
            return
        start = str(self.source_dir) if self.source_dir else ""
        out = QFileDialog.getExistingDirectory(self, "Export into folder", start)
        if not out:
            return
        self._apply_options()
        self._set_busy(True)
        self.log("Exporting...")
        worker = ExportWorker(
            self.part, self.opts, Path(out), self.stem,
            {"dxf": True, "step": True, "json": True}, {"stop": False},
        )
        self._job = run_in_thread(worker, self._exported, self._failed, self.log)

    def machine_flat(self) -> None:
        """The flat as a part to machine: a STEP with dogbone reliefs for the
        minimum cut radius asked for, opened on the Machining tab."""
        if self.part is None or self.btn_cancel.isEnabled():
            return
        radius, ok = QInputDialog.getDouble(
            self, "Machine flat",
            "Minimum cut radius (inches), the smallest cutter's radius.\n"
            "Every inside corner it cannot reach gets an obround relief\n"
            "cut into the part:",
            self.cut_radius_in, 0.005, 2.0, 4)
        if not ok:
            return
        self.cut_radius_in = radius
        start = (self.source_dir or Path.cwd()) / f"{self.stem}_flat_machined.step"
        out, _f = QFileDialog.getSaveFileName(
            self, "Save the flat to machine", str(start), "STEP (*.step *.stp)")
        if not out:
            return
        self.start_machine_flat(radius, Path(out))

    def start_machine_flat(self, radius_in: float, out: Path) -> None:
        """Write the machinable flat to `out` in the background."""
        self._apply_options()
        self._set_busy(True)
        self.log(f'Making the flat machinable for a {radius_in:g}" minimum cut radius...')
        worker = MachineFlatWorker(self.part, self.opts, radius_in * 25.4, Path(out),
                                   {"stop": False})
        self._job = run_in_thread(worker, self._flat_machined, self._failed, self.log)

    def _flat_machined(self, done) -> None:
        self._set_busy(False)
        path, res = done
        summary = res.summary()
        self.log(f"Wrote {name_only(path)}: {summary}")
        for point, why in res.too_narrow:
            self.log(f"  left as drawn at ({point[0]:.2f}, {point[1]:.2f}) mm: {why}")
        # Embedded in the combined tool, which opens it on the Machining
        # tab; the sheet metal tool on its own also says where it went.
        self.flatForMachining.emit(Path(path), summary, self.opts.material)
        if self.isWindow():
            QMessageBox.information(self, "Machine flat",
                                    f"Wrote {name_only(path)}.\n\n{summary}")

    def _exported(self, written: dict) -> None:
        self._set_busy(False)
        names = ", ".join(sorted(name_only(p) for p in written.values()))
        self.log(f"Wrote {len(written)} file(s): {names}")

    # -- failure --------------------------------------------------------

    def _cancel(self) -> None:
        if self._job is not None:
            self._job.cancel()
            self.status("Canceling at the next stage boundary...")

    def _failed(self, message: str, tb: str) -> None:
        self._set_busy(False)
        self.log(f"FAILED: {message}")
        if tb:
            self.activity.append(tb)
        if message == "Canceled.":
            self.status("Canceled.")
            return
        QMessageBox.critical(
            self, "Something went wrong",
            f"{message}\n\nThe full traceback is in the Log tab and in part_estimator.log "
            f"next to the application.",
        )

    def _about(self) -> None:
        QMessageBox.information(
            self, f"About {APP_NAME}",
            f"{APP_NAME} -- sheet metal flat patterns from STEP files.\n\n"
            "Runs entirely on this machine. It makes no network connections "
            "and writes nothing outside its own folder.\n\n"
            "Deleting the folder removes it completely.",
        )

    def closeEvent(self, event):  # noqa: N802
        from ..diag import clean_scratch

        if self._job is not None:
            self._job.cancel()
        try:
            self.view3d.close()
        except Exception:  # noqa: BLE001 -- VTK teardown must not block exit
            pass
        clean_scratch()
        super().closeEvent(event)


class _Legend(QWidget):
    """What the colors mean. The purple swatch is the one that matters."""

    LABELS = {
        Role.SHEET: "sheet", Role.BEND_INNER: "bend", Role.HOLE: "hole",
        Role.SLOT_END: "slot", Role.COUNTERSINK: "countersink",
        Role.COUNTERBORE: "counterbore", Role.CHAMFER: "chamfer",
        Role.CORNER_RADIUS: "corner radius", Role.FILLET: "fillet",
        Role.CUT_EDGE: "cut edge", Role.FORMED: "FORMED -- no exact flat",
        Role.UNKNOWN: "NOT RECOGNIZED",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lay = QHBoxLayout(self)
        self._lay.setContentsMargins(2, 0, 2, 0)
        self._lay.setSpacing(9)
        self._lay.addStretch(1)

    def show_roles(self, roles: set) -> None:
        while self._lay.count():
            item = self._lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        # The two bend faces share a swatch: they are one bend, and listing
        # both would suggest they are different things.
        shown = {Role.BEND_INNER if r is Role.BEND_OUTER else r for r in roles}
        for role in [r for r in self.LABELS if r in shown]:
            color = ROLE_COLORS.get(role)
            swatch = QLabel("  ")
            swatch.setFixedSize(11, 11)
            swatch.setStyleSheet(
                f"background: {color.name()}; border: 1px solid #555;"
            )
            self._lay.addWidget(swatch)
            text = QLabel(self.LABELS[role])
            loud = role in (Role.UNKNOWN, Role.FORMED)
            text.setStyleSheet(
                "color:#b45309; font-weight:600;" if loud else "color:#555;"
            )
            self._lay.addWidget(text)
        self._lay.addStretch(1)


def run(opts: UnfoldOptions | None = None, path: Path | None = None) -> int:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setApplicationName(APP_NAME)
    from partestimator.ui_common import install_wheel_guard

    install_wheel_guard(app)
    window = MainWindow(opts)
    window.show()
    if path is not None:
        QTimer.singleShot(80, lambda: window.load(Path(path)))
    return app.exec()
