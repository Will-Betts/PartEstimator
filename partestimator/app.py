"""The one window: two tabs, Sheet Metal and Machining.

    [Sheet Metal | Machining]  [Open...]  part.step  <why it opened here>  Settings...
    +-----------------------------------------------------------------------------+
    |  panels                         |  3D view (same VTK viewer on both tabs)   |
    +-----------------------------------------------------------------------------+

Both tools are their original windows, embedded whole, so every feature either
one had is still there. This window owns opening a file: it classifies the part
(in a separate process, so a large file cannot freeze the window), selects the
matching tab, and hands it the path. Clicking the other tab while a part is open
overrides the detection: the same file opens there.
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import __appname__, __version__
from .cadio.bodies import extract_body, list_bodies_to_dicts
from .classify import MACHINED, SHEET, Classification, classify_to_dict, from_dict
from .settings import MAX_PAD_IN, Settings, settings_path

PAGE_SHEET, PAGE_MACHINED = 0, 1
#: The system specification, shipped beside the launcher (tools/system_spec).
SPEC_FILE = "PartEstimator_System_Spec.pdf"
MESH_UNIT_LABELS = (("ask", "Ask each time"), ("mm", "Millimeters"), ("in", "Inches"),
                    ("cm", "Centimeters"), ("m", "Meters"))
DEFAULT_UNIT_LABELS = (("in", "Inches"), ("mm", "Millimeters"))
TAB_INDEX = {0: "sheet_metal", 1: "machined"}

BANNER_STYLE = {
    SHEET: "background:#e8f0fd; color:#0b3a82; border:1px solid #bcd0f5;"
           " border-radius:4px; padding:6px 10px;",
    MACHINED: "background:#fdf4e3; color:#7a4a05; border:1px solid #f1d7a6;"
              " border-radius:4px; padding:6px 10px;",
    None: "background:#ffffff; color:#4b5563; border:1px solid #d3d6db;"
          " border-radius:4px; padding:6px 10px;",
}
KIND_LABEL = {SHEET: "Sheet metal", MACHINED: "Machined"}
TAB_NAME = {SHEET: "Sheet Metal", MACHINED: "Machining"}


def _inch_spin(value: float, high: float, step: float = 0.125, decimals: int = 3,
               tip: str = "", suffix: str = " in") -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setDecimals(decimals)
    spin.setRange(0.0, high)
    spin.setSingleStep(step)
    spin.setSuffix(suffix)
    spin.setValue(value)
    spin.setToolTip(tip)
    return spin


def _open_folder(folder) -> None:
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices

    Path(folder).mkdir(parents=True, exist_ok=True)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


def _note(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color:#777;")
    return label


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        outer = QVBoxLayout(self)
        tabs = QTabWidget()
        outer.addWidget(tabs)

        # -- general ---------------------------------------------------------
        page = QWidget()
        form = QFormLayout(page)
        tabs.addTab(page, "General")
        self.default_units = QComboBox()
        for value, label in DEFAULT_UNIT_LABELS:
            self.default_units.addItem(label, value)
        self.default_units.setCurrentIndex(
            max(0, self.default_units.findData(settings.default_units)))
        self.default_units.setToolTip(
            "What both tabs show sizes in, whatever unit the file was drawn in.\n"
            "Either tab can still be switched for the part in hand.")
        form.addRow("Default units:", self.default_units)

        self.cutoff = QDoubleSpinBox()
        self.cutoff.setDecimals(3)
        self.cutoff.setRange(0.010, 1.000)
        self.cutoff.setSingleStep(0.005)
        self.cutoff.setSuffix(" in")
        self.cutoff.setValue(settings.sheet_cutoff_in)
        form.addRow("Flat sheet metal thickness cutoff:", self.cutoff)
        form.addRow(_note(
            "A FLAT part of uniform thickness at or under this is treated as "
            "sheet metal; thicker is machined plate. Bent parts are always "
            "sheet metal."))

        self.bend_tol = QDoubleSpinBox()
        self.bend_tol.setDecimals(3)
        self.bend_tol.setRange(0.000, 1.000)
        self.bend_tol.setSingleStep(0.005)
        self.bend_tol.setSuffix(" in")
        self.bend_tol.setValue(settings.bend_radius_tol_in)
        form.addRow("Bend radius match tolerance:", self.bend_tol)
        form.addRow(_note(
            "A bend is put on an in-house punch and die automatically only when "
            "the radius they form is within this of the modeled radius. Any "
            "pair can still be picked by hand on the Bends tab."))

        def times_t(value, tip):
            spin = QDoubleSpinBox()
            spin.setDecimals(1)
            spin.setRange(1.0, 50.0)
            spin.setSingleStep(0.5)
            spin.setSuffix(" x t")
            spin.setValue(value)
            spin.setToolTip(tip)
            return spin

        self.vt_min = times_t(settings.die_vt_min, "Narrowest die for a thickness.")
        self.vt_max = times_t(settings.die_vt_max, "Widest die for a thickness.")
        self.vt_pref = times_t(settings.die_vt_pref,
                               "Preferred when two pairs form the same radius.")
        vrow = QHBoxLayout()
        for label, spin in (("from", self.vt_min), ("to", self.vt_max),
                            ("preferred", self.vt_pref)):
            vrow.addWidget(QLabel(label))
            vrow.addWidget(spin)
        vrow.addStretch(1)
        form.addRow("Die V-opening:", vrow)
        self.springback = QDoubleSpinBox()
        self.springback.setDecimals(1)
        self.springback.setRange(0.0, 30.0)
        self.springback.setSuffix(" deg")
        self.springback.setValue(settings.springback_deg)
        self.springback_auto = QCheckBox("Estimate for each bend")
        self.springback_auto.setChecked(settings.springback_auto)
        self.springback_auto.setToolTip(
            "Work out each bend's springback from its material (yield strength\n"
            "and stiffness), inside radius over thickness, bend angle, method\n"
            "and grain. Off: every bend uses the fixed margin.")
        self.springback.setEnabled(not settings.springback_auto)
        self.springback_auto.toggled.connect(
            lambda on: self.springback.setEnabled(not on))
        self._measured = dict(settings.springback_measured)
        measured = QPushButton("Measured by material...")
        measured.setToolTip("Your own measured springback for a 90° bend, by\n"
                            "material. It wins over the estimate.")
        measured.clicked.connect(self._edit_measured)
        sbrow = QHBoxLayout()
        sbrow.addWidget(self.springback_auto)
        sbrow.addWidget(QLabel("otherwise"))
        sbrow.addWidget(self.springback)
        sbrow.addWidget(measured)
        sbrow.addStretch(1)
        form.addRow("Springback:", sbrow)
        form.addRow(_note(
            "The die must be tighter than a bend's angle by its springback, and "
            "the setup sheet gives the angle to overbend to. The estimate is a "
            "starting value: enter measured springback where you have it."))
        self.sharp_tip = QDoubleSpinBox()
        self.sharp_tip.setDecimals(2)
        self.sharp_tip.setRange(0.0, 5.0)
        self.sharp_tip.setSingleStep(0.05)
        self.sharp_tip.setSuffix(" x t")
        self.sharp_tip.setValue(settings.sharp_tip_t)
        self.sharp_tip.setToolTip(
            "Air bending: a punch tip sharper than this creases the bend (a sharp\n"
            "bend) instead of forming the radius. Such punches are never picked\n"
            "automatically, and a caution if chosen. 0 turns the rule off.")
        form.addRow("Sharpest punch tip:", self.sharp_tip)
        self.radius_from = QComboBox()
        for value, label in (("either", "Die or punch (tip close to the die's)"),
                             ("die", "Die (wider V, less force)"),
                             ("punch", "Punch (sheet wraps the tip)")):
            self.radius_from.addItem(label, value)
        self.radius_from.setCurrentIndex(
            max(0, self.radius_from.findData(settings.radius_from)))
        self.radius_from.setToolTip(
            "Air bending: what sets the bend radius when tooling is picked.\n"
            "Die: the tip is no bigger than the V's natural radius (about 0.16 V\n"
            "in mild steel) -- wider V, less force, longer flanges; the radius\n"
            "moves a little with the material.\n"
            "Punch: the tip is at least the natural radius and the sheet wraps\n"
            "it -- narrower V, more force, shorter flanges, a steadier radius.\n"
            "Die or punch: either, preferring a tip close to the natural radius.")
        form.addRow("Radius from:", self.radius_from)
        form.addRow(_note(
            "A die is paired with a bend only when its V-opening is in this range "
            "for the sheet thickness, and its angle is at least the margin "
            "tighter than the bend's included angle."))

        self.cut_clear = QDoubleSpinBox()
        self.cut_clear.setDecimals(1)
        self.cut_clear.setRange(0.0, 20.0)
        self.cut_clear.setSingleStep(0.5)
        self.cut_clear.setSuffix(" x t + R")
        self.cut_clear.setValue(settings.cut_clearance_t)
        form.addRow("Keep cuts clear of a bend by:", self.cut_clear)
        self.min_seg = QDoubleSpinBox()
        self.min_seg.setDecimals(1)
        self.min_seg.setRange(0.0, 20.0)
        self.min_seg.setSingleStep(0.5)
        self.min_seg.setSuffix(" x V")
        self.min_seg.setValue(settings.min_segment_v)
        form.addRow("Shortest bend segment:", self.min_seg)
        self.dxf_layers = QCheckBox("Flange dimensions and setup sketches in the DXF")
        self.dxf_layers.setChecked(bool(settings.dxf_drawing_layers))
        self.dxf_layers.setToolTip(
            "On their own layers (FLANGE_DIMS, TOOL_SECTIONS). Turn off for a\n"
            "DXF that goes straight to nesting software that imports every layer.")
        form.addRow("Sheet metal DXF:", self.dxf_layers)
        self.press = {}
        prow = QHBoxLayout()
        for key, label, lo, hi, tip in (
                ("press_bed_length_in", "bed", 12.0, 1000.0, "Bed length."),
                ("press_housing_gap_in", "between frames", 12.0, 1000.0,
                 "Distance between the side frames (housings)."),
                ("press_throat_depth_in", "throat", 0.0, 100.0,
                 "Throat depth: the gap in the side frames behind the tool line."),
                ("press_open_height_in", "open height", 2.0, 100.0,
                 "Open height: bed top to the ram with the ram fully up.")):
            spin = QDoubleSpinBox()
            spin.setDecimals(1)
            spin.setRange(lo, hi)
            spin.setSuffix(" in")
            spin.setValue(getattr(settings, key))
            spin.setToolTip(tip)
            self.press[key] = spin
            prow.addWidget(QLabel(label))
            prow.addWidget(spin)
        prow.addStretch(1)
        form.addRow("Press brake:", prow)
        form.addRow(_note(
            "A notch or cut edge closer than this to a bend zone is flagged, and "
            "a bend segment shorter than this many V-openings. The DXF drawing "
            "layers are on their own layers, so they can be switched off in CAD. "
            "The press is what the bend sequence checks the part against, with "
            "the punches and dies."))

        form.addRow(QLabel("<b>Machining stock allowances</b>"))
        self.pads = {}
        rows = (
            ("stock_length_pad_in", "Length:", "Added to the part's length (plate, bar and "
                                               "extrusion) for work-holding."),
            ("stock_width_pad_in", "Width:", "Added to the part's width (plate) for "
                                             "work-holding."),
            ("stock_thickness_pad_in", "Thickness:", "Added to the part's thickness (plate "
                                                     "over the sheet break) for cleanup."),
            ("stock_diameter_pad_in", "Bar diameter:", "Added to the part's diameter (round "
                                                       "bar) for cleanup."),
        )
        for key, label, tip in rows:
            spin = _inch_spin(getattr(settings, key), MAX_PAD_IN, tip=tip)
            form.addRow(label, spin)
            self.pads[key] = spin
        form.addRow(_note(
            "The recommended stock is the part plus these, rounded up to the "
            "next 1/4 in. Sheet (0.190 in thick or under) is used as-is."))

        form.addRow(QLabel("<b>Mesh files</b>"))
        self.mesh_units = QComboBox()
        for value, label in MESH_UNIT_LABELS:
            self.mesh_units.addItem(label, value)
        self.mesh_units.setCurrentIndex(max(0, self.mesh_units.findData(settings.mesh_units)))
        form.addRow("Units of STL, OBJ, PLY, OFF:", self.mesh_units)
        form.addRow(_note(
            "These files carry no units. 3MF, glTF and the exact formats (STEP, IGES) "
            "say their own and are not asked about."))

        # -- tabbed fixturing ------------------------------------------------
        page = QWidget()
        form = QFormLayout(page)
        tabs.addTab(page, "Tabbed fixturing")
        self.fixture_enabled = QCheckBox("Tab milled plate parts by default")
        self.fixture_enabled.setChecked(settings.fixture_enabled)
        self.fixture_enabled.setToolTip(
            "Each part can still be taken off tabs in Part Inputs > Fixturing.")
        form.addRow(self.fixture_enabled)
        form.addRow(_note(
            "The part is cut out of its plate with a channel round its outline, held "
            "to the frame of left-over stock by tabs. Thick enough plate stands on "
            "one edge in a 5-axis vise and is done in one operation, turned 180 "
            "degrees between sides; thinner or taller plate lies flat for two "
            "operations, the second facing the floor off."))
        self.fx = {}

        def add(key, label, high, step=0.125, decimals=3, tip="", suffix=" in"):
            spin = _inch_spin(getattr(settings, key), high, step, decimals, tip, suffix)
            form.addRow(label, spin)
            self.fx[key] = spin

        form.addRow(QLabel("<b>Tabs</b>"))
        add("tab_height_in", "Tab height:", 1.0, 0.010,
            tip="Through the thickness. Each tab is centered where the part's wall "
                "reaches the outline at its spot.")
        add("tab_width_in", "Tab width:", 2.0, 0.0625, tip="Along the part's edge.")
        add("tab_spacing_in", "One tab per:", 100.0, 0.5, decimals=2,
            tip="Of outline. Tabs go on straight edges, away from corners and arcs.")
        self.min_tabs = QSpinBox()
        self.min_tabs.setRange(1, 50)
        self.min_tabs.setValue(int(settings.min_tabs))
        form.addRow("At least:", self.min_tabs)

        form.addRow(QLabel("<b>Channel width (the profiling cutter)</b>"))
        add("channel_depth_1_in", "Cut from one side up to:", 12.0, 0.125,
            tip="Standing in the vise each side cuts half the thickness; flat, the "
                "whole thickness.")
        add("channel_width_1_in", "    width:", 2.0, 0.0625)
        add("channel_depth_2_in", "Up to:", 12.0, 0.125)
        add("channel_width_2_in", "    width:", 2.0, 0.0625)
        add("channel_width_3_in", "Deeper:", 2.0, 0.0625)

        form.addRow(QLabel("<b>Stock and vise</b>"))
        add("min_frame_in", "Frame outside the channel, at least:", 6.0,
            tip="The recommended plate grows (to the next 1/4 in) where it would be "
                "thinner.")
        add("vise_grip_in", "Vise grip on the clamped edge:", 3.0, 0.0625)
        add("vise_clearance_in", "Clearance above the jaws:", 6.0, 0.0625,
            tip="So the holder clears the vise; the clamped edge grows by grip plus "
                "clearance beyond the frame.")
        add("vertical_min_thickness_in", "Stand on edge from:", 12.0, 0.0625,
            tip="Thinner plate lies flat for two operations.")
        add("max_stickout_ratio", "Stick-out above the jaws, at most:", 100.0, 0.5,
            decimals=1, suffix=" x thickness",
            tip="A blank sticking out further than this lies flat instead: tall, thin "
                "plate chatters on edge.")

        shop = settings_path().parent
        srow = QHBoxLayout()
        srow.addWidget(_note(
            f"Saved in your shop folder, {shop}, with the tuning library, the "
            f"punches and dies and your custom extrusions. To update or move to "
            f"another PC, copy that one folder."), 1)
        open_shop = QPushButton("Open folder")
        open_shop.clicked.connect(lambda: _open_folder(shop))
        srow.addWidget(open_shop)
        outer.addLayout(srow)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def _edit_measured(self) -> None:
        dlg = MeasuredSpringbackDialog(self._measured, self)
        if dlg.exec() == QDialog.Accepted:
            self._measured = dlg.values()

    def apply_to(self, settings: Settings) -> None:
        """Copy what was entered into `settings`."""
        settings.sheet_cutoff_in = float(self.cutoff.value())
        settings.bend_radius_tol_in = float(self.bend_tol.value())
        lo, hi = sorted((float(self.vt_min.value()), float(self.vt_max.value())))
        settings.die_vt_min, settings.die_vt_max = lo, hi
        settings.die_vt_pref = min(max(float(self.vt_pref.value()), lo), hi)
        settings.springback_deg = float(self.springback.value())
        settings.springback_auto = self.springback_auto.isChecked()
        settings.springback_measured = dict(self._measured)
        settings.sharp_tip_t = float(self.sharp_tip.value())
        settings.radius_from = str(self.radius_from.currentData())
        settings.cut_clearance_t = float(self.cut_clear.value())
        settings.min_segment_v = float(self.min_seg.value())
        settings.dxf_drawing_layers = self.dxf_layers.isChecked()
        for key, spin in self.press.items():
            setattr(settings, key, float(spin.value()))
        for key, spin in {**self.pads, **self.fx}.items():
            setattr(settings, key, float(spin.value()))
        settings.min_tabs = int(self.min_tabs.value())
        settings.fixture_enabled = self.fixture_enabled.isChecked()
        settings.mesh_units = str(self.mesh_units.currentData())
        settings.default_units = str(self.default_units.currentData())
        if settings.channel_depth_2_in <= settings.channel_depth_1_in:
            settings.channel_depth_2_in = settings.channel_depth_1_in + 0.125


class MeasuredSpringbackDialog(QDialog):
    """The shop's measured springback for a 90° bend, by sheet material.
    Blank is the estimate, shown beside it at R = 1.5t for reference."""

    def __init__(self, measured: dict, parent=None):
        super().__init__(parent)
        from .smt.materials import MATERIALS
        from .smt.springback import estimate

        self.setWindowTitle("Measured springback")
        lay = QVBoxLayout(self)
        lay.addWidget(_note(
            "Degrees a 90° air bend opens when the punch lifts, as measured on "
            "your press. Leave blank to use the estimate; a value here wins "
            "over it, scaled by the bend angle for other angles."))
        self.table = QTableWidget(len(MATERIALS), 3)
        self.table.setHorizontalHeaderLabels(
            ["Material", "Estimate at R 1.5t (deg)", "Measured (deg)"])
        self.table.verticalHeader().setVisible(False)
        self._names = sorted(MATERIALS)
        for row, name in enumerate(self._names):
            item = QTableWidgetItem(name)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, item)
            sb = estimate(MATERIALS[name], 1.0, 1.5, 90.0)
            est = QTableWidgetItem("" if sb is None else f"{sb.angle_deg:.1f}")
            est.setFlags(est.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 1, est)
            v = measured.get(name)
            self.table.setItem(row, 2, QTableWidgetItem("" if v is None else f"{v:g}"))
        self.table.resizeColumnsToContents()
        self.table.setMinimumSize(520, 420)
        lay.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def values(self) -> dict:
        out = {}
        for row, name in enumerate(self._names):
            item = self.table.item(row, 2)
            raw = (item.text() if item is not None else "").strip()
            try:
                v = float(raw)
            except ValueError:
                continue
            if 0.0 <= v <= 30.0:
                out[name] = v
        return out


class BodyDialog(QDialog):
    """Which body of a multi-body file to analyze: one part on its own, or
    the whole file."""

    def __init__(self, file_name: str, bodies: list[dict], parent=None):
        from PySide6.QtWidgets import QListWidget, QListWidgetItem, QSplitter

        from . import body_preview as bp

        super().__init__(parent)
        self.setWindowTitle("Choose a body")
        lay = QVBoxLayout(self)
        text = QLabel(f"<b>{file_name}</b> holds {len(bodies)} bodies. Which one should "
                      f"be estimated? A single part is classified (sheet metal or "
                      f"machined) and analyzed on its own.")
        text.setWordWrap(True)
        lay.addWidget(text)
        self.list = QListWidget()
        self.list.addItem(QListWidgetItem(f"All {len(bodies)} bodies (the whole file)"))
        for i, b in enumerate(bodies):
            ext = " x ".join(f"{e / 25.4:.3f}" for e in b["extents_mm"])
            item = QListWidgetItem(
                f"{b['name']}  --  {ext} in, {b['volume_mm3'] / 25.4 ** 3:.3f} in³")
            self.list.addItem(item)

        # Every body in 3D, where the file puts it: the chosen one solid,
        # the rest as glass. Without the meshes (or a 3D view), the list alone.
        self.preview = None
        if bp.has_preview(bodies):
            try:
                self.preview = bp.BodyPreview(bodies, self)
            except Exception:  # noqa: BLE001 -- no 3D: the list still works
                self.preview = None
        if self.preview is not None:
            for i in range(len(bodies)):
                self.list.item(i + 1).setIcon(bp.swatch(bp.body_color(i)))
            self.preview.bodyClicked.connect(lambda i: self.list.setCurrentRow(i + 1))
            self.list.currentRowChanged.connect(
                lambda row: self.preview.set_selected(None if row <= 0 else row - 1))
            split = QSplitter(Qt.Horizontal)
            split.addWidget(self.list)
            split.addWidget(self.preview)
            split.setStretchFactor(0, 2)
            split.setStretchFactor(1, 3)
            split.setSizes([380, 620])
            lay.addWidget(split, 1)
            self.resize(1060, 620)
        else:
            lay.addWidget(self.list, 1)
            self.resize(520, 360)
        # The biggest body is the likeliest part.
        biggest = max(range(len(bodies)), key=lambda i: bodies[i]["volume_mm3"]) if bodies else -1
        self.list.setCurrentRow(biggest + 1)
        self.list.itemDoubleClicked.connect(lambda _item: self.accept())
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def done(self, result: int) -> None:  # noqa: D401 -- Qt override
        if self.preview is not None:
            self.preview.close_view()
        super().done(result)

    def chosen(self) -> int | None:
        """The body index chosen, or None for the whole file."""
        row = self.list.currentRow()
        return None if row <= 0 else row - 1

    @classmethod
    def choose(cls, parent, file_name: str, bodies: list[dict]):
        """Ask. None when canceled, else (index,) -- index None for the
        whole file (in a tuple, so it is not mistaken for canceling)."""
        dlg = cls(file_name, bodies, parent)
        try:
            if dlg.exec() != QDialog.Accepted:
                return None
            return (dlg.chosen(),)
        finally:
            if dlg.preview is not None:
                dlg.preview.close_view()


class UnifiedWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(__appname__)
        self.resize(1500, 950)
        self.setAcceptDrops(True)

        self.settings = Settings.load()
        self.settings.apply()       # the stock allowances, before any part opens
        self.path: Path | None = None
        self.detected: Classification | None = None
        self.mode: str | None = None
        self._loaded_into: dict[str, Path | None] = {SHEET: None, MACHINED: None}
        self._future = None
        self._pending_path: Path | None = None
        self._pool: cf.ProcessPoolExecutor | None = None
        self._last_dir = ""
        self._export_runner = None
        # The file opened, its bodies, and the one analyzed (None: all of them).
        self.source_path: Path | None = None
        self._bodies: list[dict] = []
        self._body: int | None = None
        self._units = None
        self._stage = "classify"        # what the pending future is doing

        self._poll = QTimer(self)
        self._poll.setInterval(80)
        self._poll.timeout.connect(self._check_classification)

        self._build()
        self._warm_pool()

    # -- construction -----------------------------------------------------

    def _build(self) -> None:
        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 4, 6, 0)
        outer.setSpacing(4)

        # Row 1: the two features of the tool, as tabs. Clicking the other
        # tab while a part is open is the override: the same file opens there.
        top = QHBoxLayout()
        self.mode_tabs = QTabBar()
        self.mode_tabs.setObjectName("modeTabs")
        self.mode_tabs.setDrawBase(False)
        self.mode_tabs.setExpanding(False)
        self.mode_tabs.addTab("Sheet Metal")
        self.mode_tabs.addTab("Machining")
        self.mode_tabs.setTabToolTip(0, "Flat pattern, bend table, DXF export.")
        self.mode_tabs.setTabToolTip(1, "Geometry features, stock, cycle-time estimate "
                                        "(mill or turn-mill).")
        self.mode_tabs.tabBarClicked.connect(self._tab_clicked)
        top.addWidget(self.mode_tabs)
        top.addSpacing(10)

        self.btn_open = QPushButton("Open...")
        self.btn_open.setObjectName("primary")
        self.btn_open.setMinimumHeight(30)
        self.btn_open.clicked.connect(self.open_dialog)
        top.addWidget(self.btn_open)

        self.lbl_file = QLabel("No file open")
        self.lbl_file.setStyleSheet("font-weight:600; padding:0 8px;")
        top.addWidget(self.lbl_file)

        # Shown for a file of several bodies: which one is analyzed.
        self.body_combo = QComboBox()
        self.body_combo.setToolTip("This file holds several bodies: the one analyzed.\n"
                                   "Pick a single part to estimate it on its own.")
        self.body_combo.setMinimumWidth(180)
        self.body_combo.activated.connect(self._body_picked)
        self.body_combo.hide()
        top.addWidget(self.body_combo)

        self.banner = QLabel("Open a 3D file (STEP, IGES, STL, OBJ, ...). It is "
                             "checked automatically and opened on the right tab.")
        self.banner.setStyleSheet(BANNER_STYLE[None])
        self.banner.setWordWrap(True)
        top.addWidget(self.banner, 1)

        self.btn_settings = QPushButton("Settings...")
        self.btn_settings.clicked.connect(self.edit_settings)
        top.addWidget(self.btn_settings)
        outer.addLayout(top)

        self.stack = QStackedWidget()

        from .smt.gui.app import MainWindow as SheetWindow

        self.sheet = SheetWindow()
        self._embed(self.sheet)
        self.sheet.btn_open.hide()
        self.sheet.menuBar().clear()
        self.sheet.menuBar().hide()
        self.sheet.flatForMachining.connect(self._open_machined_flat)
        self.stack.addWidget(self.sheet)

        from .machining.ui.main_window import MainWindow as MachWindow

        self.mach = MachWindow()
        self._embed(self.mach)
        self.mach.open_button.hide()
        self.mach.fileOpened.connect(self._opened_from_library)
        self.stack.addWidget(self.mach)

        outer.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self._menu()
        self.apply_default_units()
        self.sheet.set_tooling_rules(**self.settings.tooling_rules())
        self.sheet.set_check_rules(**self.settings.check_rules())

    def apply_default_units(self) -> None:
        """Both tabs on the units in Settings. The sheet metal tab used to
        follow the file, so a part drawn in mm came up in mm."""
        unit = self.settings.default_units
        self.mach.unit_combo.setCurrentText(unit)
        self.sheet.controls.units.setCurrentText("inch" if unit == "in" else "mm")

    def _tab_clicked(self, index: int) -> None:
        if index < 0:
            return
        kind = TAB_INDEX[index]
        if self.path is None:
            self.stack.setCurrentIndex(PAGE_SHEET if kind == SHEET else PAGE_MACHINED)
            self.mode = kind
            return
        if self._future is not None:
            return
        self.set_mode(kind, user=True)

    @staticmethod
    def _embed(win: QMainWindow) -> None:
        win.setWindowFlags(Qt.Widget)

    def _menu(self) -> None:
        m = self.menuBar().addMenu("&File")
        a = QAction("&Open...", self)
        a.setShortcut(QKeySequence.Open)
        a.triggered.connect(self.open_dialog)
        m.addAction(a)
        x = QAction("Export as &STEP...", self)
        x.setToolTip("Save the open part as a STEP file (a mesh is written as "
                     "tessellated STEP).")
        x.triggered.connect(self.export_step)
        m.addAction(x)
        self.act_export_step = x
        e = QAction("&Export flat pattern (sheet metal)...", self)
        e.setShortcut("Ctrl+E")
        e.triggered.connect(self._export_sheet)
        m.addAction(e)
        m.addSeparator()
        t = QAction("Shop &tuning...", self)
        t.setToolTip("The library of measured parts the machining estimate is fitted to.")
        t.triggered.connect(self._open_tuning)
        m.addAction(t)
        s = QAction("&Settings...", self)
        s.triggered.connect(self.edit_settings)
        m.addAction(s)
        m.addSeparator()
        q = QAction("&Quit", self)
        q.setShortcut(QKeySequence.Quit)
        q.triggered.connect(self.close)
        m.addAction(q)
        h = self.menuBar().addMenu("&Help")
        spec = QAction("&System specification (PDF)", self)
        spec.setToolTip("How the tool works and how the cycle time is calculated.")
        spec.triggered.connect(self.open_spec)
        h.addAction(spec)
        about = QAction("&About", self)
        about.triggered.connect(self._about)
        h.addAction(about)

    # -- classification process --------------------------------------------

    def _warm_pool(self) -> None:
        """Start the classifier process now, so the first file opens quickly."""
        try:
            self._pool = cf.ProcessPoolExecutor(
                max_workers=1, mp_context=mp.get_context("spawn"))
            self._pool.submit(_warm_child)
        except Exception:  # noqa: BLE001 -- fall back to in-process
            self._pool = None

    # -- opening -------------------------------------------------------------

    def open_dialog(self) -> None:
        from . import cadio

        path, _f = QFileDialog.getOpenFileName(
            self, "Open 3D file", self._last_dir, cadio.dialog_filter())
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path) -> None:
        from .ui_common import ask_mesh_units

        path = Path(path)
        if self._future is not None:
            return  # one at a time; the button is disabled while classifying
        # A mesh with no units is asked about now, before anything is read.
        ok, units = ask_mesh_units(self, path, self.settings)
        if not ok:
            return
        self._last_dir = str(path.parent)
        self.source_path = path
        self._units = units
        self._bodies = []
        self._body = None
        self.body_combo.hide()
        self.path = path
        self._show_file()
        self._busy(True)
        # First: how many bodies? Several, and you pick the one to analyze.
        self._show_banner(None, f"Reading {path.name}...")
        self._submit("bodies", list_bodies_to_dicts, str(path), units)

    # -- the steps of opening, each in the worker process -------------------

    def _busy(self, busy: bool) -> None:
        self.mode_tabs.setEnabled(not busy)
        self.btn_open.setEnabled(not busy)
        self.body_combo.setEnabled(not busy)
        if busy:
            QApplication.setOverrideCursor(Qt.BusyCursor)
        else:
            QApplication.restoreOverrideCursor()

    def _submit(self, stage: str, fn, *args) -> None:
        """Run fn(*args) in the worker process (here, if there is none) and
        hand the result to _step_done."""
        if self._pool is not None:
            try:
                self._future = self._pool.submit(fn, *args)
                self._stage = stage
                self._pending_path = self.path
                self._poll.start()
                return
            except Exception:  # noqa: BLE001 -- pool broke; do it here
                self._pool = None
        try:
            result = fn(*args)
        except Exception as exc:  # noqa: BLE001
            self._step_done(stage, None, exc)
        else:
            self._step_done(stage, result, None)

    def _check_classification(self) -> None:
        fut = self._future
        if fut is None or not fut.done():
            return
        self._poll.stop()
        self._future = None
        stage, self._stage = self._stage, "classify"
        try:
            result = fut.result()
        except Exception as exc:  # noqa: BLE001
            # A dead pool (e.g. the kernel crashed on this file) is replaced.
            if isinstance(exc, cf.process.BrokenProcessPool):
                self._warm_pool()
            self._step_done(stage, None, exc)
        else:
            self._step_done(stage, result, None)

    def _step_done(self, stage: str, result, exc) -> None:
        if stage == "bodies":
            # Unreadable: classification says why. One body: nothing to pick.
            self._bodies = list(result or []) if exc is None else []
            if len(self._bodies) <= 1:
                self._classify(self.source_path)
                return
            self._fill_body_combo()
            QApplication.restoreOverrideCursor()
            choice = BodyDialog.choose(self, self.source_path.name, self._bodies)
            QApplication.setOverrideCursor(Qt.BusyCursor)
            if choice is None:                          # canceled: open nothing
                self._busy(False)
                self.path = self.source_path = None
                self.body_combo.hide()
                self.lbl_file.setText("No file open")
                self.setWindowTitle(__appname__)
                self._show_banner(None, "Opening canceled.")
                return
            self._use_body(choice[0])
        elif stage == "extract":
            if exc is not None:
                self._body = None
                self.body_combo.setCurrentIndex(0)
                self._classify(self.source_path, note=f"The body could not be taken out "
                                                      f"({exc}); the whole file is used.")
                return
            self._classify(Path(result))
        else:
            path = self._pending_path
            try:
                c = from_dict(result) if exc is None else None
            except Exception as exc2:  # noqa: BLE001
                c, exc = None, exc2
            self._classified(path, c, exc)

    def _use_body(self, index: int | None) -> None:
        """Analyze body `index` of the open file (None: the whole file)."""
        self._body = index
        self.body_combo.setCurrentIndex(0 if index is None else index + 1)
        if index is None:
            self.mach.set_mesh_units(self._units)
            self._classify(self.source_path)
            return
        self._show_banner(None, f"Taking {self._bodies[index]['name']} out of "
                                f"{self.source_path.name}...")
        self._submit("extract", extract_body, str(self.source_path), index, self._units)

    def _classify(self, path: Path, note: str = "") -> None:
        """Classify `path` (the file, or one body of it) and open it."""
        from . import cadio

        path = Path(path)
        # A body taken out of a mesh is written in millimeters.
        same = self.source_path is None or path == self.source_path
        self.mach.set_mesh_units(self._units if same else
                                 ("mm" if cadio.kind_of(path) == cadio.MESH else None))
        self.path = path
        self.detected = None
        self._loaded_into = {SHEET: None, MACHINED: None}
        self._note = note
        self._show_file()
        self._show_banner(None, f"Checking whether {self._display_name()} is sheet metal...")
        self._submit("classify", classify_to_dict, str(path), self.settings.sheet_cutoff_in)

    def _display_name(self) -> str:
        src = self.source_path or self.path
        if src is None:
            return ""
        if self._body is not None and self._body < len(self._bodies):
            return f"{src.name} : {self._bodies[self._body]['name']}"
        return src.name

    def _show_file(self) -> None:
        name = self._display_name()
        self.lbl_file.setText(name)
        self.setWindowTitle(f"{__appname__} -- {name}")

    def _fill_body_combo(self) -> None:
        c = self.body_combo
        c.blockSignals(True)
        c.clear()
        c.addItem(f"All {len(self._bodies)} bodies")
        for b in self._bodies:
            c.addItem(b["name"])
        c.blockSignals(False)
        c.show()

    def _body_picked(self, row: int) -> None:
        """Another body chosen in the top bar."""
        index = None if row <= 0 else row - 1
        if self._future is not None or index == self._body or self.source_path is None:
            return
        self._busy(True)
        self._use_body(index)

    def _classified(self, path, c: Classification | None, exc) -> None:
        self._busy(False)
        note = getattr(self, "_note", "")
        self._note = ""
        if c is None:
            # Could not classify: the machining side reads almost anything,
            # so default there and say why.
            self.detected = None
            self._show_banner(MACHINED, f"Could not classify ({type(exc).__name__}: {exc}). "
                                        f"Opened on the Machining tab -- click Sheet Metal "
                                        f"to try it there.")
            self.set_mode(MACHINED, user=False)
        else:
            self.detected = c
            self.set_mode(c.kind, user=False)
        if note:
            self.banner.setText(f"{self.banner.text()} {note}")

    def set_mode(self, kind: str, user: bool) -> None:
        if self.path is None:
            return
        self.mode = kind
        self.mode_tabs.blockSignals(True)
        self.mode_tabs.setCurrentIndex(PAGE_SHEET if kind == SHEET else PAGE_MACHINED)
        self.mode_tabs.blockSignals(False)
        self.stack.setCurrentIndex(PAGE_SHEET if kind == SHEET else PAGE_MACHINED)

        if self.detected is not None:
            if kind == self.detected.kind:
                self._show_banner(kind, self.detected.reason)
            else:
                self._show_banner(kind, f"Opened on the {TAB_NAME[kind]} tab by hand. "
                                        f"Detected: {self.detected.reason}")
        elif user:
            self._show_banner(kind, f"Opened on the {TAB_NAME[kind]} tab by hand.")

        if self._loaded_into.get(kind) != self.path:
            self._loaded_into[kind] = self.path
            if kind == SHEET:
                self.sheet.opts.sheet_face = None
                try:
                    self.sheet.view3d.set_highlight(None)
                except Exception:  # noqa: BLE001
                    pass
                self.sheet.load(self.path)
            else:
                self.mach._load_and_process(str(self.path))

    def _open_tuning(self) -> None:
        self.mach.open_tuning()

    def _opened_from_library(self, path: str) -> None:
        """The tuning library opened a part straight into the Machining tab."""
        p = Path(path)
        self.path = self.source_path = p
        self._bodies, self._body = [], None
        self.body_combo.hide()
        self.detected = None
        self._loaded_into = {SHEET: None, MACHINED: p}
        self.lbl_file.setText(p.name)
        self.setWindowTitle(f"{__appname__} -- {p.name}")
        self.mode = MACHINED
        self.mode_tabs.blockSignals(True)
        self.mode_tabs.setCurrentIndex(PAGE_MACHINED)
        self.mode_tabs.blockSignals(False)
        self.stack.setCurrentIndex(PAGE_MACHINED)
        self._show_banner(MACHINED, "Opened from the shop tuning library, with its saved inputs.")

    def _open_machined_flat(self, path, summary: str, material: str) -> None:
        """"Machine flat..." on the Sheet Metal tab wrote the flat, relieved
        for the cutter: open it on the Machining tab, in the same material.
        Not classified first -- a flat blank would read as sheet metal."""
        p = Path(path)
        if self._future is not None:
            return
        self.path = self.source_path = p
        self._bodies, self._body = [], None
        self.body_combo.hide()
        self.detected = None
        self._loaded_into = {SHEET: None, MACHINED: p}
        self.lbl_file.setText(p.name)
        self.setWindowTitle(f"{__appname__} -- {p.name}")
        self.mode = MACHINED
        self.mode_tabs.blockSignals(True)
        self.mode_tabs.setCurrentIndex(PAGE_MACHINED)
        self.mode_tabs.blockSignals(False)
        self.stack.setCurrentIndex(PAGE_MACHINED)
        if material:
            self.mach.material_combo.setCurrentText(material)
        self.mach.set_mesh_units(None)
        self.mach._load_and_process(str(p))
        self._show_banner(MACHINED, f"The flat pattern, to machine: {summary}")

    def _show_banner(self, kind, text: str) -> None:
        self.banner.setStyleSheet(BANNER_STYLE.get(kind, BANNER_STYLE[None]))
        prefix = f"<b>{KIND_LABEL[kind]}</b> &nbsp;" if kind else ""
        self.banner.setText(prefix + text)

    # -- misc ------------------------------------------------------------------

    def _export_sheet(self) -> None:
        if self.mode == SHEET and self.sheet.btn_export.isEnabled():
            self.sheet.export()
        else:
            QMessageBox.information(self, "Export", "Flat-pattern export is for sheet "
                                                    "metal parts. Open one first.")

    def edit_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec() != QDialog.Accepted:
            return
        old_cutoff = self.settings.sheet_cutoff_in
        old_units = self.settings.default_units
        old = (self.settings.stock_allowances(), self.settings.fixture())
        dlg.apply_to(self.settings)
        try:
            self.settings.save()
        except OSError as exc:
            QMessageBox.warning(self, "Settings", f"Could not save settings: {exc}")
        if (self.settings.stock_allowances(), self.settings.fixture()) != old:
            self.settings.apply()
            self.mach.refresh_stock_allowances()
            self.sheet.refresh_stock_allowances()
        if self.settings.default_units != old_units:
            self.apply_default_units()
        self.sheet.set_tooling_rules(**self.settings.tooling_rules())
        self.sheet.set_check_rules(**self.settings.check_rules())
        if (self.path is not None and self._future is None
                and self.settings.sheet_cutoff_in != old_cutoff):
            if QMessageBox.question(
                    self, "Settings", "Re-check the open part with the new cutoff?"
            ) == QMessageBox.Yes:
                # The same file and body: not asked again which body.
                self._busy(True)
                self._classify(self.path)

    def open_spec(self) -> None:
        """Open the system specification that ships beside the launcher."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from .settings import tool_dir

        pdf = tool_dir() / SPEC_FILE
        if not pdf.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(pdf))):
            QMessageBox.information(
                self, "System specification",
                f"{SPEC_FILE} should be in the tool's folder:\n{tool_dir()}")

    def _about(self) -> None:
        QMessageBox.information(
            self, f"About {__appname__}",
            f"{__appname__} {__version__}\n\n"
            "Sheet metal tool (from SMTv13) and machining cycle-time estimator "
            "(from STEP Estimator v2.5) in one window.\n\n"
            "Runs entirely on this computer. No network connection is made at runtime.")

    def export_step(self) -> None:
        """Save the open part as STEP, whatever it was opened from. Runs in
        a worker process (a big mesh takes a while)."""
        from .machining.ui.proc_workers import AnalysisRunner

        if self.path is None:
            QMessageBox.information(self, "Export as STEP", "Open a part first.")
            return
        src = self.path
        same = src.suffix.lower() in (".step", ".stp")
        default = src.with_name(f"{src.stem}{'_export' if same else ''}.step")
        out, _f = QFileDialog.getSaveFileName(self, "Export as STEP", str(default),
                                              "STEP files (*.step *.stp)")
        if not out:
            return
        runner = AnalysisRunner(self)
        runner.progress.connect(self.statusBar().showMessage)
        runner.finished.connect(self._step_exported)
        runner.failed.connect(lambda title, msg: QMessageBox.warning(
            self, "Export as STEP", f"{title}\n\n{msg.splitlines()[0] if msg else ''}"))
        runner.done.connect(lambda: self.act_export_step.setEnabled(True))
        self._export_runner = runner
        self.act_export_step.setEnabled(False)
        runner.start_step_export(str(src), out, self.mach._mesh_units)

    def _step_exported(self, info: dict) -> None:
        text = f"Wrote {Path(info['path']).name}."
        notes = [n for n in info.get("notes") or [] if "carry no units" not in n]
        self.statusBar().showMessage(" ".join([text, *notes]), 12000)

    def dragEnterEvent(self, event):  # noqa: N802
        from . import cadio

        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if any(cadio.is_supported(u.toLocalFile()) for u in urls):
            event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802
        from . import cadio

        for u in event.mimeData().urls():
            p = u.toLocalFile()
            if cadio.is_supported(p):
                self.open_path(Path(p))
                break

    def closeEvent(self, event):  # noqa: N802
        self._poll.stop()
        if self._export_runner is not None:
            self._export_runner.cancel()
        for w in (self.sheet, self.mach):
            try:
                w.close()
            except Exception:  # noqa: BLE001
                pass
        if self._pool is not None:
            try:
                self._pool.shutdown(wait=False, cancel_futures=True)
            except Exception:  # noqa: BLE001
                pass
        super().closeEvent(event)


def _warm_child() -> bool:
    """Import the kernel in the classifier process ahead of the first file."""
    import OCP.STEPControl  # noqa: F401

    from . import classify  # noqa: F401

    return True


def run(path: Path | None = None) -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName(__appname__)
    from . import theme

    theme.apply(app)
    from .ui_common import install_wheel_guard

    install_wheel_guard(app)      # no input anywhere changes under the wheel
    win = UnifiedWindow()
    win.show()
    if path is not None:
        QTimer.singleShot(150, lambda: win.open_path(Path(path)))
    return app.exec()
