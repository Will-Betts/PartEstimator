"""Making the warnings hard to miss, and the drawing visible on the flat.

    WarningBanner   a red (errors) or amber (cautions only) bar over the view
                    with the counts; click it to see them
    FindingsTable   the Notes tab: one row per finding, ERROR / CAUTION
                    colored, errors first, then notes; click one to go to it
    build_overlay   what the 3D view draws over the flat: bend lines, flange
                    dimensions, the tooling at each bend and the setup
                    sketches (drawing.py), and a ring at every finding

Colors are shared so a warning looks the same in every place it shows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
)

from ..checks import BEND_WIDE, ERROR, counts

ERROR_RGB = (0.80, 0.10, 0.10)
CAUTION_RGB = (0.93, 0.55, 0.00)
ERROR_HEX, CAUTION_HEX = "#c81a1a", "#e08a00"
ERROR_TINT, CAUTION_TINT = "#fde3e3", "#fff1d6"

DIM_RGB = (0.00, 0.42, 0.52)
TOOL_RGB = (0.05, 0.45, 0.15)
SECTION_RGB = (0.62, 0.10, 0.62)
UP_RGB = (0.75, 0.15, 0.15)
DOWN_RGB = (0.15, 0.30, 0.75)


def severity_rgb(sev: str):
    return ERROR_RGB if sev == ERROR else CAUTION_RGB


def severity_hex(sev: str) -> str:
    return ERROR_HEX if sev == ERROR else CAUTION_HEX


def severity_tint(sev: str) -> str:
    return ERROR_TINT if sev == ERROR else CAUTION_TINT


def worst(findings) -> str | None:
    if not findings:
        return None
    return ERROR if any(f.severity == ERROR for f in findings) else "caution"


# ---------------------------------------------------------------------------
# banner
# ---------------------------------------------------------------------------


class WarningBanner(QFrame):
    """'2 errors, 3 cautions -- the part cannot be made as drawn.  [Show]'"""

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 5, 6, 5)
        self.icon = QLabel()
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.button = QPushButton("Show")
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.clicked.connect(self.clicked)
        lay.addWidget(self.icon)
        lay.addWidget(self.text, 1)
        lay.addWidget(self.button)
        self.setCursor(Qt.PointingHandCursor)
        self.setVisible(False)

    def show_findings(self, findings) -> None:
        e, c = counts(findings)
        if not e and not c:
            self.setVisible(False)
            return
        parts = []
        if e:
            parts.append(f"{e} error{'s' if e != 1 else ''}")
        if c:
            parts.append(f"{c} caution{'s' if c != 1 else ''}")
        what = ("the part cannot be made as drawn, or will crack or tear"
                if e else "check these before release")
        color = ERROR_HEX if e else CAUTION_HEX
        self.icon.setText("⛔" if e else "⚠")
        self.text.setText(f"<b>{', '.join(parts)}</b> -- {what}.")
        self.setStyleSheet(
            f"WarningBanner {{ background:{color}; border-radius:4px; }}"
            f"QLabel {{ color:white; font-size:13px; }}"
            f"QPushButton {{ color:{color}; background:white; border:none;"
            f" border-radius:3px; padding:3px 12px; font-weight:bold; }}")
        self.setVisible(True)

    def mousePressEvent(self, event) -> None:  # noqa: N802 -- Qt override
        self.clicked.emit()
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# Notes tab
# ---------------------------------------------------------------------------


class FindingsTable(QTableWidget):
    """Findings by severity, then notes. `activated` carries the finding."""

    activated = Signal(object)

    def __init__(self, parent=None):
        super().__init__(0, 2, parent)
        self.setHorizontalHeaderLabels(["", "Message"])
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setWordWrap(True)
        self.horizontalHeader().setStretchLastSection(True)
        self._rows: list = []
        self.cellClicked.connect(self._clicked)

    def show_findings(self, findings, notes=()) -> None:
        rows = [(f.severity, f.text, f) for f in findings]
        rows += [("note", n, None) for n in notes]
        if not rows:
            rows = [("", "Nothing to report.", None)]
        self._rows = rows
        self.setRowCount(len(rows))
        for i, (sev, text, f) in enumerate(rows):
            tag = {"error": "ERROR", "caution": "CAUTION"}.get(sev, sev)
            a = QTableWidgetItem(tag)
            b = QTableWidgetItem(text)
            b.setToolTip(text)
            if sev in ("error", "caution"):
                a.setForeground(QBrush(QColor("white")))
                a.setBackground(QBrush(QColor(severity_hex(sev))))
                font = a.font()
                font.setBold(True)
                a.setFont(font)
                b.setBackground(QBrush(QColor(severity_tint(sev))))
                b.setForeground(QBrush(QColor("#222")))
                if f is not None and (f.bends or f.xy is not None):
                    b.setToolTip(text + "\n\nClick to show it on the part.")
            a.setTextAlignment(Qt.AlignCenter)
            self.setItem(i, 0, a)
            self.setItem(i, 1, b)
        self.setColumnWidth(0, 78)
        self.resizeRowsToContents()

    def finding(self, row: int):
        return self._rows[row][2] if 0 <= row < len(self._rows) else None

    def _clicked(self, row: int, _col: int) -> None:
        f = self.finding(row)
        if f is not None:
            self.activated.emit(f)


# ---------------------------------------------------------------------------
# overlay on the flat
# ---------------------------------------------------------------------------


@dataclass
class OverlayLine:
    pts: np.ndarray
    rgb: tuple
    width: float = 1.5
    always: bool = False      # shown even with the drawing switched off


@dataclass
class OverlayLabel:
    xy: tuple
    text: str
    rgb: tuple
    size: int = 11
    bold: bool = False
    always: bool = False


@dataclass
class Overlay:
    lines: list[OverlayLine] = field(default_factory=list)
    labels: list[OverlayLabel] = field(default_factory=list)
    lift: float = 0.05        # mm above the flat's top face


def _ring(xy, r, n=40) -> np.ndarray:
    t = np.linspace(0.0, 2 * math.pi, n)
    return np.column_stack([xy[0] + r * np.cos(t), xy[1] + r * np.sin(t)])


GRAIN_RGB = (0.15, 0.15, 0.15)


def grain_arrow(flat, grain_deg) -> tuple[list[OverlayLine], list[OverlayLabel]]:
    """The rolling direction, as an arrow off the flat's lower-left corner,
    drawn whether the drawing is on or not. Nothing when the grain is
    unconstrained."""
    if grain_deg is None:
        return [], []
    span = float(max(flat.width, flat.height, 1.0))
    a = math.radians(grain_deg)
    d = np.array([math.cos(a), math.sin(a)])
    n = np.array([-d[1], d[0]])
    base = np.asarray(flat.bbox_min, float)[:2] + np.array([-0.25, -0.10]) * span
    tip = base + d * 0.18 * span
    head = 0.035 * span
    lines = [OverlayLine(np.vstack([base, tip]), GRAIN_RGB, 2.5, always=True),
             OverlayLine(np.vstack([tip - d * head + n * head * 0.5, tip,
                                    tip - d * head - n * head * 0.5]),
                         GRAIN_RGB, 2.5, always=True)]
    label = OverlayLabel((float(base[0]), float(base[1] - 0.04 * span)),
                         f"GRAIN {grain_deg:g}°", GRAIN_RGB, 12, True, always=True)
    return lines, [label]


def build_overlay(part, flat, findings, unit, focus=None, grain_deg=None) -> Overlay:
    """Everything drawn over the flat. `focus` is a finding to ring larger;
    `grain_deg` the rolling direction, or None when unconstrained."""
    from ..drawing import bend_frames, flange_dimensions, place_sections, sections, tool_labels

    ov = Overlay(lift=max(0.02 * part.thickness, 0.02))
    flagged: dict[int, str] = {}
    for f in findings:
        for b in f.bends:
            if flagged.get(b) != ERROR:
                flagged[b] = f.severity

    for fr in bend_frames(part, flat):
        b = part.bends[fr.bend_id]
        ov.lines.append(OverlayLine(np.vstack([fr.a, fr.b]),
                                    UP_RGB if b.direction >= 0 else DOWN_RGB, 2.0))
        sev = flagged.get(fr.bend_id)
        if sev is not None:
            # The bend zone outlined in the warning color.
            box = np.vstack([fr.at(0, -fr.half), fr.at(fr.length, -fr.half),
                             fr.at(fr.length, fr.half), fr.at(0, fr.half),
                             fr.at(0, -fr.half)])
            ov.lines.append(OverlayLine(box, severity_rgb(sev), 3.0, always=True))

    # Flange dimensions: extension lines, dimension line, ticks, value.
    span = float(max(flat.width, flat.height, 1.0))
    tick = 0.012 * span
    # The labels are a fixed size on screen; this keeps them clear of each
    # other at the zoom that fits the flat.
    for d in flange_dimensions(part, flat, text_h=0.03 * span,
                               label=lambda v: unit.drawing_length(v), upright=True):
        along = np.array([-d.direction[1], d.direction[0]])
        row = float(d.base @ along)
        q1 = d.p1 + along * (row - float(d.p1 @ along))
        q2 = d.p2 + along * (row - float(d.p2 @ along))
        over = along * np.sign(row - float(d.p1 @ along)) * tick
        ov.lines.append(OverlayLine(np.vstack([d.p1, q1 + over]), DIM_RGB, 1.0))
        ov.lines.append(OverlayLine(np.vstack([d.p2, q2 + over]), DIM_RGB, 1.0))
        ov.lines.append(OverlayLine(np.vstack([q1, q2]), DIM_RGB, 1.2))
        for q in (q1, q2):
            slash = (d.direction + along) / math.sqrt(2) * tick * 0.6
            ov.lines.append(OverlayLine(np.vstack([q - slash, q + slash]), DIM_RGB, 1.6))
        mid = (q1 + q2) / 2 + over
        ov.labels.append(OverlayLabel((float(mid[0]), float(mid[1])),
                                      unit.drawing_length(d.value), DIM_RGB,
                                      12 if d.overall else 11, d.overall))

    for lb in tool_labels(part, flat, unit):
        ov.labels.append(OverlayLabel((float(lb.xy[0]), float(lb.xy[1])), lb.text,
                                      TOOL_RGB, 10))

    secs = sections(part, unit)
    place_sections(secs, flat)
    for s in secs:
        for shape in s.shapes().values():
            ov.lines.append(OverlayLine(np.vstack([shape, shape[:1]]), SECTION_RGB, 1.4))
        lo = s.lo + s.origin
        ov.labels.append(OverlayLabel((float(lo[0]), float(lo[1]) - 0.08 * span),
                                      "\n".join(s.caption), SECTION_RGB, 10))

    lines, labels = grain_arrow(flat, grain_deg)
    ov.lines += lines
    ov.labels += labels

    ring = max(3.0 * part.thickness, 0.02 * span)
    for f in findings:
        # A bend-wide finding is shown by its outlined bend zone; a ring is
        # for one place on the flat.
        if f.xy is None or (f.code in BEND_WIDE and f is not focus):
            continue
        r = ring * (1.8 if f is focus else 1.0)
        ov.lines.append(OverlayLine(_ring(f.xy, r), severity_rgb(f.severity),
                                    4.0 if f is focus else 3.0, always=True))
        ov.labels.append(OverlayLabel((f.xy[0] + r, f.xy[1] + r), "!",
                                      severity_rgb(f.severity), 16, True, always=True))
    return ov


def face_marks(part, findings) -> dict:
    """{face index: rgb} for the faces of every bend a finding is about."""
    sev: dict[int, str] = {}
    for f in findings:
        for b in f.bends:
            if sev.get(b) != ERROR:
                sev[b] = f.severity
    out = {}
    for bid, s in sev.items():
        b = part.bends.get(bid)
        if b is None:
            continue
        for grp in (b.inner_face, b.outer_face):
            for face in getattr(grp, "faces", None) or []:
                idx = getattr(face, "index", None)
                if idx is not None:
                    out[int(idx)] = severity_rgb(s)
    return out
