"""The press brake setup sheet: a PDF with everything the shop needs to cut
and form the part. Page 1:

    +--------------------------------------------+--------------------------+
    | FLAT PATTERN                               | BENDS (forming order)    |
    |  the blank to scale, holes, bend lines     |  step + flip / turn,     |
    |  numbered, flange dimensions, the grain    |  bend, direction, angle, |
    |  arrow, a ring at every warning            |  radius, setup, punch /  |
    |                                            |  die, V, back gauge      |
    |                                            +--------------------------+
    |                                            | SETUPS                   |
    +--------------------------------------------+  a to-scale side view of |
    | WARNINGS  ERROR / CAUTION, errors first    |  each punch / die setup  |
    +--------------------------------------------+--------------------------+
    | PART NO | REV | DESCRIPTION | MATERIAL | THICKNESS | GRAIN | BLANK |QTY|
    +-----------------------------------------------------------------------+

Then, when there is a bend sequence (sequence.py), the BEND SEQUENCE pages: a
table with a row per step -- setup, bend, direction, angle, back gauge, the
estimated force, handling and tool lengths -- and a plan view of the step as
the part is loaded (bend line on the die, back gauge at the top, operator at
the bottom), `STEP_ROWS` steps a page. With no sequence the bends are listed
in table order and the sheet says the order is the operator's to confirm.

Last, when the warnings do not all fit on page 1, the WARNINGS pages: the
whole list.

Every page is marked FOR REFERENCE ONLY: it is a recommended manufacturing
plan, and the engineering drawing governs.

Drawn with Qt's own PDF writer (QPdfWriter + QPainter), so it needs no
package beyond the GUI's and works offline. Needs a Q(Gui)Application.
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMarginsF, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPageLayout,
    QPageSize,
    QPainter,
    QPdfWriter,
    QPen,
    QPolygonF,
)

PAGE_W_IN, PAGE_H_IN = 11.0, 8.5         # US Letter, landscape
DPI = 300
MARGIN_IN = 0.4


@dataclass
class SheetInfo:
    """What the title block says that the part does not."""

    part_no: str = ""
    rev: str = ""
    description: str = ""
    qty: str = ""
    source: str = ""                     # the CAD file name


#: Steps per BEND SEQUENCE page.
STEP_ROWS = 3
#: Setups per SETUPS ON THE BED page.
BED_ROWS = 3
#: The page 1 warnings box: its text height (in) and characters per line.
WARN_BOX_IN, WARN_CHARS = 1.18, 120
#: A WARNINGS page: its text height (in) and characters per line.
WARN_PAGE_IN, WARN_PAGE_CHARS = 6.6, 190
#: Across the top and bottom of every page: the sheet is a recommended
#: manufacturing plan, and the engineering drawing governs.
REFERENCE = "FOR REFERENCE ONLY"


def _lines(f, chars) -> int:
    return max(1, math.ceil(len(f.text) / chars))


def _fit(findings, start, height_in, chars) -> int:
    """How many findings from `start` fit in a box `height_in` tall."""
    lh, y, n = 0.15, 0.0, 0
    for f in findings[start:]:
        y += lh * _lines(f, chars)
        if y > height_in:
            break
        n += 1
    return n


def _pages(sequence, findings) -> list[tuple]:
    """The sheet's pages: ("main",), ("steps", first, end) per STEP_ROWS
    steps, ("bed", first, end) per BED_ROWS setups on the bed, then
    ("warnings", first, end) when page 1 cannot hold them all."""
    out = [("main",)]
    if sequence is not None and sequence.steps:
        n = len(sequence.steps)
        for i in range(0, n, STEP_ROWS):
            out.append(("steps", i, min(n, i + STEP_ROWS)))
        plan = getattr(sequence, "plan", None)
        k = len(plan.setups) if plan is not None else 0
        for i in range(0, k, BED_ROWS):
            out.append(("bed", i, min(k, i + BED_ROWS)))
    findings = list(findings or [])
    if _fit(findings, 0, WARN_BOX_IN, WARN_CHARS) < len(findings):
        i = 0
        while i < len(findings):
            k = max(1, _fit(findings, i, WARN_PAGE_IN, WARN_PAGE_CHARS))
            out.append(("warnings", i, i + k))
            i += k
    return out


def _overbend_text(part, opts, b, flat=None) -> str:
    """The angle to bend to so the bend springs back to its own, with the
    springback: "91.7° (+1.7°)"."""
    from ..report import resolve_material
    from ..springback import for_bend

    try:
        sb = for_bend(b, resolve_material(part, opts), getattr(opts, "method", "air"),
                      opts=opts, flat=flat)
    except Exception:  # noqa: BLE001 -- a value on the sheet, not a reason to fail
        sb = None
    if sb is None:
        return "--"
    if sb.takes_no_set:
        return "will not set"
    if not getattr(opts, "springback_auto", True) and not sb.measured:
        return f"to {b.angle_deg + opts.springback_deg:.1f}° (+{opts.springback_deg:.1f}°)"
    return f"to {b.angle_deg + sb.angle_deg:.1f}° (+{sb.angle_deg:.1f}°)"


def _grain_text(opts) -> str:
    g = getattr(opts, "grain_deg", None)
    return "Not specified" if g is None else "Along arrow"


def _defaults(part, opts, flat, findings, sequence):
    """The warnings and the bend sequence when the caller has none."""
    from ..checks import find_problems, sequence_findings, sort_findings

    if sequence is None and part.bends:
        from .. import sequence as seqmod

        try:
            sequence = seqmod.find(part, opts, budget_s=opts.sequence_budget_s)
        except Exception:  # noqa: BLE001
            sequence = None
    if findings is None:
        findings = sort_findings(find_problems(part, opts, flat)
                                 + sequence_findings(part, sequence, opts))
    return findings, sequence


def write_setup_sheet(path, part, opts, flat, info: SheetInfo, findings=None,
                      sequence=None) -> Path:
    """Write the setup sheet to `path` (PDF). `flat` is the current Flat2D,
    `sequence` the bend sequence (sequence.Sequence; worked out if None).
    Page 1: flat, bends in forming order, setups, warnings. Then, when there
    is a sequence, the BEND SEQUENCE pages; then, when page 1 cannot hold
    them all, the WARNINGS pages."""

    from ..report import resolve_unit

    path = Path(path)
    unit = resolve_unit(part, opts)
    findings, sequence = _defaults(part, opts, flat, findings, sequence)

    writer = QPdfWriter(str(path))
    writer.setResolution(DPI)
    writer.setTitle(f"Setup sheet {info.part_no}".strip())
    writer.setCreator("Part Estimator")
    writer.setPageLayout(QPageLayout(QPageSize(QPageSize.Letter), QPageLayout.Landscape,
                                     QMarginsF(0, 0, 0, 0)))

    plan = _pages(sequence, findings)
    p = QPainter(writer)
    try:
        for i in range(len(plan)):
            if i:
                writer.newPage()
            _paint_page(p, part, opts, flat, info, findings, unit, sequence, plan, i)
    finally:
        p.end()
    return path


def page_count(sequence, findings=None) -> int:
    return len(_pages(sequence, findings))


def _paint_page(p, part, opts, flat, info, findings, unit, sequence, plan, i) -> None:
    kind = plan[i]
    pages = len(plan)
    if kind[0] == "main":
        warn_page = next((k + 1 for k, pg in enumerate(plan) if pg[0] == "warnings"), None)
        _paint(p, part, opts, flat, info, findings, unit, sequence, pages, warn_page)
    elif kind[0] == "steps":
        _paint_sequence(p, part, opts, flat, info, unit, sequence, pages, i + 1,
                        kind[1], kind[2])
    elif kind[0] == "bed":
        pg = _Page(p, unit)
        box, title_box = _frame(pg)
        pg.bed(box, part, opts, sequence, kind[1], kind[2])
        pg.title(title_box, part, opts, flat, info, i + 1, pages, sequence)
    else:
        _paint_warnings(p, part, opts, flat, info, findings, unit, sequence, pages,
                        i + 1, kind[1], kind[2])
    _reference_bands(p, unit)


def _reference_bands(p, unit) -> None:
    """FOR REFERENCE ONLY across the top and the bottom of the page."""
    pg = _Page(p, unit)
    m = MARGIN_IN
    for y in (0.1, PAGE_H_IN - 0.33):
        r = QRectF(*pg.px(m, y, PAGE_W_IN - 2 * m, 0.22))
        pg.pen("#c81a1a", 0.6)
        pg.brush("#fdeaea")
        p.drawRect(r)
        pg.brush(None)
        pg.text(r, REFERENCE, Qt.AlignCenter, size=9, bold=True, color="#c81a1a")

def render_setup_sheet_image(part, opts, flat, info: SheetInfo, findings=None,
                             dpi: int = 150, sequence=None, page: int = 1):
    """One page of the sheet as a QImage (for a preview, and the tests)."""

    from ..report import resolve_unit

    findings, sequence = _defaults(part, opts, flat, findings, sequence)
    plan = _pages(sequence, findings)
    pages = len(plan)
    if not 1 <= page <= pages:
        raise ValueError(f"the sheet has {pages} page(s), not a page {page}")
    img = QImage(int(PAGE_W_IN * DPI), int(PAGE_H_IN * DPI), QImage.Format_RGB32)
    img.setDotsPerMeterX(int(DPI / 0.0254))
    img.setDotsPerMeterY(int(DPI / 0.0254))
    img.fill(Qt.white)
    p = QPainter(img)
    try:
        p.setRenderHint(QPainter.Antialiasing)
        unit = resolve_unit(part, opts)
        _paint_page(p, part, opts, flat, info, findings, unit, sequence, plan, page - 1)
    finally:
        p.end()
    if dpi != DPI:
        img = img.scaledToWidth(int(PAGE_W_IN * dpi), Qt.SmoothTransformation)
    return img


def _paint(p, part, opts, flat, info, findings, unit, sequence=None, pages=1,
           warn_page=None) -> None:

    pg = _Page(p, unit)
    m = MARGIN_IN
    W, H = PAGE_W_IN - 2 * m, PAGE_H_IN - 2 * m
    title_h = 0.75
    left_w = W * 0.60
    warn_h = 1.55
    flat_box = QRectF(*pg.px(m, m, left_w, H - title_h - warn_h - 0.1))
    warn_box = QRectF(*pg.px(m, m + H - title_h - warn_h, left_w, warn_h - 0.05))
    right_x = m + left_w + 0.12
    right_w = W - left_w - 0.12
    bends_h = min(0.62 + 0.19 * (len(part.bends) + 1), (H - title_h) * 0.5)
    bend_box = QRectF(*pg.px(right_x, m, right_w, bends_h))
    setup_box = QRectF(*pg.px(right_x, m + bends_h + 0.1, right_w,
                              H - title_h - bends_h - 0.15))
    title_box = QRectF(*pg.px(m, m + H - title_h + 0.05, W, title_h - 0.05))

    pg.flat(flat_box, part, flat, findings, opts)
    pg.bends(bend_box, part, opts, findings, sequence)
    pg.setups(setup_box, part)
    pg.warnings(warn_box, findings, warn_page=warn_page)
    pg.title(title_box, part, opts, flat, info, 1, pages, sequence)


def _frame(pg):
    m = MARGIN_IN
    W, H = PAGE_W_IN - 2 * m, PAGE_H_IN - 2 * m
    title_h = 0.75
    box = QRectF(*pg.px(m, m, W, H - title_h - 0.05))
    title_box = QRectF(*pg.px(m, m + H - title_h + 0.05, W, title_h - 0.05))
    return box, title_box


def _paint_sequence(p, part, opts, flat, info, unit, sequence, pages, page=2,
                    first=0, end=None) -> None:
    pg = _Page(p, unit)
    pg._flat = flat
    box, title_box = _frame(pg)
    pg.steps(box, part, opts, sequence, first,
             len(sequence.steps) if end is None else end)
    pg.title(title_box, part, opts, flat, info, page, pages, sequence)


def _paint_warnings(p, part, opts, flat, info, findings, unit, sequence, pages, page,
                    first, end) -> None:
    pg = _Page(p, unit)
    box, title_box = _frame(pg)
    pg.warnings(box, findings[first:end], chars=WARN_PAGE_CHARS,
                heading_counts=findings, first=first)
    pg.title(title_box, part, opts, flat, info, page, pages, sequence)


class _Page:
    """Drawing helpers in page inches; QPainter works in device pixels."""

    def __init__(self, painter, unit):
        self.p = painter
        self.unit = unit
        self._flat = None          # the flat as drawn, for the grain per bend

    # -- basics ---------------------------------------------------------------

    @staticmethod
    def px(*inches):
        return [v * DPI for v in inches]

    def font(self, size, bold=False):

        f = QFont("Arial")
        f.setPointSizeF(size)
        f.setBold(bold)
        self.p.setFont(f)

    def pen(self, color="#000000", width_pt=0.6, dash=False):

        pen = QPen(QColor(color))
        pen.setWidthF(width_pt / 72.0 * DPI)
        if dash:
            pen.setStyle(Qt.DashLine)
        self.p.setPen(pen)

    def brush(self, color=None):

        self.p.setBrush(QBrush(QColor(color)) if color else Qt.NoBrush)

    def text(self, rect, s, align=None, size=8, bold=False, color="#000000"):

        self.font(size, bold)
        self.pen(color)
        self.p.drawText(rect, align if align is not None
                        else (Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap), s)

    def heading(self, box, s):

        self.pen("#000000", 0.8)
        self.brush(None)
        self.p.drawRect(box)
        bar = QRectF(box.left(), box.top(), box.width(), 0.22 * DPI)
        self.brush("#1f3b57")
        self.pen("#1f3b57", 0.1)
        self.p.drawRect(bar)
        self.text(QRectF(bar.left() + 0.06 * DPI, bar.top(), bar.width(), bar.height()),
                  s, size=8.5, bold=True, color="#ffffff")
        return QRectF(box.left() + 0.06 * DPI, bar.bottom() + 0.05 * DPI,
                      box.width() - 0.12 * DPI, box.bottom() - bar.bottom() - 0.1 * DPI)

    # -- flat pattern ---------------------------------------------------------------

    def flat(self, box, part, flat, findings, opts):

        from ..checks import ERROR
        from ..drawing import bend_frames, flange_dimensions

        inner = self.heading(box, "FLAT PATTERN")
        pts = flat.all_points()
        if not len(pts):
            self.text(inner, "No flat pattern.")
            return
        pad = 0.25 * DPI

        def fit(extent):
            lo, hi = extent.min(axis=0), extent.max(axis=0)
            span = np.maximum(hi - lo, 1e-6)
            sx = (inner.width() - 2 * pad) / span[0]
            sy = (inner.height() - 2 * pad - 0.25 * DPI) / span[1]
            return lo, hi, span, min(sx, sy)

        # The dimension text is a fixed size on the page (7 pt), so its size
        # in the flat's units depends on the scale, which depends on where
        # the dimensions go: settle it in a few rounds.
        text_px = 7.0 / 72.0 * DPI
        s = fit(pts)[3]
        for _ in range(3):
            dims = flange_dimensions(part, flat, text_h=text_px / s,
                                     label=lambda v: self.unit.drawing_length(v))
            ext = [pts] + [np.vstack([d.base, d.base + d.direction * d.value,
                                      d.p1, d.p2]) for d in dims]
            lo, hi, span, s_new = fit(np.vstack(ext))
            if abs(s_new - s) < 0.02 * s:
                s = s_new
                break
            s = s_new
        ox = inner.left() + (inner.width() - span[0] * s) / 2.0
        oy = inner.top() + 0.25 * DPI + (inner.height() - 0.25 * DPI - span[1] * s) / 2.0

        def q(xy):
            return QPointF(ox + (xy[0] - lo[0]) * s, oy + (hi[1] - xy[1]) * s)

        def poly(loop):
            return QPolygonF([q(v) for v in loop])

        # Material, then holes knocked out.
        self.pen("#9aa7b4", 0.3)
        self.brush("#dde3ea")
        for loop in list(flat.flange_loops) + list(flat.strips):
            self.p.drawPolygon(poly(loop))
        self.brush("#ffffff")
        self.pen("#000000", 0.7)
        for loop in flat.hole_loops:
            self.p.drawPolygon(poly(loop))

        from ..checks import by_bend

        flagged = by_bend(findings)
        frames = bend_frames(part, flat)
        for f in frames:
            b = part.bends[f.bend_id]
            mine = flagged.get(f.bend_id, [])
            bubble = "#ffffff"
            if mine:
                bubble = "#f6b3b3" if any(x.severity == ERROR for x in mine) else "#ffd48a"
            self.pen("#c0392b" if b.direction >= 0 else "#2457a6", 0.9, dash=True)
            self.p.drawLine(q(f.a), q(f.b))
            # Number bubble just past the end of the line.
            c = q(f.b + f.d * (0.04 * max(span) + 0.0))
            r = 0.09 * DPI
            self.pen("#000000", 0.6)
            self.brush(bubble)
            self.p.drawEllipse(c, r, r)
            self.text(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), str(f.number),
                      Qt.AlignCenter, size=7, bold=True)

        # Dimensions.
        self.font(6.5)
        for d in dims:
            along = np.array([-d.direction[1], d.direction[0]])
            row = float(d.base @ along)
            q1 = d.p1 + along * (row - float(d.p1 @ along))
            q2 = d.p2 + along * (row - float(d.p2 @ along))
            self.pen("#00677a", 0.4)
            self.p.drawLine(q(d.p1), q(q1))
            self.p.drawLine(q(d.p2), q(q2))
            self.p.drawLine(q(q1), q(q2))
            for a_pt, b_pt in ((q1, q2), (q2, q1)):
                self._arrow(q(a_pt), q(b_pt))
            # The value reads along its line (turned to read from below or
            # from the right), just off it.
            mid = q((q1 + q2) / 2.0)
            sa, sb = q(q1), q(q2)
            ang = math.degrees(math.atan2(sb.y() - sa.y(), sb.x() - sa.x()))
            if ang > 90.0:
                ang -= 180.0
            elif ang <= -90.0:
                ang += 180.0
            w = 0.9 * DPI
            self.p.save()
            self.p.translate(mid)
            self.p.rotate(ang)
            self.text(QRectF(-w / 2, -0.16 * DPI, w, 0.14 * DPI),
                      self.unit.drawing_length(d.value), Qt.AlignCenter,
                      size=7 if d.overall else 6.5, bold=d.overall, color="#00677a")
            self.p.restore()

        # Grain arrow.
        from ..checks import _grain_dir

        g = _grain_dir(part, opts)
        if g is not None:
            base = QPointF(inner.left() + 0.15 * DPI, inner.bottom() - 0.15 * DPI)
            tip = QPointF(base.x() + g[0] * 0.6 * DPI, base.y() - g[1] * 0.6 * DPI)
            self.pen("#000000", 1.0)
            self.p.drawLine(base, tip)
            self._arrow(tip, base)
            self.text(QRectF(tip.x() + 0.05 * DPI, tip.y() - 0.08 * DPI, 0.8 * DPI,
                             0.16 * DPI), "GRAIN", size=7, bold=True)

        # Warning rings, for findings at one place; a finding about a whole
        # bend fills its number bubble and tints its row in the bend table.
        from ..checks import BEND_WIDE

        ring = 0.12 * DPI
        for f in findings:
            if f.xy is None or f.code in BEND_WIDE:
                continue
            col = "#c81a1a" if f.severity == ERROR else "#e08a00"
            self.pen(col, 1.4)
            self.brush(None)
            self.p.drawEllipse(q(f.xy), ring, ring)

        self.text(QRectF(inner.left(), inner.top(), inner.width(), 0.2 * DPI),
                  f"Scale fits page.  Dimensions in {self.unit.label}, measured square "
                  f"to the bend lines.  Red dashed = bend UP, blue dashed = bend DOWN.",
                  Qt.AlignRight | Qt.AlignVCenter, size=6, color="#555555")

    def _arrow(self, tip, tail):

        dx, dy = tail.x() - tip.x(), tail.y() - tip.y()
        n = math.hypot(dx, dy) or 1.0
        ux, uy = dx / n, dy / n
        L, w = 0.06 * DPI, 0.022 * DPI
        a = QPointF(tip.x() + ux * L - uy * w, tip.y() + uy * L + ux * w)
        b = QPointF(tip.x() + ux * L + uy * w, tip.y() + uy * L - ux * w)
        self.brush(self.p.pen().color().name())
        self.p.drawPolygon(QPolygonF([tip, a, b]))
        self.brush(None)

    # -- bend table -----------------------------------------------------------------

    def bends(self, box, part, opts, findings, sequence=None):

        from ..checks import ERROR, by_bend
        from ..drawing import bend_numbers, setup_letters
        from ..report import bend_table
        from ..tooling import tool_label

        ordered = sequence is not None and bool(sequence.steps)
        inner = self.heading(box, "BENDS  (in forming order)" if ordered else
                             "BENDS  (in table order -- no bend sequence)")
        rows = {b.id: r for r, b in zip(bend_table(part, opts),
                                        sorted(part.bends.values(), key=lambda x: x.id))}
        nums = bend_numbers(part)
        letters = setup_letters(part)
        flagged = by_bend(findings)
        u = self.unit
        L = u.label
        cols = [("STEP", 0.11), ("BEND", 0.08), ("DIR", 0.10), ("ANGLE", 0.09),
                (f"R ACT ({L})", 0.11), ("SET", 0.05), ("PUNCH / DIE", 0.22),
                (f"V ({L})", 0.10), (f"GAUGE ({L})", 0.14)]
        rh = 0.19 * DPI
        y = inner.top()

        def row(cells, bold=False, fill=None, color="#000000"):
            nonlocal y
            x = inner.left()
            if fill:
                self.pen(fill, 0.1)
                self.brush(fill)
                self.p.drawRect(QRectF(inner.left(), y, inner.width(), rh))
                self.brush(None)
            for i, ((name, frac), val) in enumerate(zip(cols, cells)):
                w = frac * inner.width()
                self.text(QRectF(x + 0.03 * DPI, y, w - 0.03 * DPI, rh), val,
                          Qt.AlignLeft | Qt.AlignVCenter, size=7, bold=bold or i == 0,
                          color=color if i == 0 else "#000000")
                x += w
            self.pen("#bbbbbb", 0.3)
            self.p.drawLine(inner.left(), y + rh, inner.right(), y + rh)
            y += rh

        row([c[0] for c in cols], bold=True, fill="#e8edf2")
        if ordered:
            order = [(st, part.bends[st.bend_id]) for st in sequence.steps]
        else:
            order = [(None, b) for b in sorted(part.bends.values(), key=lambda x: x.id)]
        for st, b in order:
            if y + 2 * rh > inner.bottom():
                self.text(QRectF(inner.left(), y, inner.width(), rh),
                          "... more bends on the Bends tab", size=7)
                y += rh
                break
            r = rows[b.id]
            mine = flagged.get(b.id, [])
            fill = None
            if mine:
                fill = "#fde3e3" if any(f.severity == ERROR for f in mine) else "#fff1d6"
            step, color, gauge = "", "#000000", ""
            if st is not None:
                how = {(True, True): "FLIP+TURN", (True, False): "FLIP",
                       (False, True): "TURN"}.get((st.flip, st.turn), "")
                step = f"{st.number}  {how}".rstrip()
                color = "#c81a1a" if st.hits else "#1f3b57" if how else "#000000"
                gauge = u.drawing_length(st.gauge) if st.gauge is not None else ""
            row([step, str(nums[b.id]), r.direction, f"{r.angle_deg:.1f}°",
                 u.drawing_length(b.r_actual_or_cad), letters.get(b.id, ""),
                 tool_label(b), u.drawing_length(r.v_die), gauge],
                fill=fill, color=color)
        if ordered:
            self.text(QRectF(inner.left(), y + 0.02 * DPI, inner.width(), 2 * rh),
                      "FLIP: turn the part over first.  TURN: turn it end for end or "
                      "round 90°.  GAUGE: die center line to the part edge on the back "
                      "gauge fingers.", Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
                      size=6, color="#333333")

    # -- the steps ------------------------------------------------------------------------

    def steps(self, box, part, opts, sequence, first=0, end=None):
        """The BEND SEQUENCE: a row per step -- the step's data stacked on the
        left, its plan view as loaded, and the part after the bend in 3D."""
        from ..drawing import bend_numbers, setup_letters
        from ..sequence import step_force
        from ..tooling import tool_label
        from . import step_views as sv

        steps = sequence.steps
        end = len(steps) if end is None else end
        inner = self.heading(
            box, "BEND SEQUENCE  (drawing face = the side seen in the flat pattern on "
                 "sheet 1.  Orange center line = this bend, yellow = what folds; solid = "
                 "bent up, dashed = bent down)")
        nums = bend_numbers(part)
        letters = setup_letters(part)
        u = self.unit
        fr = (0.2, 0.44, 0.36)
        head_h = 0.22 * DPI
        rh = (inner.height() - head_h) / STEP_ROWS
        plan_w, plan_h = fr[1] * inner.width() - 0.1 * DPI, rh - 0.34 * DPI
        after_w, after_h = fr[2] * inner.width() - 0.1 * DPI, rh - 0.2 * DPI

        # Every view of the sheet at one scale, plan and 3D each, so the
        # steps compare.
        geo = {}
        if sequence.sequencer is not None:
            for i in range(len(steps)):
                try:
                    state = sv.step_state(sequence, i)
                    geo[i] = (state, sv.plan_geometry(part, state),
                              sv.after_geometry(part, state))
                except Exception:  # noqa: BLE001 -- a view is not worth the sheet
                    geo[i] = None
        ps = [sv.plan_scale(g[1], plan_w, plan_h) for g in geo.values() if g]
        as_ = [sv.after_scale(g[2], after_w, after_h) for g in geo.values() if g]
        plan_s, after_s = (min(ps) if ps else None), (min(as_) if as_ else None)

        self.pen("#e8edf2", 0.1)
        self.brush("#e8edf2")
        self.p.drawRect(QRectF(inner.left(), inner.top(), inner.width(), head_h))
        self.brush(None)
        x = inner.left()
        for name, f in zip(("STEP", "PLAN VIEW (AS LOADED)", "AFTER THE BEND"), fr):
            self.text(QRectF(x + 0.04 * DPI, inner.top(), f * inner.width(), head_h), name,
                      Qt.AlignLeft | Qt.AlignVCenter, size=7, bold=True)
            x += f * inner.width()
        for k, i in enumerate(range(first, end)):
            st = steps[i]
            b = part.bends[st.bend_id]
            y = inner.top() + head_h + k * rh
            if st.hits:
                self.pen("#fde3e3", 0.1)
                self.brush("#fde3e3")
                self.p.drawRect(QRectF(inner.left(), y, inner.width(), rh))
                self.brush(None)
            x0 = inner.left()
            self._step_block(QRectF(x0 + 0.06 * DPI, y + 0.07 * DPI,
                                    fr[0] * inner.width() - 0.1 * DPI, rh - 0.1 * DPI),
                             part, opts, st, b, nums, letters, step_force, tool_label, sv,
                             getattr(sequence, "plan", None))
            g = geo.get(i)
            if g is not None and plan_s and after_s:
                x1 = x0 + fr[0] * inner.width()
                sv.draw_plan(self, QRectF(x1 + 0.05 * DPI, y + 0.24 * DPI, plan_w, plan_h),
                             part, g[0], g[1], plan_s, u, DPI)
                x2 = x1 + fr[1] * inner.width()
                sv.draw_after(self, QRectF(x2 + 0.05 * DPI, y + 0.1 * DPI, after_w, after_h),
                              g[2], after_s, DPI)
            self.pen("#999999", 0.4)
            self.p.drawLine(QPointF(inner.left(), y + rh), QPointF(inner.right(), y + rh))
        if sequence.note:
            self.text(QRectF(inner.left(), inner.bottom() - 0.18 * DPI, inner.width(),
                             0.18 * DPI), sequence.note, size=6.5, color="#c81a1a")

    def bed(self, box, part, opts, sequence, first, end):
        """SETUPS ON THE BED: each setup's stations along the press, as the
        operator sees them, with the pieces that make up each tool."""
        from ..drawing import bend_numbers
        from ..sequence import Press

        u = self.unit
        press = Press.from_opts(opts)
        nums = bend_numbers(part)
        inner = self.heading(
            box, "SETUPS ON THE BED  (as seen from the operator's side; stations "
                 "left to right, bed to scale; punch and die concentric at each station)")
        setups = sequence.plan.setups[first:end]
        rh = inner.height() / BED_ROWS
        cols = (("STATION", 0.07), ("STEPS (BENDS)", 0.13), ("PUNCH", 0.14),
                ("PUNCH PIECES", 0.2), ("DIE", 0.12), ("DIE PIECES", 0.2),
                ("MIDDLE FROM BED CENTER", 0.14))
        for k, su in enumerate(setups):
            y = inner.top() + k * rh
            if k:
                self.pen("#999999", 0.4)
                self.p.drawLine(QPointF(inner.left(), y), QPointF(inner.right(), y))
            x0 = inner.left() + 0.1 * DPI
            w = inner.width() - 0.2 * DPI
            col = "#c81a1a" if su.note else "#000000"
            self.text(QRectF(x0, y + 0.05 * DPI, w, 0.25 * DPI),
                      f"SETUP {su.number}   steps {', '.join(map(str, su.steps))}   "
                      f"{len(su.stations)} station{'s' if len(su.stations) != 1 else ''}, "
                      f"{su.pieces} pieces   bed used {u.drawing_length(su.span, True)} "
                      f"of {u.drawing_length(press.bed_length, True)}"
                      + (f"   {su.note.upper()}" if su.note else ""),
                      Qt.AlignLeft | Qt.AlignVCenter, size=9, bold=True, color=col)
            # The bed, to scale, the operator's left end on the left.
            by = y + 0.38 * DPI
            bh = 0.32 * DPI
            s = w / max(press.bed_length, su.span, 1.0)
            cx = x0 + w / 2.0
            self.pen("#000000", 0.5)
            self.brush("#eef1f4")
            self.p.drawRect(QRectF(cx - press.bed_length * s / 2.0, by + bh * 0.55,
                                   press.bed_length * s, bh * 0.45))
            for st in su.stations:
                left = cx - (st.x + st.extent / 2.0) * s
                self.pen("#000000", 0.6)
                self.brush("#9fb3c8")
                self.p.drawRect(QRectF(left, by, st.extent * s, bh * 0.55))
                self.text(QRectF(left, by, st.extent * s, bh * 0.55), str(st.number),
                          Qt.AlignCenter, size=7, bold=True)
            for i, g in enumerate(su.gaps):
                a, b = su.stations[i], su.stations[i + 1]
                xa = cx - (a.x - a.extent / 2.0) * s
                xb = cx - (b.x + b.extent / 2.0) * s
                self.text(QRectF(xa - 0.4 * DPI, by - 0.17 * DPI, xb - xa + 0.8 * DPI,
                                 0.15 * DPI), f"gap {u.drawing_length(g, True)}",
                          Qt.AlignCenter, size=6, color="#444444")
            self.brush(None)
            # The table.
            ty = by + bh + 0.08 * DPI
            lh = 0.19 * DPI
            x = x0
            for name, f in cols:
                self.text(QRectF(x, ty, f * w, lh), name, Qt.AlignLeft | Qt.AlignVCenter,
                          size=6, color="#666666")
                x += f * w
            for j, st in enumerate(su.stations):
                yy = ty + (j + 1) * lh
                if yy + lh > y + rh:
                    self.text(QRectF(x0, yy, w, lh), f"... {len(su.stations) - j} more",
                              size=6.5)
                    break
                pu = st.punch.units if st.punch is not None else u.name
                du = st.die.units if st.die is not None else u.name
                where = ("center" if abs(st.x) < 0.5 else
                         f"{u.drawing_length(abs(st.x), True)} "
                         f"{'left' if st.x > 0 else 'right'}")
                vals = (str(st.number),
                        ", ".join(f"{n} ({nums.get(sequence.steps[n - 1].bend_id, '?')})"
                                  for n in st.steps),
                        st.punch.name if st.punch is not None else "--",
                        f"{st.punch_combo.label(pu)}  = "
                        f"{u.drawing_length(st.punch_combo.length, True)}",
                        st.die.name if st.die is not None else "--",
                        f"{st.die_combo.label(du)}  = "
                        f"{u.drawing_length(st.die_combo.length, True)}",
                        where)
                x = x0
                for v, (_name, f) in zip(vals, cols):
                    self.text(QRectF(x, yy, f * w - 0.05 * DPI, lh), v,
                              Qt.AlignLeft | Qt.AlignVCenter, size=7)
                    x += f * w

    def _step_block(self, r, part, opts, st, b, nums, letters, step_force, tool_label, sv,
                    sequence_plan=None):
        """One step's data, stacked: label on the left, value with its unit."""
        u = self.unit
        self.text(QRectF(r.left(), r.top(), r.width(), 0.3 * DPI),
                  f"STEP {st.number}   BEND {nums[b.id]}",
                  Qt.AlignLeft | Qt.AlignTop, size=13, bold=True,
                  color="#c81a1a" if st.hits else "#000000")
        force = step_force(part, opts, b, u)
        lie, handle = sv.load_text(part, st)
        su, station = (sequence_plan.station_of(st.number) if sequence_plan is not None
                       else (None, None))
        setup = (f"{su.number}  station {station.number}" if station is not None
                 else letters.get(b.id, "") or "--")
        rows = [("SETUP", setup, True),
                ("ANGLE", f"{b.angle_deg:.1f}°", True),
                ("OVERBEND", _overbend_text(part, opts, b, self._flat), False),
                ("GAUGE", u.drawing_length(st.gauge, True) if st.gauge is not None else "--",
                 True),
                ("FORCE", f"{force:.1f} {u.force_label}" if force > 0 else "--", True),
                ("LOAD", lie, False), ("HANDLE", handle, False),
                ("TOOLING", tool_label(b), False)]
        if station is not None:
            for label, tool, combo in (("PUNCH", station.punch, station.punch_combo),
                                       ("DIE", station.die, station.die_combo)):
                rows.append((label, combo.label(tool.units if tool is not None
                                                else u.name), False))
            off = station.offsets.get(st.number, 0.0)
            if abs(off) > 0.5:
                rows.append(("PLACE", f"{u.drawing_length(abs(off), True)} "
                                      f"{'left' if off > 0 else 'right'} of middle",
                             False))
        else:
            for kind, L in (("punch", st.punch_len), ("die", st.die_len)):
                if L is not None:
                    rows.append(("", f"{kind} sections <= {u.drawing_length(L, True)}",
                                 False))
        if st.hits:
            rows.append(("HITS", ", ".join(sorted({w for _when, w in st.hits})), False))
        lw = 0.6 * DPI
        y = r.top() + 0.34 * DPI
        for label, value, big in rows:
            lh = (0.17 if big else 0.14) * DPI
            hit = label == "HITS"
            self.text(QRectF(r.left(), y, lw, lh), label, Qt.AlignLeft | Qt.AlignVCenter,
                      size=6, color="#c81a1a" if hit else "#666666")
            per_line = max(8, int((r.width() - lw) / DPI * 22))     # 7 pt Arial
            n = 1 if big else max(1, math.ceil(len(value) / per_line))
            self.text(QRectF(r.left() + lw, y, r.width() - lw, lh * n), value,
                      Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap,
                      size=9.5 if big else 7, bold=big or hit,
                      color="#c81a1a" if hit else "#000000")
            y += lh * n

    # -- setups -------------------------------------------------------------------------

    def setups(self, box, part):

        from ..drawing import sections

        inner = self.heading(box, "SETUPS  (side view at the formed angle, to scale "
                                  "within each sketch)")
        secs = sections(part, self.unit)
        if not secs:
            self.text(inner, "No bends.")
            return
        n = len(secs)
        ncol = 2 if n > 1 else 1
        nrow = math.ceil(n / ncol)
        cw, ch = inner.width() / ncol, inner.height() / nrow
        for i, sec in enumerate(secs):
            cx = inner.left() + (i % ncol) * cw
            cy = inner.top() + (i // ncol) * ch
            cap_h = 0.45 * DPI
            area = QRectF(cx + 0.05 * DPI, cy + 0.05 * DPI, cw - 0.1 * DPI,
                          ch - cap_h - 0.1 * DPI)
            lo, hi = sec.lo, sec.hi
            span = np.maximum(hi - lo, 1e-6)
            s = min(area.width() / span[0], area.height() / span[1])
            ox = area.left() + (area.width() - span[0] * s) / 2
            oy = area.top() + (area.height() - span[1] * s) / 2

            def q(xy, lo=lo, hi=hi, s=s, ox=ox, oy=oy):
                return QPointF(ox + (xy[0] - lo[0]) * s, oy + (hi[1] - xy[1]) * s)

            for name, fill in (("die", "#d9dde2"), ("punch", "#d9dde2"), ("sheet", "#7f8c99")):
                self.pen("#000000", 0.5)
                self.brush(fill)
                self.p.drawPolygon(QPolygonF([q(v) for v in getattr(sec, name)]))
            self.brush(None)
            self.text(QRectF(cx + 0.05 * DPI, cy + ch - cap_h, cw - 0.1 * DPI, cap_h),
                      "\n".join(sec.caption), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
                      size=6.5)
            if i % ncol:
                self.pen("#cccccc", 0.3)
                self.p.drawLine(QPointF(cx, cy), QPointF(cx, cy + ch))

    # -- warnings -----------------------------------------------------------------------

    def warnings(self, box, findings, warn_page=None, chars=WARN_CHARS,
                 heading_counts=None, first=0):
        """The findings that fit, errors first. On page 1 (`warn_page` set
        when they do not all fit) the rest are on that sheet; on a WARNINGS
        page `findings` is its share of the whole list, numbered on from
        `first`."""
        from ..checks import ERROR, counts

        e, c = counts(heading_counts if heading_counts is not None else findings)
        title = f"WARNINGS  ({e} error{'s' if e != 1 else ''}, " \
                f"{c} caution{'s' if c != 1 else ''})"
        if heading_counts is not None:
            title += "  -- the whole list"
        inner = self.heading(box, title)
        if not findings:
            self.text(inner, "None.", size=7.5)
            return
        y = inner.top()
        lh = 0.15 * DPI
        for i, f in enumerate(findings):
            h = lh * _lines(f, chars)
            if y + h > inner.bottom():
                where = f"the full list is on sheet {warn_page}" if warn_page else \
                    "see the Notes tab"
                self.text(QRectF(inner.left(), y, inner.width(), lh),
                          f"... and {len(findings) - i} more: {where}.", size=6.5,
                          bold=True)
                break
            tag = "ERROR" if f.severity == ERROR else "CAUTION"
            col = "#c81a1a" if f.severity == ERROR else "#b86e00"
            num = f"{first + i + 1}. " if heading_counts is not None else ""
            self.text(QRectF(inner.left(), y, 0.8 * DPI, lh), num + tag,
                      Qt.AlignLeft | Qt.AlignTop, size=6.5, bold=True, color=col)
            self.text(QRectF(inner.left() + 0.8 * DPI, y, inner.width() - 0.8 * DPI, h),
                      f.text, Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, size=6.5)
            y += h

    # -- title block --------------------------------------------------------------------

    def title(self, box, part, opts, flat, info: SheetInfo, page=1, pages=1,
              sequence=None):

        from ..report import resolve_material

        u = self.unit
        try:
            material = resolve_material(part, opts).name
        except Exception:  # noqa: BLE001
            material = str(getattr(opts, "material", ""))
        cells = [
            ("PART NO", info.part_no, 0.13), ("REV", info.rev, 0.05),
            ("DESCRIPTION", info.description, 0.24), ("MATERIAL", material, 0.15),
            ("THICKNESS", u.drawing_length(part.thickness, True), 0.09),
            ("GRAIN", _grain_text(opts), 0.09),
            ("BLANK", f"{u.drawing_length(flat.blank_length)} x "
                      f"{u.drawing_length(flat.blank_width, True)}", 0.15),
            ("QTY", info.qty, 0.10),
        ]
        self.pen("#000000", 1.0)
        self.brush(None)
        self.p.drawRect(box)
        top_h = box.height() * 0.68
        x = box.left()
        for label, value, frac in cells:
            w = frac * box.width()
            r = QRectF(x, box.top(), w, top_h)
            self.pen("#000000", 0.5)
            self.p.drawRect(r)
            self.text(QRectF(x + 0.04 * DPI, box.top() + 0.02 * DPI, w, 0.14 * DPI),
                      label, Qt.AlignLeft | Qt.AlignTop, size=5.5, color="#555555")
            self.text(QRectF(x + 0.04 * DPI, box.top() + 0.14 * DPI, w - 0.08 * DPI,
                             top_h - 0.16 * DPI), value or "",
                      Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap,
                      size=9 if label != "DESCRIPTION" else 8, bold=label == "PART NO")
            x += w
        foot = QRectF(box.left() + 0.04 * DPI, box.top() + top_h, box.width() - 0.08 * DPI,
                      box.height() - top_h)
        stamp = _dt.date.today().isoformat()
        src = f"   {info.source}" if info.source else ""
        if sequence is None or not sequence.steps:
            seq = "No bend sequence: confirm the forming order at the brake."
        elif sequence.complete:
            seq = (f"Bend sequence {'set by hand, ' if sequence.manual else ''}"
                   "checked for collisions in 3D against the tooling and press.")
        else:
            seq = "Bend sequence has collisions: see the warnings."
        self.text(foot,
                  f"SHEET METAL SETUP SHEET{src}   Generated {stamp} by Part "
                  f"Estimator.  {seq}   SHEET {page} OF {pages}",
                  Qt.AlignLeft | Qt.AlignVCenter, size=6, color="#333333")
