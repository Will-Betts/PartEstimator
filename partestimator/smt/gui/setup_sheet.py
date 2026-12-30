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
STEP_ROWS = 4
#: The page 1 warnings box: its text height (in) and characters per line.
WARN_BOX_IN, WARN_CHARS = 1.18, 120
#: A WARNINGS page: its text height (in) and characters per line.
WARN_PAGE_IN, WARN_PAGE_CHARS = 6.6, 190
REFERENCE = ("FOR REFERENCE ONLY -- a recommended manufacturing plan. The engineering "
             "drawing governs.")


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
    steps, then ("warnings", first, end) when page 1 cannot hold them all."""
    out = [("main",)]
    if sequence is not None and sequence.steps:
        n = len(sequence.steps)
        for i in range(0, n, STEP_ROWS):
            out.append(("steps", i, min(n, i + STEP_ROWS)))
    findings = list(findings or [])
    if _fit(findings, 0, WARN_BOX_IN, WARN_CHARS) < len(findings):
        i = 0
        while i < len(findings):
            k = max(1, _fit(findings, i, WARN_PAGE_IN, WARN_PAGE_CHARS))
            out.append(("warnings", i, i + k))
            i += k
    return out


def _plan_extent(view):
    """(lo, hi) of a plan view: the part, the tools and the gauge line."""
    pts = [np.asarray(f[0], float) for f in view["faces"] if len(f[0])]
    dh, dw = view["die"]
    pts.append(np.array([[-dh, -dw], [dh, dw]]))
    if view["gauge"] is not None:
        pts.append(np.array([[0.0, -view["gauge"]]]))
    allp = np.vstack(pts)
    return allp.min(axis=0), allp.max(axis=0)


def u_gauge(unit, g) -> str:
    return f"GAUGE {unit.drawing_length(g)}"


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
    Page 1: flat, bends in forming order, setups, warnings. Page 2, when
    there is a sequence: a side view of every step."""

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
    else:
        _paint_warnings(p, part, opts, flat, info, findings, unit, sequence, pages,
                        i + 1, kind[1], kind[2])
    _watermark(p)


def _watermark(p) -> None:
    """FOR REFERENCE ONLY, large and faint across the page."""
    p.save()
    p.translate(PAGE_W_IN * DPI / 2.0, PAGE_H_IN * DPI / 2.0)
    p.rotate(-28.0)
    f = QFont("Arial")
    f.setPointSizeF(52)
    f.setBold(True)
    p.setFont(f)
    p.setPen(QColor(200, 30, 30, 38))
    w, h = 13.0 * DPI, 1.4 * DPI
    p.drawText(QRectF(-w / 2, -h / 2, w, h), Qt.AlignCenter, "FOR REFERENCE ONLY")
    p.restore()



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

    # -- basics ---------------------------------------------------------------

    @staticmethod
    def px(*inches):
        return [v * DPI for v in inches]

    def font(self, size, bold=False):

        f = QFont("Arial")
        f.setPointSizeF(size)
        f.setBold(bold)
        self.p.setFont(f)

    def pen(self, colour="#000000", width_pt=0.6, dash=False):

        pen = QPen(QColor(colour))
        pen.setWidthF(width_pt / 72.0 * DPI)
        if dash:
            pen.setStyle(Qt.DashLine)
        self.p.setPen(pen)

    def brush(self, colour=None):

        self.p.setBrush(QBrush(QColor(colour)) if colour else Qt.NoBrush)

    def text(self, rect, s, align=None, size=8, bold=False, colour="#000000"):

        self.font(size, bold)
        self.pen(colour)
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
                  s, size=8.5, bold=True, colour="#ffffff")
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
                      size=7 if d.overall else 6.5, bold=d.overall, colour="#00677a")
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
                  Qt.AlignRight | Qt.AlignVCenter, size=6, colour="#555555")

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
        cols = [("STEP", 0.12), ("BEND", 0.09), ("DIR", 0.11), ("ANGLE", 0.10),
                ("R ACT", 0.09), ("SET", 0.06), ("PUNCH / DIE", 0.24), ("V", 0.09),
                ("GAUGE", 0.10)]
        rh = 0.19 * DPI
        y = inner.top()

        def row(cells, bold=False, fill=None, colour="#000000"):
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
                          colour=colour if i == 0 else "#000000")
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
            step, colour, gauge = "", "#000000", ""
            if st is not None:
                how = {(True, True): "FLIP+TURN", (True, False): "FLIP",
                       (False, True): "TURN"}.get((st.flip, st.turn), "")
                step = f"{st.number}  {how}".rstrip()
                colour = "#c81a1a" if st.hits else "#1f3b57" if how else "#000000"
                gauge = u.drawing_length(st.gauge) if st.gauge is not None else ""
            row([step, str(nums[b.id]), r.direction, f"{r.angle_deg:.1f}°",
                 u.drawing_length(b.r_actual_or_cad), letters.get(b.id, ""),
                 tool_label(b), u.drawing_length(r.v_die), gauge],
                fill=fill, colour=colour)
        if ordered:
            self.text(QRectF(inner.left(), y + 0.02 * DPI, inner.width(), 2 * rh),
                      "FLIP: turn the part over first.  TURN: turn it end for end or "
                      "round 90°.  GAUGE: die centre line to the part edge on the back "
                      "gauge fingers.", Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
                      size=6, colour="#333333")

    # -- the steps ------------------------------------------------------------------------

    def steps(self, box, part, opts, sequence, first=0, end=None):
        """The BEND SEQUENCE table: a row per step, its plan view on the right."""
        from ..drawing import bend_numbers, setup_letters
        from ..sequence import step_force, top_view
        from ..tooling import tool_label

        steps = sequence.steps
        end = len(steps) if end is None else end
        inner = self.heading(
            box, "BEND SEQUENCE  (plan view of each step as loaded: the bend line on "
                 "the die, back gauge at the top, operator at the bottom)")
        nums = bend_numbers(part)
        letters = setup_letters(part)
        u = self.unit
        cols = [("STEP", 0.05), ("SETUP", 0.055), ("BEND", 0.05), ("DIR", 0.05),
                ("ANGLE", 0.065), ("GAUGE", 0.075), ("EST. FORCE", 0.08),
                ("HANDLING / TOOLING", 0.175), ("PLAN VIEW", 0.40)]
        head_h = 0.22 * DPI
        rh = (inner.height() - head_h) / STEP_ROWS

        # One scale for every plan view, so the steps compare.
        views = {}
        for i in range(len(steps)):
            try:
                views[i] = top_view(sequence.sequencer, sequence, i) \
                    if sequence.sequencer is not None else None
            except Exception:  # noqa: BLE001
                views[i] = None
        vw = cols[-1][1] * inner.width() - 0.16 * DPI
        vh = rh - 0.40 * DPI            # room for the gauge label and OPERATOR
        scale = None
        for v in views.values():
            if v is None:
                continue
            lo, hi = _plan_extent(v)
            span = np.maximum(hi - lo, 1e-6)
            s = min(vw / span[0], vh / span[1])
            scale = s if scale is None else min(scale, s)

        x = inner.left()
        self.pen("#e8edf2", 0.1)
        self.brush("#e8edf2")
        self.p.drawRect(QRectF(inner.left(), inner.top(), inner.width(), head_h))
        self.brush(None)
        for name, frac in cols:
            w = frac * inner.width()
            self.text(QRectF(x + 0.04 * DPI, inner.top(), w - 0.04 * DPI, head_h), name,
                      Qt.AlignLeft | Qt.AlignVCenter, size=7, bold=True)
            x += w
        for k, i in enumerate(range(first, end)):
            st = steps[i]
            b = part.bends[st.bend_id]
            y = inner.top() + head_h + k * rh
            if st.hits:
                self.pen("#fde3e3", 0.1)
                self.brush("#fde3e3")
                self.p.drawRect(QRectF(inner.left(), y, inner.width(), rh))
                self.brush(None)
            force = step_force(part, opts, b, u)
            notes = [st.handling_text().upper() or "no handling", tool_label(b)]
            for kind, L in (("punch", st.punch_len), ("die", st.die_len)):
                if L is not None:
                    notes.append(f"{kind} sections <= {u.drawing_length(L, True)}")
            if st.hits:
                notes.append("HITS: " + ", ".join(sorted({w for _when, w in st.hits})))
            cells = [str(st.number), letters.get(b.id, ""), str(nums[b.id]),
                     "UP" if b.direction >= 0 else "DOWN", f"{b.angle_deg:.1f}°",
                     u.drawing_length(st.gauge) if st.gauge is not None else "--",
                     f"{force:.1f} {u.force_label}" if force > 0 else "--",
                     "\n".join(notes)]
            x = inner.left()
            for c, ((name, frac), val) in enumerate(zip(cols, cells)):
                w = frac * inner.width()
                big = c in (0, 2, 4, 5, 6)
                self.text(QRectF(x + 0.04 * DPI, y + 0.04 * DPI, w - 0.06 * DPI,
                                 rh - 0.08 * DPI), val,
                          Qt.AlignLeft | (Qt.AlignVCenter if c < 7 else Qt.AlignTop)
                          | Qt.TextWordWrap,
                          size=(10 if big else 7.5) if c < 7 else 6.5, bold=c in (0, 5),
                          colour="#c81a1a" if (st.hits and c == 7) else "#000000")
                x += w
            view = views.get(i)
            if view is not None and scale:
                area = QRectF(x + 0.08 * DPI, y + 0.24 * DPI, vw, vh)
                self._plan(area, view, scale, b, st)
            self.pen("#999999", 0.4)
            self.p.drawLine(QPointF(inner.left(), y + rh), QPointF(inner.right(), y + rh))
        if sequence.note:
            self.text(QRectF(inner.left(), inner.bottom() - 0.18 * DPI, inner.width(),
                             0.18 * DPI), sequence.note, size=6.5, colour="#c81a1a")

    def _plan(self, area, view, s, bend, st):
        """One step's plan view in `area` at `s` px per mm, centred."""
        lo, hi = _plan_extent(view)
        span = hi - lo
        ox = area.left() + (area.width() - span[0] * s) / 2
        oy = area.top() + (area.height() - span[1] * s) / 2

        def q(x, y):
            return QPointF(ox + (x - lo[0]) * s, oy + (y - lo[1]) * s)

        # The die under the part.
        dh, dw = view["die"]
        self.pen("#9aa3ab", 0.4)
        self.brush("#eceff2")
        self.p.drawRect(QRectF(q(-dh, -dw), q(dh, dw)))
        # The part: what lies flat filled, walls standing up as outlines.
        col = "#c81a1a" if st.hits else "#1f3b57"
        for loop, lying in sorted(view["faces"], key=lambda f: f[1]):
            poly = QPolygonF([q(float(x), float(y)) for x, y in loop])
            self.pen(col, 0.6 if lying else 0.9)
            self.brush(QColor(221, 227, 234, 200) if lying else None)
            self.p.drawPolygon(poly)
        self.brush(None)
        # The punch over it, as long as set up: see it clear the walls.
        ph = view["punch"]
        pw = min(dw, 6.0) * 0.5
        self.pen("#4a5560", 0.5)
        self.brush(QColor(74, 85, 96, 90))
        self.p.drawRect(QRectF(q(-ph, -pw), q(ph, pw)))
        self.brush(None)
        x0, x1 = view["bend"]
        self.pen("#c0392b" if bend.direction >= 0 else "#2457a6", 1.2, dash=True)
        self.p.drawLine(q(x0, 0.0), q(x1, 0.0))
        # The back gauge: the finger line, and the distance to it.
        g = view["gauge"]
        if g is not None:
            self.pen("#00677a", 0.8)
            a, b = q(lo[0], -g), q(hi[0], -g)
            self.p.drawLine(a, b)
            fw = 0.05 * DPI
            for fx in (lo[0] + 0.62 * span[0], lo[0] + 0.88 * span[0]):
                tip = q(fx, -g)
                self.brush("#00677a")
                self.p.drawPolygon(QPolygonF([tip, QPointF(tip.x() - fw, tip.y() - fw),
                                              QPointF(tip.x() + fw, tip.y() - fw)]))
                self.brush(None)
            # Dimension just left of the part, label above the finger line.
            d0, d1 = q(lo[0], 0.0), q(lo[0], -g)
            d0.setX(d0.x() - 0.07 * DPI)
            d1.setX(d1.x() - 0.07 * DPI)
            self.pen("#00677a", 0.4)
            self.p.drawLine(d0, d1)
            self.p.drawLine(QPointF(d0.x() - 0.03 * DPI, d0.y()), q(x0, 0.0))
            self._arrow(d0, d1)
            self._arrow(d1, d0)
            self.text(QRectF(a.x() - 0.1 * DPI, a.y() - 0.17 * DPI, 1.2 * DPI, 0.14 * DPI),
                      u_gauge(self.unit, g), Qt.AlignLeft | Qt.AlignBottom, size=6.5,
                      bold=True, colour="#00677a")
        self.text(QRectF(area.left(), area.bottom() + 0.01 * DPI, area.width(), 0.11 * DPI),
                  "OPERATOR", Qt.AlignHCenter | Qt.AlignTop, size=5, colour="#777777")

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
                      Qt.AlignLeft | Qt.AlignTop, size=6.5, bold=True, colour=col)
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
        top_h = box.height() * 0.62
        x = box.left()
        for label, value, frac in cells:
            w = frac * box.width()
            r = QRectF(x, box.top(), w, top_h)
            self.pen("#000000", 0.5)
            self.p.drawRect(r)
            self.text(QRectF(x + 0.04 * DPI, box.top() + 0.02 * DPI, w, 0.14 * DPI),
                      label, Qt.AlignLeft | Qt.AlignTop, size=5.5, colour="#555555")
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
        half = foot.height() / 2.0
        self.text(QRectF(foot.left(), foot.top(), foot.width(), half), REFERENCE,
                  Qt.AlignLeft | Qt.AlignVCenter, size=6.5, bold=True, colour="#c81a1a")
        self.text(QRectF(foot.left(), foot.top() + half, foot.width(), half),
                  f"SHEET METAL SETUP SHEET{src}   Generated {stamp} by Part "
                  f"Estimator.  {seq}   SHEET {page} OF {pages}",
                  Qt.AlignLeft | Qt.AlignVCenter, size=6, colour="#333333")
