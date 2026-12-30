"""The two pictures of a bend step on the setup sheet.

PLAN VIEW (as loaded): the part on the die seen from above, drawn like a
projection on an engineering drawing -- thin outlines, the flat sheet as one
outline (flanges joined by bends not yet made merge into it), walls already
formed as their projected outline, solid when bent up and dashed when bent
down (hidden under the part). The flange about to fold is tinted, the bend
is a center line, and the back gauge is drawn with its distance.

AFTER THE BEND: the part just after the step as it sits in the press, seen
from the operator's side and above, as a solid with the sheet's thickness:
flat panels extruded from the merged outline, every bend made swept as a
real arc. The bend just made and the flange it folded are highlighted.

Both are drawn with QPainter (a PDF page has no 3D renderer): faces turned
away are left out and the rest are painted back to front.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainterPath, QPen, QPolygonF

from .. import sequence as seqmod

INK = QColor("#1f2d3a")
HIT = QColor("#c81a1a")
FOLD = QColor(255, 226, 130)          # the flange that folds
BEND = QColor(255, 165, 20)           # the bend being made
SHEET = QColor(226, 231, 236)
CENTER_LINE = QColor("#d35400")
GAUGE = QColor("#00677a")
LIGHT = np.array([-0.35, 0.55, 0.75]) / np.linalg.norm([-0.35, 0.55, 0.75])
VIEW_AZ, VIEW_EL = math.radians(-28.0), math.radians(30.0)


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _hull(pts):
    """Convex hull of 2D points, counter-clockwise."""
    pts = sorted({(float(x), float(y)) for x, y in np.asarray(pts, float)[:, :2]})
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _path(poly2d) -> QPainterPath:
    pp = QPainterPath()
    pp.addPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in poly2d]))
    pp.closeSubpath()
    return pp


def _grow(hull, eps):
    """Push a convex polygon's corners out by `eps`, so it overlaps the
    faces it touches and the union closes without a sliver."""
    h = np.asarray(hull, float)
    c = h.mean(axis=0)
    out = []
    for p in h:
        v = p - c
        n = np.linalg.norm(v)
        out.append(p + v / n * eps if n > 1e-9 else p)
    return out


# -- the state of the part at a step ----------------------------------------------------

def step_state(sequence, i) -> dict:
    """What the pictures of step `i` need: the step, the press frame of the
    part as loaded (sequence.Sequencer.start_frame), the bends already made
    and the die, punch and gauge of the plan view (sequence.top_view)."""
    sq = sequence.sequencer
    st = sequence.steps[i]
    formed = frozenset(sequence.order()[:i])
    M, P, half = sq.start_frame(formed, st.bend_id, st.side)
    return dict(st=st, M=M, P=P, half=half, formed=formed, sq=sq,
                tv=seqmod.top_view(sq, sequence, i))


def _loops(part, P, X):
    """{(flange, side): [[outer, *holes], ...]} in frame X @ P."""
    out = {}
    for fid, fl in part.flanges.items():
        if fid not in P:
            continue
        for side in (0, 1):
            for region in fl.regions_for_side(side):
                if region and len(region[0]) >= 3:
                    out.setdefault((fid, side), []).append(
                        [seqmod._apply(X @ P[fid], np.asarray(w, float)[:, :3]) for w in region])
    return out


def _strip_points(lp, model, bid, t):
    """The flat bend zone of a bend not made: the edges of its two flanges
    that face each other."""
    a, b = model.parent_of[bid], model.child_of[bid]
    A = [r[0] for r in lp.get((a, 0), [])]
    B = [r[0] for r in lp.get((b, 0), [])]
    if not A or not B:
        return None
    A, B = np.vstack(A), np.vstack(B)
    dist = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    reach = dist.min() + 1.5 * t + 0.5
    near = np.vstack([A[dist.min(axis=1) <= reach], B[dist.min(axis=0) <= reach]])
    return near if len(near) >= 3 else None


def solid(part, model, formed, P, X, split=frozenset()) -> list[dict]:
    """The part in frame X @ P as pieces, each a dict:

    panel -- flanges joined by bends not made (and not in `split`), one
             merged outline extruded through the thickness. `faces` is a
             list of (kind, [outer, *holes] as (N,3), outward normal).
    arc   -- a bend made, swept between its radii.
    strip -- a bend in `split`: the flat bend zone's points, for the plan.
    """
    t = float(part.thickness)
    lp = _loops(part, P, X)
    root = {f: f for f in part.flanges}

    def find(f):
        while root[f] != f:
            root[f] = root[root[f]]
            f = root[f]
        return f

    for bid in part.bends:
        if bid not in formed and bid not in split:
            root[find(model.parent_of[bid])] = find(model.child_of[bid])
    groups = {}
    for f in part.flanges:
        groups.setdefault(find(f), []).append(f)

    pieces = []
    for members in groups.values():
        first = next((f for f in members if (f, 0) in lp), None)
        if first is None:
            continue
        loop0 = lp[(first, 0)][0][0]
        n = _unit(seqmod._newell(loop0))
        o = loop0[0]
        e1 = _unit(np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0]))
        e2 = np.cross(n, e1)

        def to2(pts, o=o, e1=e1, e2=e2):
            return np.column_stack([(pts - o) @ e1, (pts - o) @ e2])

        def to3(s2, o=o, e1=e1, e2=e2):
            return o + np.outer(s2[:, 0], e1) + np.outer(s2[:, 1], e2)

        s1 = lp.get((first, 1))
        depth = float((s1[0][0].mean(axis=0) - loop0.mean(axis=0)) @ n) if s1 else -t
        if abs(depth) < 0.2 * t:
            depth = -t
        off = n * depth
        path = QPainterPath()
        holes = []
        for f in members:
            for region in lp.get((f, 0), []):
                path = path.united(_path(to2(region[0])))
                holes += [to2(h) for h in region[1:]]
        for bid in part.bends:
            if bid in formed or bid in split or model.parent_of[bid] not in members:
                continue
            near = _strip_points(lp, model, bid, t)
            if near is not None:
                hull = _hull(to2(near))
                if len(hull) >= 3:
                    path = path.united(_path(_grow(hull, 0.02 * max(t, 1.0))))
        for h in holes:
            path = path.subtracted(_path(h))
        path = path.simplified()
        subs = [np.array([[pt.x(), pt.y()] for pt in poly][:-1])
                for poly in path.toSubpathPolygons()]
        subs = [s for s in subs if len(s) >= 3]
        if not subs:
            continue
        top_n = -_unit(off)
        outlines = [to3(s) for s in subs]
        faces = [("cap", outlines, top_n), ("cap", [q + off for q in outlines], -top_n)]
        for s in subs:
            k = len(s)
            for i in range(k):
                a2, b2 = s[i], s[(i + 1) % k]
                if np.linalg.norm(b2 - a2) < 1e-6:
                    continue
                t2 = _unit(b2 - a2)
                n2 = np.array([t2[1], -t2[0]])
                probe = (a2 + b2) / 2 + n2 * 0.02
                if path.contains(QPointF(float(probe[0]), float(probe[1]))):
                    n2 = -n2
                a3, b3 = to3(np.array([a2]))[0], to3(np.array([b2]))[0]
                faces.append(("side", [np.array([a3, b3, b3 + off, a3 + off])],
                              _unit(n2[0] * e1 + n2[1] * e2)))
        pieces.append(dict(kind="panel", key=frozenset(members), faces=faces, n=n))

    for bid in split:
        near = _strip_points(lp, model, bid, t)
        if near is not None:
            pieces.append(dict(kind="strip", key=bid, pts=near))

    for bid in formed:
        arc = _arc(part, model, bid, P, X, t)
        if arc is not None:
            pieces.append(arc)
    return pieces


def _arc(part, model, bid, P, X, t, k=12):
    """A bend made, as faces swept around its axis between its radii."""
    b = part.bends[bid]
    bp = model.bend_pts.get(bid)
    if bp is None or len(bp) < 3:
        return None
    Xp = X @ P[model.parent_of[bid]]
    pts = seqmod._apply(Xp, np.asarray(bp, float)[:, :3])
    ax_p = seqmod._apply(Xp, np.asarray(b.axis_point, float)[None, :3])[0]
    ax_d = _unit(Xp[:3, :3] @ np.asarray(b.axis_dir, float))
    v = pts - ax_p
    z = v @ ax_d
    rad = v - np.outer(z, ax_d)
    r = np.linalg.norm(rad, axis=1)
    e1 = _unit(rad.mean(axis=0))
    e2 = np.cross(ax_d, e1)
    ang = np.arctan2(rad @ e2, rad @ e1)
    a0, a1 = float(ang.min()), float(ang.max())
    ri, ro = float(r.min()), float(r.max())
    if ro - ri < 0.3 * t:
        ri, ro = float(b.r_inner), float(b.r_inner) + t
    z0, z1 = float(z.min()), float(z.max())
    A = np.linspace(a0, a1, k + 1)

    def ring(rr, aa, zz):
        return ax_p + zz * ax_d + rr * (math.cos(aa) * e1 + math.sin(aa) * e2)

    faces = []
    for i in range(k):
        am = (A[i] + A[i + 1]) / 2
        radial = math.cos(am) * e1 + math.sin(am) * e2
        for rr, sgn in ((ro, 1.0), (ri, -1.0)):
            faces.append(("arc", [np.array([ring(rr, A[i], z0), ring(rr, A[i + 1], z0),
                                            ring(rr, A[i + 1], z1), ring(rr, A[i], z1)])],
                          sgn * radial))
        for zz, sgn in ((z0, -1.0), (z1, 1.0)):
            faces.append(("arc", [np.array([ring(ri, A[i], zz), ring(ro, A[i], zz),
                                            ring(ro, A[i + 1], zz), ring(ri, A[i + 1], zz)])],
                          sgn * ax_d))
    return dict(kind="arc", key=bid, faces=faces)


def moving_flange(part, state):
    """(the flange that swings up -- on the gauge side of the bend line --,
    the one that stays on the die)."""
    model = state["sq"].model
    st = state["st"]
    lp = _loops(part, state["P"], state["M"])

    def y(f):
        loops = [r[0] for r in lp.get((f, 0), [])]
        return float(np.mean([q[:, 1].mean() for q in loops])) if loops else 0.0

    a, b = model.parent_of[st.bend_id], model.child_of[st.bend_id]
    return (a, b) if y(a) < y(b) else (b, a)


# -- plan view -------------------------------------------------------------------------

def plan_geometry(part, state) -> dict:
    """The plan view's outlines, in press XY (mm), and its extent."""
    st, model = state["st"], state["sq"].model
    t = float(part.thickness)
    pieces = solid(part, model, state["formed"], state["P"], state["M"],
                   split=frozenset({st.bend_id}))
    moving, _stay = moving_flange(part, state)
    out, xy = [], []
    for pc in pieces:
        if pc["kind"] == "strip":
            hull = _hull(pc["pts"][:, :2])
            out.append(dict(kind="strip", polys=[np.array(hull)], down=False, fold=True))
            xy.append(np.array(hull))
            continue
        pts = np.vstack([q for _k, outs, _n in pc["faces"] for q in outs])
        lying = pc["kind"] == "panel" and abs(pc["n"][2]) > 0.5
        if lying:
            polys = [q[:, :2] for q in pc["faces"][0][1]]        # the top face
        else:
            polys = [q[:, :2] for _k, outs, _n in pc["faces"] for q in outs]
        out.append(dict(kind="lying" if lying else "wall", polys=polys,
                        down=(not lying) and pts[:, 2].mean() < (
                            -0.25 * t if pc["kind"] == "arc" else -0.6 * t),
                        fold=pc["kind"] == "panel" and moving in pc["key"]))
        xy.append(pts[:, :2])
    half = state["half"]
    g = st.gauge
    xy.append(np.array([[-half, 0.0], [half, 0.0]]))
    if g is not None:
        xy.append(np.array([[0.0, -g]]))
    allp = np.vstack(xy)
    return dict(items=out, lo=allp.min(axis=0), hi=allp.max(axis=0))


def _pen(painter, color, width_pt, style=Qt.SolidLine, dpi=300):
    pen = QPen(QColor(color))
    pen.setWidthF(width_pt / 72.0 * dpi)
    pen.setStyle(style)
    painter.setPen(pen)


def draw_plan(pg, area, part, state, geo, scale, unit, dpi=300):
    """Draw a plan view (plan_geometry) in `area` at `scale` px per mm."""
    p = pg.p
    st, tv = state["st"], state["tv"]
    lo, hi = geo["lo"], geo["hi"]
    span = hi - lo
    ox = area.left() + (area.width() - span[0] * scale) / 2
    oy = area.top() + (area.height() - span[1] * scale) / 2

    def q(x, y):
        return QPointF(ox + (x - lo[0]) * scale, oy + (y - lo[1]) * scale)

    ink = HIT if st.hits else INK
    dh, dw = tv["die"]
    _pen(p, "#9aa3ab", 0.3, dpi=dpi)
    p.setBrush(Qt.NoBrush)
    p.drawRect(QRectF(q(-dh, -dw), q(dh, dw)))
    for it in sorted(geo["items"], key=lambda it: it["kind"] != "lying"):
        if it["kind"] == "strip":
            continue
        path = QPainterPath()
        for poly in it["polys"]:
            qp = QPolygonF([q(float(x), float(y)) for x, y in poly])
            r = qp.boundingRect()
            if r.width() < 0.3 and r.height() < 0.3:
                continue
            path = path.united(_path([(pt.x(), pt.y()) for pt in qp]))
        path = path.simplified()
        if it["fold"]:
            c = QColor(FOLD)
            c.setAlpha(150)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawPath(path)
        elif it["kind"] == "lying":
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#ffffff"))
            p.drawPath(path)
        p.setBrush(Qt.NoBrush)
        _pen(p, ink, 0.4, Qt.DashLine if it["down"] else Qt.SolidLine, dpi)
        p.drawPath(path)
    for it in geo["items"]:
        if it["kind"] != "strip":
            continue
        hull = it["polys"][0]
        c = QColor(FOLD)
        c.setAlpha(150)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawPolygon(QPolygonF([q(float(x), float(y)) for x, y in hull]))
        p.setBrush(Qt.NoBrush)
        _pen(p, ink, 0.4, dpi=dpi)          # its ends close the outline across the bend
        xs, ys = hull[:, 0], hull[:, 1]
        for xe in (xs.min(), xs.max()):
            p.drawLine(q(xe, ys.min()), q(xe, ys.max()))
    ph = tv["punch"]
    pw = min(dw, 6.0) * 0.5
    _pen(p, "#4a5560", 0.3, dpi=dpi)
    p.drawRect(QRectF(q(-ph, -pw), q(ph, pw)))
    half = state["half"]
    _pen(p, CENTER_LINE, 0.9, Qt.DashDotLine, dpi)
    p.drawLine(q(-half, 0.0), q(half, 0.0))
    g = st.gauge
    if g is not None:
        _pen(p, GAUGE, 0.7, dpi=dpi)
        a, b = q(lo[0], -g), q(hi[0], -g)
        p.drawLine(a, b)
        fw = 0.045 * dpi
        p.setBrush(GAUGE)
        for fx in (lo[0] + 0.62 * span[0], lo[0] + 0.88 * span[0]):
            tip = q(fx, -g)
            p.drawPolygon(QPolygonF([tip, QPointF(tip.x() - fw * 0.75, tip.y() - fw),
                                     QPointF(tip.x() + fw * 0.75, tip.y() - fw)]))
        p.setBrush(Qt.NoBrush)
        # Off the end of the finger line, clear of the fingers and the part.
        pg.text(QRectF(b.x() + 0.05 * dpi, b.y() - 0.08 * dpi, 1.6 * dpi, 0.16 * dpi),
                f"GAUGE {unit.drawing_length(g, True)}", Qt.AlignLeft | Qt.AlignVCenter,
                size=6.5, bold=True, color=GAUGE.name())


def plan_scale(geo, w, h) -> float:
    span = np.maximum(geo["hi"] - geo["lo"], 1e-6)
    return min(w / span[0], h / span[1])


# -- after the bend --------------------------------------------------------------------

def _view(pts):
    """Press frame -> (screen x, screen up, depth away from the eye)."""
    c, s = math.cos(VIEW_AZ), math.sin(VIEW_AZ)
    w = np.atleast_2d(pts) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    se, ce = math.sin(VIEW_EL), math.cos(VIEW_EL)
    return np.column_stack([w[:, 0], -w[:, 1] * se + w[:, 2] * ce,
                            -w[:, 1] * ce - w[:, 2] * se])


def _shade(c, n):
    k = 0.62 + 0.38 * abs(float(np.dot(n, LIGHT)))
    return QColor(int(c.red() * k), int(c.green() * k), int(c.blue() * k))


def after_geometry(part, state) -> dict:
    """The part just after the step as faces in view space, back to front,
    and their extent. The side of the part on the die stays where it was
    loaded; the flange folded stands up behind it."""
    st, model = state["st"], state["sq"].model
    formed = state["formed"] | {st.bend_id}
    Pa = seqmod._poses(model, formed)
    moving, stay = moving_flange(part, state)
    F = state["M"] @ state["P"][stay] @ np.linalg.inv(Pa[stay])
    polys = []
    for pc in solid(part, model, formed, Pa, F):
        lit = (pc["kind"] == "panel" and moving in pc["key"]) or \
              (pc["kind"] == "arc" and pc["key"] == st.bend_id)
        base = (BEND if pc["kind"] == "arc" else FOLD) if lit else SHEET
        for kind, outs, nrm in pc["faces"]:
            if _view(nrm)[0, 2] > 1e-6:                 # turned away
                continue
            vs = [_view(q) for q in outs]
            polys.append((float(np.mean(np.vstack(vs)[:, 2])), kind, vs, _shade(base, nrm)))
    polys.sort(key=lambda t: -t[0])
    allp = np.vstack([v for _d, _k, vs, _c in polys for v in vs]) if polys else np.zeros((1, 3))
    return dict(polys=polys, lo=allp[:, :2].min(axis=0), hi=allp[:, :2].max(axis=0))


def after_scale(geo, w, h) -> float:
    span = np.maximum(geo["hi"] - geo["lo"], 1e-6)
    return min(w / span[0], h / span[1])


def draw_after(pg, area, geo, scale, dpi=300):
    p = pg.p
    lo, hi = geo["lo"], geo["hi"]
    span = hi - lo
    ox = area.left() + (area.width() - span[0] * scale) / 2
    oy = area.top() + (area.height() - span[1] * scale) / 2

    def q(v):
        return QPointF(ox + (v[0] - lo[0]) * scale, oy + (hi[1] - v[1]) * scale)

    for _dep, kind, vs, col in geo["polys"]:
        pp = QPainterPath()
        pp.setFillRule(Qt.OddEvenFill)
        for v in vs:
            pp.addPolygon(QPolygonF([q(x) for x in v]))
            pp.closeSubpath()
        if kind == "arc":
            pen = QPen(col)                 # the facets of an arc read as one surface
            pen.setWidthF(0.6)
        else:
            pen = QPen(INK)
            pen.setWidthF(0.3 / 72.0 * dpi)
        p.setPen(pen)
        p.setBrush(col)
        p.drawPath(pp)
    p.setBrush(Qt.NoBrush)


def load_text(part, st) -> tuple[str, str]:
    """(how it lies, what to do to it first). In a press brake the flange
    always rises toward the punch, so a bend UP on the drawing is made with
    the face seen in the flat pattern (the drawing face) up, and a bend DOWN
    with it down."""
    b = part.bends[st.bend_id]
    lie = "Drawing face UP" if b.direction >= 0 else "Drawing face DOWN"
    handle = st.handling_text()
    return lie, (handle[0].upper() + handle[1:]) if handle else "--"
