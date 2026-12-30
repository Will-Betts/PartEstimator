"""What goes ON the flat besides the cut profile: flange dimensions, the punch
and die at each bend, and a to-scale sketch of each press brake setup.

Pure numpy, built from the 2D flat (`model2d.Flat2D`), so the screen, the DXF
and the setup sheet all draw the same thing from the same numbers. Millimeters
throughout, in the flat frame; each output scales on the way out.

Also home to `Blank`, the "is there material here?" test the manufacturability
checks (checks.py) ask of the flat.

SETUP SKETCHES
--------------
One per distinct setup (a punch/die pair; bends with no tooling are grouped by
radius and V-die). Each is a side view through the bend at the formed angle,
to scale: the die block with its V, the sheet formed to the actual radius
resting on the die shoulders, and the punch with its tip in the bend. It is a
picture of the setup, not a tool drawing: shoulder radii and the punch's
gooseneck are not in the library, so they are not drawn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# material test
# ---------------------------------------------------------------------------


def _inside(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon, vectorized over points and edges."""
    out = np.zeros(len(pts), dtype=bool)
    if len(poly) < 3 or not len(pts):
        return out
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for lo in range(0, len(pts), 2048):
        p = pts[lo:lo + 2048]
        x, y = p[:, 0:1], p[:, 1:2]
        cond = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        out[lo:lo + 2048] = (np.count_nonzero(cond & (x < xint), axis=1) % 2) == 1
    return out


class Blank:
    """Where the flat has material.

    Flange footprints, minus their holes, plus the developed bend strips. A
    bend strip carries its own cut-outs as inner loops, so strips are taken
    even-odd among themselves; strips of different bends never overlap.
    """

    def __init__(self, flat):
        def boxed(loops):
            out = []
            for p in loops:
                p = np.asarray(p, float)[:, :2]
                if len(p) >= 3:
                    out.append((p, p.min(axis=0), p.max(axis=0)))
            return out

        self.flanges = boxed(flat.flange_loops)
        self.holes = boxed(flat.hole_loops)
        self.strips = boxed(flat.strips)

    @staticmethod
    def _count(loops, pts) -> np.ndarray:
        n = np.zeros(len(pts), dtype=int)
        for poly, lo, hi in loops:
            near = np.all((pts >= lo) & (pts <= hi), axis=1)
            if near.any():
                idx = np.flatnonzero(near)
                n[idx] += _inside(poly, pts[idx])
        return n

    def contains(self, pts) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 2)
        in_flange = (self._count(self.flanges, pts) > 0) & (self._count(self.holes, pts) == 0)
        in_strip = (self._count(self.strips, pts) % 2) == 1
        return in_flange | in_strip

    def in_hole(self, pts) -> np.ndarray:
        """Inside one of the flanges' own holes (not an outline notch)."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        return self._count(self.holes, pts) > 0


# ---------------------------------------------------------------------------
# bends in the flat
# ---------------------------------------------------------------------------


@dataclass
class BendFrame:
    """One bend line in the flat, with its own (along, across) axes.

    `a`..`b` is the bend centerline; `half` is half the developed bend zone,
    so the tangent lines are at across = +/-half.
    """

    bend_id: int
    number: int
    a: np.ndarray
    b: np.ndarray
    half: float

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.b - self.a))

    @property
    def d(self) -> np.ndarray:
        v = self.b - self.a
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else np.array([1.0, 0.0])

    @property
    def n(self) -> np.ndarray:
        d = self.d
        return np.array([-d[1], d[0]])

    @property
    def mid(self) -> np.ndarray:
        return (self.a + self.b) / 2.0

    def at(self, along, across) -> np.ndarray:
        """Points at `along` from `a` and `across` the centerline (arrays broadcast)."""
        along = np.asarray(along, float)[..., None]
        across = np.asarray(across, float)[..., None]
        return self.a + along * self.d + across * self.n


def bend_numbers(part) -> dict[int, int]:
    """Bend id -> the number shown everywhere (the bend table's order)."""
    return {bid: i for i, bid in enumerate(sorted(part.bends), start=1)}


def bend_frames(part, flat) -> list[BendFrame]:
    nums = bend_numbers(part)
    out = []
    for a, b, bid, _d in flat.bend_lines:
        bend = part.bends.get(bid)
        if bend is None:
            continue
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        if np.linalg.norm(b - a) < 1e-9:
            continue
        out.append(BendFrame(bid, nums.get(bid, bid), a, b,
                             max(float(bend.flat_width), 0.0) / 2.0))
    return out


# ---------------------------------------------------------------------------
# flange dimensions
# ---------------------------------------------------------------------------


@dataclass
class Dim:
    """A linear dimension between two points, measured along `direction`.

    `p1`, `p2` are where the extension lines start (on the part); the
    dimension line runs through `base`, parallel to `direction`.
    """

    p1: np.ndarray
    p2: np.ndarray
    base: np.ndarray
    direction: np.ndarray
    value: float
    overall: bool = False

    @property
    def angle_deg(self) -> float:
        return math.degrees(math.atan2(self.direction[1], self.direction[0]))


def _group_parallel(frames, tol_deg=0.5):
    groups: list[list[BendFrame]] = []
    for f in frames:
        ang = math.degrees(math.atan2(f.d[1], f.d[0])) % 180.0
        for g in groups:
            ref = math.degrees(math.atan2(g[0].d[1], g[0].d[0])) % 180.0
            diff = abs(ang - ref) % 180.0
            if min(diff, 180.0 - diff) < tol_deg:
                g.append(f)
                break
        else:
            groups.append([f])
    return groups


#: Text width per character, as a fraction of the text height (Arial digits).
CHAR_W = 0.62


def _on_axis(d, tol_deg: float = 1.0) -> bool:
    c = math.cos(math.radians(tol_deg))
    return abs(float(d[0])) >= c or abs(float(d[1])) >= c


def default_text_height(flat) -> float:
    """A text height (model units) for when the caller has none: in step with
    the size of the flat, as the on-screen drawing shows it."""
    return 0.025 * float(max(flat.width, flat.height, 1.0))


def flange_dimensions(part, flat, text_h: float | None = None,
                      label=None, upright: bool = False) -> list[Dim]:
    """The flange dimensions on the flat.

    ON-AXIS BENDS (bend lines square to the blank's sides -- or, when none
    is, the set of parallel bends with the most in it): chain dimensions,
    edge, each bend line, edge, measured square to the bend lines -- the
    flange lengths as the back gauge is set -- plus the overall length on a
    row of its own. Off the end of the bend lines, outside the blank. Each
    end is the edge parallel to and across from the outermost bend (that
    flange's end), so a flange sticking out elsewhere does not stretch it.

    OFF-AXIS BENDS: one dimension each, from the bend line to the nearest
    edge of the part parallel to it on the flange's side (the flange's end),
    placed beside that flange rather than across the whole blank.

    Spacing follows the text: `text_h` is the dimension text height in the
    flat's units (`default_text_height` if None), `label(value)` the text
    each value is shown as (for its width). Rows are 2.6 text heights apart,
    and a value whose text would overlap another's moves out a row.

    The text is taken to read along its dimension line (a drawing's aligned
    text) -- or, with `upright`, to stay level whatever the line's direction
    (labels on screen), so on a dimension running up the page the text's
    width lies across the rows and they are spaced for it.
    """
    pts = flat.all_points()
    if len(pts) < 3:
        return []
    th = float(text_h) if text_h else default_text_height(flat)
    label = label or (lambda v: f"{v:.3f}")
    gap, step = 2.0 * th, 2.6 * th
    frames = bend_frames(part, flat)
    groups = _group_parallel(frames)
    main = [g for g in groups if _on_axis(g[0].d)]
    if not main and groups:
        main = [max(groups, key=len)]
    out: list[Dim] = []
    blank = Blank(flat)
    edges = _boundary_edges(flat, blank, th)
    for group in main:
        out += _chain(group, pts, edges, th, gap, step, label, upright)
    for group in groups:
        if any(group is g for g in main):
            continue
        for f in group:
            dim = _to_parallel_edge(f, blank, edges, pts, gap)
            if dim is not None:
                out.append(dim)
    return out


def _end_edge(f, n, sign, pts, edges):
    """(position along n, point) of the part's edge that ends the chain
    beyond the outermost bend `f`, on side `sign`: the nearest boundary edge
    parallel to it and across from it -- the end of that flange. Without one,
    the blank's furthest point on that side."""
    d = f.d
    s = float(f.mid @ n)
    lo, hi = sorted((float(f.a @ d), float(f.b @ d)))
    cos_par = math.cos(math.radians(3.0))
    best = None
    for a, b in edges:
        v = b - a
        L = float(np.linalg.norm(v))
        if abs(float(v @ d)) / L < cos_par:
            continue
        pos = float(((a + b) / 2.0) @ n)
        if (pos - s) * sign <= f.half + 1e-6:
            continue
        e_lo, e_hi = sorted((float(a @ d), float(b @ d)))
        if e_hi < lo - 1e-6 or e_lo > hi + 1e-6:
            continue
        if best is None or abs(pos - s) < abs(best[0] - s):
            end = a if float(a @ d) >= float(b @ d) else b
            best = (pos, end)
    if best is not None:
        return best
    pn = pts @ n
    i = int(np.argmax(pn * sign))
    return float(pn[i]), pts[i]


def _text_box(w, th, direction, upright) -> tuple[float, float]:
    """(along, across) the dimension line: the extent of a value's text `w`
    wide and `th` high, aligned with the line or (`upright`) level."""
    if not upright:
        return w, th
    ux, uy = abs(float(direction[0])), abs(float(direction[1]))
    return w * ux + th * uy, w * uy + th * ux


def _chain(group, pts, edges, th, gap, step, label, upright=False) -> list[Dim]:
    d = group[0].d
    n = np.array([-d[1], d[0]])
    if n[0] < -1e-9 or (abs(n[0]) <= 1e-9 and n[1] < 0):
        n = -n
    pd = pts @ d
    ordered = sorted(group, key=lambda f: float(f.mid @ n))
    stations: list[tuple[float, np.ndarray]] = [_end_edge(ordered[0], n, -1.0, pts, edges)]
    for f in ordered:
        s = float(f.mid @ n)
        end = f.a if float(f.a @ d) >= float(f.b @ d) else f.b
        if abs(s - stations[-1][0]) < 0.01:
            continue
        stations.append((s, end))
    last = _end_edge(ordered[-1], n, 1.0, pts, edges)
    if abs(last[0] - stations[-1][0]) >= 0.01:
        stations.append(last)
    if len(stations) < 2:
        return []

    # Each value's text sits centered on its segment; put it on the first row
    # where it clears every text already there.
    boxes = [_text_box(len(label(s2 - s1)) * CHAR_W * th + 0.6 * th, th, n, upright)
             for (s1, _), (s2, _) in zip(stations, stations[1:])]
    across = max([bx[1] for bx in boxes] +
                 [_text_box(len(label(stations[-1][0] - stations[0][0])) * CHAR_W * th
                            + 0.6 * th, th, n, upright)[1]])
    gap = max(gap, across / 2.0 + 1.2 * th)
    step = max(step, across + 1.4 * th)
    row0 = float(pd.max()) + gap
    taken: list[list[tuple[float, float]]] = []
    out = []
    for ((s1, q1), (s2, q2)), (w, _h) in zip(zip(stations, stations[1:]), boxes):
        c = (s1 + s2) / 2.0
        span = (c - w / 2.0, c + w / 2.0)
        level = 0
        while level < len(taken) and any(span[0] < b and a < span[1]
                                         for a, b in taken[level]):
            level += 1
        if level == len(taken):
            taken.append([])
        taken[level].append(span)
        out.append(Dim(q1.copy(), q2.copy(), d * (row0 + level * step) + n * s1,
                       n.copy(), s2 - s1))
    if len(stations) > 2:
        (s1, q1), (s2, q2) = stations[0], stations[-1]
        out.append(Dim(q1.copy(), q2.copy(), d * (row0 + len(taken) * step) + n * s1,
                       n.copy(), s2 - s1, overall=True))
    return out


def _boundary_edges(flat, blank, th) -> list[tuple[np.ndarray, np.ndarray]]:
    """Straight edges of the blank's outline: loop segments with material on
    one side only (a flange edge shared with a bend zone is inside)."""
    eps = max(0.02 * th, 1e-3)
    out = []
    for loop in list(flat.flange_loops) + list(flat.strips):
        lp = np.asarray(loop, float)
        for i in range(len(lp)):
            a, b = lp[i], lp[(i + 1) % len(lp)]
            v = b - a
            L = float(np.linalg.norm(v))
            if L < 1e-6:
                continue
            m = (a + b) / 2.0
            nrm = np.array([-v[1], v[0]]) / L
            inside = blank.contains(np.array([m + nrm * eps, m - nrm * eps]))
            if inside[0] != inside[1]:
                out.append((a, b))
    return out


def _to_parallel_edge(f, blank, edges, pts, gap) -> Dim | None:
    """One off-axis bend: bend line to the nearest parallel edge on the
    flange's side (the side with less material across from the bend)."""
    n = f.n
    lo, hi = sorted((float(f.a @ f.d), float(f.b @ f.d)))
    # The flange side: the shorter run of material straight out from the
    # middle of the bend line.
    span = float(np.ptp(pts @ n)) + 1.0
    probe = np.linspace(f.half, span, 400)
    runs = {}
    for side in (1.0, -1.0):
        q = f.mid + np.outer(side * probe, n)
        inside = blank.contains(q)
        out_i = np.flatnonzero(~inside)
        runs[side] = float(probe[out_i[0]]) if len(out_i) else span
    side = min(runs, key=runs.get)
    cos_par = math.cos(math.radians(3.0))
    best = None
    for a, b in edges:
        v = b - a
        L = float(np.linalg.norm(v))
        if abs(float(v @ f.d)) / L < cos_par:
            continue
        dist = float((a - f.mid) @ n) * side
        if dist <= f.half + 1e-6:
            continue
        e_lo, e_hi = sorted((float(a @ f.d), float(b @ f.d)))
        if e_hi < lo - 1e-6 or e_lo > hi + 1e-6:
            continue                        # not across from this bend
        if best is None or dist < best[0]:
            best = (dist, a, b, e_lo, e_hi)
    if best is None:                        # no parallel edge: to the far side
        dist = runs[side]
        e_lo = e_hi = float(f.mid @ f.d)
    else:
        dist, _a, _b, e_lo, e_hi = best
    # At the end of the bend line away from its number bubble (drawn just
    # past `f.b`), at an along position the bend and the edge share.
    if float(f.b @ f.d) >= float(f.a @ f.d):
        at, row = max(lo, e_lo), min(lo, e_lo) - gap
    else:
        at, row = min(hi, e_hi), max(hi, e_hi) + gap
    p1 = f.mid + f.d * (at - float(f.mid @ f.d))   # on the bend line
    p2 = p1 + side * dist * n                      # square across to the edge
    base = f.d * row + n * float(p1 @ n)
    return Dim(p1, p2, base, side * n, dist)


# ---------------------------------------------------------------------------
# tooling at each bend
# ---------------------------------------------------------------------------


@dataclass
class Label:
    xy: np.ndarray
    angle_deg: float
    text: str
    bend_id: int


def setup_keys(part) -> dict[int, str]:
    """Bend id -> its setup key: the pair's name, or the radius and V-die it
    is formed at when it has no tooling from the library."""
    out = {}
    for bid, b in part.bends.items():
        if b.tool is not None:
            out[bid] = b.tool.name
        else:
            out[bid] = f"R{b.r_actual_or_cad:.3f} V{b.v_die:.2f}"
    return out


def setup_letters(part) -> dict[int, str]:
    """Bend id -> setup letter, A for the setup of the lowest-numbered bend."""
    keys = setup_keys(part)
    letters: dict[str, str] = {}
    out = {}
    for bid in sorted(part.bends):
        k = keys[bid]
        if k not in letters:
            letters[k] = _letter(len(letters))
        out[bid] = letters[k]
    return out


def _letter(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def tool_labels(part, flat, unit) -> list[Label]:
    """'3  A: P-1/16 / V0.50  UP 90° R0.062' beside each bend line."""
    from .tooling import tool_label

    letters = setup_letters(part)
    out = []
    frames = bend_frames(part, flat)
    for i, f in enumerate(frames):
        b = part.bends[f.bend_id]
        ang = math.degrees(math.atan2(f.d[1], f.d[0]))
        if ang > 90.0 or ang <= -90.0:
            ang -= 180.0 if ang > 0 else -180.0
        d = "UP" if b.direction >= 0 else "DOWN"
        text = (f"{f.number}  {letters[f.bend_id]}: {tool_label(b)}  "
                f"{d} {b.angle_deg:.0f}° R{unit.drawing_length(b.r_actual_or_cad)}")
        # Staggered along the lines, so labels of neighboring parallel bends
        # do not sit side by side and collide.
        frac = (i % 3 + 1) / 4.0
        out.append(Label(f.at(frac * f.length, 0.0), ang, text, f.bend_id))
    return out


# ---------------------------------------------------------------------------
# setup sketches
# ---------------------------------------------------------------------------


@dataclass
class Section:
    """One press brake setup, drawn as a side view at the formed angle."""

    letter: str
    key: str
    bend_ids: list[int]
    punch: np.ndarray            # closed polylines, local mm (die top at y = 0)
    die: np.ndarray
    sheet: np.ndarray
    caption: list[str] = field(default_factory=list)
    origin: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def shapes(self) -> dict[str, np.ndarray]:
        """Each shape placed at `origin`."""
        return {k: getattr(self, k) + self.origin for k in ("die", "sheet", "punch")}

    @property
    def lo(self) -> np.ndarray:
        return np.vstack([self.punch, self.die, self.sheet]).min(axis=0)

    @property
    def hi(self) -> np.ndarray:
        return np.vstack([self.punch, self.die, self.sheet]).max(axis=0)


def _arc(c, r, a0, a1, n=25) -> np.ndarray:  # odd: a point mid-arc
    t = np.linspace(a0, a1, n)
    return np.column_stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)])


def section_shapes(sweep: float, r: float, t: float, v: float,
                   die_angle: float, punch_r: float, punch_angle: float):
    """(punch, die, sheet) closed polylines for one setup, die top at y = 0.

    sweep is the bend angle (radians, 90° = a right-angle bend); die_angle and
    punch_angle are the tools' included angles in degrees.
    """
    sweep = min(max(sweep, math.radians(1.0)), math.radians(179.0))
    half = sweep / 2.0
    v = max(v, 2.0 * t)

    # Die: a block with the V cut in its top face.
    da = math.radians(min(max(die_angle, 10.0), 170.0)) / 2.0
    depth = (v / 2.0) / math.tan(da)
    w = v + 2.0 * max(0.6 * v, 3.0 * t)
    h = depth + max(0.6 * v, 4.0 * t)
    die = np.array([(-w / 2, 0), (-v / 2, 0), (0, -depth), (v / 2, 0),
                    (w / 2, 0), (w / 2, -h), (-w / 2, -h)], float)

    # Sheet: formed to radius r, its outer face on the die shoulders.
    # Leg direction (right) u = (cos half, sin half); outer leg line through
    # (v/2, 0) at distance r + t from the bend center (0, yc).
    yc = (r + t - (v / 2.0) * math.sin(half)) / math.cos(half)
    c = np.array([0.0, yc])
    a_r = -(math.pi / 2 - half)
    a_l = -(math.pi / 2 + half)
    leg = 0.85 * v + 2.0 * t
    u_r = np.array([math.cos(half), math.sin(half)])
    u_l = np.array([-math.cos(half), math.sin(half)])
    outer = _arc(c, r + t, a_l, a_r)
    inner = _arc(c, r, a_r, a_l)
    sheet = np.vstack([
        outer[0] + u_l * leg, outer, outer[-1] + u_r * leg,
        inner[0] + u_r * leg, inner, inner[-1] + u_l * leg,
    ])

    # Punch: tip arc touching the inside of the bend, flanks at its angle.
    pa = math.radians(min(max(punch_angle, 10.0), 170.0)) / 2.0
    rp = max(min(punch_r, r), 0.05 * t)
    tip = np.array([0.0, yc - r + rp])
    a_pr, a_pl = -pa, -(math.pi - pa)              # tangent points of the flanks
    tip_arc = _arc(tip, rp, a_pl, a_pr)
    # The wedge widens to the punch body, which then runs straight up.
    body = max(0.45 * v, 3.0 * t, tip_arc[-1][0] + 0.5 * t)
    flank = np.array([math.sin(pa), math.cos(pa)])
    right_end = tip_arc[-1] + flank * ((body - tip_arc[-1][0]) / max(flank[0], 1e-6))
    left_end = np.array([-right_end[0], right_end[1]])
    top = max(right_end[1] + 0.5 * v, tip[1] + 2.2 * v + leg)
    punch = np.vstack([
        tip_arc, right_end, (right_end[0], top), (left_end[0], top), left_end,
    ])
    return punch, die, sheet


def sections(part, unit, material=None, method: str = "air") -> list[Section]:
    """One to-scale side view per distinct setup, in setup-letter order."""
    del material, method        # the formed radius is already on each bend
    keys, letters = setup_keys(part), setup_letters(part)
    nums = bend_numbers(part)
    groups: dict[str, list[int]] = {}
    for bid in sorted(part.bends):
        groups.setdefault(keys[bid], []).append(bid)

    out = []
    for key, bids in groups.items():
        b = part.bends[bids[0]]
        t = b.thickness
        r = b.r_actual_or_cad
        pair = b.tool
        if pair is not None:
            v, d_ang = pair.die.v_opening, pair.die.angle
            p_r, p_ang = pair.punch.tip_radius, pair.punch.angle
            first = f"SETUP {letters[bids[0]]}: {pair.name}"
            second = (f"Punch R{unit.drawing_length(p_r, True)} {p_ang:g}°   "
                      f"Die V{unit.drawing_length(v, True)} {d_ang:g}°")
        else:
            v = b.v_die or 8.0 * t
            d_ang, p_r, p_ang = 88.0, r, 88.0
            first = f"SETUP {letters[bids[0]]}: no tooling from the library"
            second = f"Die V{unit.drawing_length(v, True)} (Advanced V-die)"
        angles = sorted({round(part.bends[i].angle_deg) for i in bids})
        third = ("Bend " if len(bids) == 1 else "Bends ") + ", ".join(
            str(nums[i]) for i in bids) + "   " + "/".join(f"{a}°" for a in angles) \
            + f"   R{unit.drawing_length(r, True)}  T{unit.drawing_length(t, True)}"
        punch, die, sheet = section_shapes(b.angle, r, t, v, d_ang, p_r, p_ang)
        out.append(Section(letters[bids[0]], key, bids, punch, die, sheet,
                           [first, second, third]))
    return out


def place_sections(secs: list[Section], flat, gap: float = 15.0) -> None:
    """Lay the sketches out in a row under the flat, left to right."""
    if not secs:
        return
    pts = flat.all_points()
    x = float(pts[:, 0].min()) if len(pts) else 0.0
    y_top = (float(pts[:, 1].min()) if len(pts) else 0.0) - gap
    for s in secs:
        lo, hi = s.lo, s.hi
        s.origin = np.array([x - lo[0], y_top - hi[1]])
        x += float(hi[0] - lo[0]) + gap
