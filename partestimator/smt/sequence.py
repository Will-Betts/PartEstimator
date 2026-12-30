"""The press brake bend sequence: an order that forms, checked in 3D.

WHAT IS CHECKED
---------------
For every step the part is folded into its state at that point -- the bends
already made formed, the rest flat -- from its own faces, using the unfold's
transforms (`unfold.solve`): each flange is placed by walking the bend tree
from the base flange, taking a bend's formed or its flat relative pose.

It is then placed in the press with the bend's line on the punch tip and its
inside facing the punch, in either of the two ways round (front and back
swapped), and tested twice:

    start  the bend not yet made: the part lying on the die, the punch at the
           top of its stroke
    end    the bend made: the part at its formed angle, punch at the bottom

against, in 3D:

    punch           its side profile (tip radius and angle, height, straight
                    or gooseneck with its relief), as long as the bend
    die             its V, angle, width and height, as long as the bend
    punch holder    a block above the punch, the press's length
    die holder/bed  a block below the die, the press's length
    side frames     behind the throat depth, outside the distance between them
    open height     the punch at the top of the stroke (start only)

The part is a cloud of points sampled over every flange face and every formed
bend face, both sides of the sheet. A point inside a tool by more than a small
tolerance is a hit. Points in the bend being made, and within V/2 + t of its
line, are where the tools are meant to touch, and are not tested.

Not checked: the part swinging up mid-stroke (only start and end), the back
gauge fingers, and the floor. Tools are taken to be as long as the bend
(sectioned tooling) with a little to spare at each end; a flange beyond that
passes the tools.

PUNCH AND DIE LENGTH
--------------------
When something stands near the ends of the bend -- the walls of a box,
already bent up over the punch or hanging down beside the die -- that tool is
made shorter: the longest that clears them, centered on the bend, as long as
it still covers the bend to within one thickness at each end. The step then
gives the length (`Step.punch_len`, `Step.die_len`). A wall closer in than
that is a hit. The die holder and bed under the die run the press's length
whatever the die's.

Each step also records how far each tool may reach each way before it meets
the part (`Step.win_punch`, `Step.win_die`: stations.Window), the punch's
horn ends separately: a horn's nose (HORN_DEPTH of the punch's height) passes
under what stands higher. A punch with horn pieces on the rack does not hit
where horns at its ends would clear. From these windows and the sections on
the rack the setups are laid out on the bed (stations.py, `Sequence.plan`).

GAUGE SIDE
----------
Of the two ways round, the one with the simpler part behind the die -- less
of it, by area -- is preferred: the smaller side goes to the back gauge and
the operator holds the bigger one. It weighs a little more than turning the
part round, less than turning it over (`GAUGE_COST`).

THE ORDER
---------
Best-first search over the bends made so far, with the press orientation of
each step, minimizing, in this order:

    setups   a change of tooling height between steps (and the first one):
             tooling of one total height can be staged on one bed. When the
             bed cannot hold that, the order keeping each pair together is
             tried too, and the one with fewer setups kept
    handling turning the part over (flip), end for end or round 90°

Every candidate step's check is cached, and the search has a budget; if no
complete collision-free order is found within it, the best partial order is
finished with the remaining bends (their collisions reported).

A hand-set order (`evaluate`) is checked step by step, each step put in the
press the way round that hits least and handles least.

BACK GAUGE
----------
At the start of each step: from the die's center line to the rearmost edge of
the part within the gauge fingers' height above the die (mm).
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .diag import LOGGER

#: A point must be this far inside a tool to count as a hit (mm), plus 0.1 t.
TOL_MM = 0.3
#: A horn piece's nose, as a share of the punch's height above its tip: part
#: higher than this passes over the nose (an assumption; horns vary).
HORN_DEPTH = 0.5

SETUP_COST = 1000.0
FLIP_COST = 10.0
TURN_COST = 4.0
#: Cost of having all of the part behind the die, rather than half or less
#: (scaled in between): more than a turn, so the part is turned round to put
#: its simpler side to the gauge; less than turning it over.
GAUGE_COST = 6.0


def gauge_cost(check) -> float:
    return GAUGE_COST * max(0.0, 2.0 * check.behind - 1.0)


# ---------------------------------------------------------------------------
# the press
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Press:
    """One press brake (mm). From Settings; the rest are typical values."""

    bed_length: float = 3048.0          # 10 ft
    housing_gap: float = 2540.0         # distance between the side frames
    throat_depth: float = 254.0         # side frame gap behind the tool line
    open_height: float = 381.0          # bed top to ram, ram fully up
    holder_half: float = 40.0           # punch holder / ram half thickness
    bed_half: float = 60.0              # die holder / bed half thickness
    finger_height: float = 20.0         # back gauge fingers above the die

    @classmethod
    def from_opts(cls, opts) -> Press:
        kw = {}
        for k in ("bed_length", "housing_gap", "throat_depth", "open_height"):
            v = getattr(opts, f"press_{k}", None)
            if v:
                kw[k] = float(v)
        return cls(**kw)


# ---------------------------------------------------------------------------
# tool profiles, in the press's side view (Y across, Z up), mm
# ---------------------------------------------------------------------------


def _arc(c, r, a0, a1, n=13) -> np.ndarray:
    t = np.linspace(a0, a1, n)
    return np.column_stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)])


def punch_profile(punch, r_formed: float, t: float, v: float) -> np.ndarray:
    """Punch side profile with its tip touching the origin, Z up.

    +Y is the front (operator side). A gooseneck's neck is set back toward
    -Y by its relief, so a return flange at the front clears it.
    """
    from .tooling import DEFAULT_ANGLE, STANDARD

    rp = punch.tip_radius if punch is not None else r_formed
    rp = max(min(rp, r_formed), 0.05 * t)
    angle = punch.angle if punch is not None else DEFAULT_ANGLE
    pa = math.radians(min(max(angle, 10.0), 170.0)) / 2.0
    H = punch.height_or_standard if punch is not None else STANDARD["punch_height"]
    d = punch.relief_or_standard if punch is not None else 0.0
    bw = max(6.35, 0.3 * v)

    tipc = np.array([0.0, rp])
    tip = _arc(tipc, rp, -(math.pi - pa), -pa)
    tr = tip[-1]
    flank = np.array([math.sin(pa), math.cos(pa)])
    zf = tr[1] + max(bw - tr[0], 0.0) / max(flank[0], 1e-6) * flank[1]
    zf = min(zf, 0.6 * H)
    if d <= 0:
        return np.vstack([tip, (bw, zf), (bw, H), (-bw, H), (-bw, zf)])
    z1 = min(zf + 0.12 * H, 0.5 * H)
    z2 = max(0.72 * H, z1 + 1.0)
    return np.vstack([tip, (bw, zf), (bw, z1), (bw - d, z1), (bw - d, z2), (bw, z2),
                      (bw, H), (-bw - d, H), (-bw - d, z1), (-bw, z1), (-bw, zf)])


def die_profile(die, v: float, top: float) -> np.ndarray:
    """Die side profile with its top face at Z = `top`."""
    from .tooling import DEFAULT_ANGLE, STANDARD, standard_die_width

    angle = die.angle if die is not None else DEFAULT_ANGLE
    da = math.radians(min(max(angle, 10.0), 170.0)) / 2.0
    W = die.width_or_standard if die is not None else standard_die_width(v)
    Hd = die.height_or_standard if die is not None else STANDARD["die_height"]
    depth = min((v / 2.0) / math.tan(da), 0.9 * Hd)
    return np.array([(-W / 2, top), (-v / 2, top), (0.0, top - depth), (v / 2, top),
                     (W / 2, top), (W / 2, top - Hd), (-W / 2, top - Hd)], float)


def formed_die_top(sweep: float, r: float, t: float, v: float) -> float:
    """Z of the die's top face with the bend made, the inside of the bend at
    Z = 0 under the punch tip: the outer face rests on the die shoulders."""
    half = min(max(sweep, math.radians(1.0)), math.radians(179.0)) / 2.0
    yc = (r + t - (v / 2.0) * math.sin(half)) / math.cos(half)
    return -(yc - r)


def _inside_by(poly: np.ndarray, pts: np.ndarray, tol: float) -> np.ndarray:
    """Points of (N,2) inside `poly` by more than `tol`."""
    from .drawing import _inside

    inside = _inside(poly, pts)
    if not inside.any() or tol <= 0:
        return inside
    idx = np.flatnonzero(inside)
    p = pts[idx]
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    L2 = np.maximum((ab * ab).sum(axis=1), 1e-18)
    ap = p[:, None, :] - a[None, :, :]
    s = np.clip((ap * ab[None]).sum(axis=2) / L2[None], 0.0, 1.0)
    closest = a[None] + s[..., None] * ab[None]
    dist = np.sqrt(((p[:, None, :] - closest) ** 2).sum(axis=2)).min(axis=1)
    inside[idx] = dist > tol
    return inside


# ---------------------------------------------------------------------------
# the part, sampled
# ---------------------------------------------------------------------------


def _plane_grid(loops: list, spacing: float) -> np.ndarray:
    """Points over a planar region given as [outer, *holes] 3D loops."""
    from .drawing import _inside

    outer = np.asarray(loops[0], float)
    if len(outer) < 3:
        return np.zeros((0, 3))
    c = outer.mean(axis=0)
    # A robust normal (Newell) for any simple polygon.
    nx = ny = nz = 0.0
    for i in range(len(outer)):
        x0, y0, z0 = outer[i]
        x1, y1, z1 = outer[(i + 1) % len(outer)]
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
    n = np.array([nx, ny, nz])
    if np.linalg.norm(n) < 1e-12:
        return outer
    n = n / np.linalg.norm(n)
    seed = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, seed)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    def to2(p):
        q = np.asarray(p, float) - c
        return np.column_stack([q @ e1, q @ e2])

    o2 = to2(outer)
    lo, hi = o2.min(axis=0), o2.max(axis=0)
    xs = np.arange(lo[0] + spacing / 2, hi[0], spacing)
    ys = np.arange(lo[1] + spacing / 2, hi[1], spacing)
    if len(xs) and len(ys):
        g = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T
        keep = _inside(o2, g)
        for h in loops[1:]:
            if len(h) >= 3:
                keep &= ~_inside(to2(h), g)
        g = g[keep]
    else:
        g = np.zeros((0, 2))
    pts2 = np.vstack([g] + [_densify(to2(lp), spacing) for lp in loops if len(lp) >= 2])
    return c + pts2[:, :1] * e1 + pts2[:, 1:2] * e2


def _densify(loop2: np.ndarray, step: float) -> np.ndarray:
    out = []
    for i in range(len(loop2)):
        a, b = loop2[i], loop2[(i + 1) % len(loop2)]
        n = max(1, int(np.linalg.norm(b - a) / step))
        out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(out) if out else np.zeros((0, 2))


def _bend_grid(bend, spacing: float) -> np.ndarray:
    """Points over a bend's inner and outer cylindrical faces (formed)."""
    from . import geom
    from .drawing import _inside

    if not bend.inner_loops or bend.axis_x_dir is None:
        return np.zeros((0, 3))
    d = geom.unit(bend.axis_dir)
    x = np.asarray(bend.axis_x_dir, float)
    x = geom.unit(x - (x @ d) * d)
    y = np.cross(d, x)
    out = []
    for r in (bend.r_inner, bend.r_inner + bend.thickness):
        for loop in bend.inner_loops:
            if len(loop) < 3:
                continue
            u, v = geom.cylinder_uv(loop, bend.axis_point, d, x, bend.u_mid)
            uv = np.column_stack([u * max(r, 1e-6), v])          # arc length, v
            lo, hi = uv.min(axis=0), uv.max(axis=0)
            us = np.arange(lo[0] + spacing / 2, hi[0], spacing)
            vs = np.arange(lo[1] + spacing / 2, hi[1], spacing)
            g = (np.array(np.meshgrid(us, vs)).reshape(2, -1).T
                 if len(us) and len(vs) else np.zeros((0, 2)))
            if len(g):
                g = g[_inside(uv, g)]
            g = np.vstack([g, uv])
            uu, vv = g[:, 0] / max(r, 1e-6), g[:, 1]
            out.append(np.asarray(bend.axis_point) + vv[:, None] * d
                       + r * (np.cos(uu)[:, None] * x + np.sin(uu)[:, None] * y))
    return np.vstack(out) if out else np.zeros((0, 3))


@dataclass
class _Model:
    """The part prepared for sequencing: points per flange and per bend in
    the formed frame, the bend tree, and each bend's flat relative pose."""

    base: int
    parent_bend: dict           # flange -> bend into it (None for the base)
    parent_of: dict             # bend -> parent flange
    child_of: dict              # bend -> child flange
    local: dict                 # bend -> 4x4 flat pose of child relative to parent
    sides: dict                 # flange -> (normal, origin, face, side) referenced
    flange_pts: dict            # flange -> (N,3)
    bend_pts: dict              # bend -> (N,3)
    order: list                 # flanges, parents before children
    flat_dir: dict              # bend -> unit 2D direction of its line on the flat


def _prepare(part, opts) -> _Model:
    from .graph import BendGraph
    from .unfold import solve

    result = solve(part, opts)
    graph = BendGraph.from_part(part)
    steps = graph.bfs(result.base)
    T = result.transforms
    parent_bend = {result.base: None}
    parent_of, child_of, local = {}, {}, {}
    order = [result.base]
    for s in steps:
        parent_bend[s.child] = s.bend
        parent_of[s.bend], child_of[s.bend] = s.parent, s.child
        local[s.bend] = np.linalg.inv(T[s.parent]) @ T[s.child]
        order.append(s.child)

    t = part.thickness
    span = 0.0
    for fl in part.flanges.values():
        for lp in fl.loops_for_side(0):
            if len(lp):
                span = max(span, float(np.ptp(np.asarray(lp)[:, :3], axis=0).max()))
    spacing = max(1.5 * t, span / 45.0, 0.5)

    flange_pts = {}
    for fid, fl in part.flanges.items():
        chunks = []
        for side in (0, 1):
            for region in fl.regions_for_side(side):
                if region:
                    chunks.append(_plane_grid(region, spacing))
        flange_pts[fid] = np.vstack(chunks) if chunks else np.zeros((0, 3))
    bend_pts = {bid: _bend_grid(b, spacing) for bid, b in part.bends.items()}
    n = np.asarray(result.base_normal, float)
    seed = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, seed)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    flat_dir = {}
    for bid, p in parent_of.items():
        v3 = T[p][:3, :3] @ np.asarray(part.bends[bid].axis_dir, float)
        v2 = np.array([v3 @ e1, v3 @ e2])
        flat_dir[bid] = v2 / max(np.linalg.norm(v2), 1e-12)
    return _Model(result.base, parent_bend, parent_of, child_of, local, result.sides,
                  flange_pts, bend_pts, order, flat_dir)


def _poses(model: _Model, formed: frozenset) -> dict:
    """Flange -> 4x4 placing its formed-frame points in the state where the
    bends in `formed` are made and the rest are flat."""
    P = {model.base: np.eye(4)}
    for fid in model.order[1:]:
        b = model.parent_bend[fid]
        p = model.parent_of[b]
        P[fid] = P[p] if b in formed else P[p] @ model.local[b]
    return P


def _apply(M, pts):
    return pts @ M[:3, :3].T + M[:3, 3]


# ---------------------------------------------------------------------------
# one step in the press
# ---------------------------------------------------------------------------


@dataclass
class Check:
    hits: list = field(default_factory=list)       # ("start"|"end", what)
    gauge: float | None = None                     # back gauge, mm
    punch_len: float | None = None                 # longest punch, when cut short
    die_len: float | None = None                   # longest die, when cut short
    behind: float = 0.0                            # share of the part behind the die
    win_punch: object = None                       # stations.Window of the punch
    win_die: object = None                         # stations.Window of the die

    @property
    def ok(self) -> bool:
        return not self.hits


def _frame(origin, x, z) -> np.ndarray:
    """4x4 from the state frame into the press: X along the bend, Z up."""
    x = x / np.linalg.norm(x)
    z = z - (z @ x) * x
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ origin
    return M


class Sequencer:
    """Checks steps and searches for an order. Build once per part state."""

    def __init__(self, part, opts, press: Press | None = None):
        self.part, self.opts = part, opts
        self.press = press or Press.from_opts(opts)
        self.model = _prepare(part, opts)
        self._cache: dict = {}
        self.checks = 0

    # -- geometry ----------------------------------------------------------

    def _v(self, b) -> float:
        if b.tool is not None:
            return float(b.tool.v_opening)
        return float(b.v_die or 8.0 * b.thickness)

    def _extent(self, bid, P):
        """The bend's axis point and direction in a state, and the extent of
        the bend along it (relative to the axis point)."""
        b = self.part.bends[bid]
        Pp = P[self.model.parent_of[bid]]
        a = _apply(Pp, np.asarray(b.axis_point, float)[None])[0]
        d = Pp[:3, :3] @ np.asarray(b.axis_dir, float)
        d /= np.linalg.norm(d)
        pts = self.model.bend_pts.get(bid)
        if pts is None or not len(pts):
            pts = self.model.flange_pts[self.model.child_of[bid]]
        along = (_apply(Pp, pts) - a) @ d
        return a, d, float(along.min()), float(along.max())

    def end_frame(self, formed: frozenset, bid: int, s: int):
        """State (bend made) -> press: the inside of the bend at the origin
        under the punch tip, X along the bend (sign `s`), Z up."""
        b = self.part.bends[bid]
        P = _poses(self.model, formed | {bid})
        a, d, lo, hi = self._extent(bid, P)
        # 'up' bisects the bend: from the middle of its arc toward the axis.
        u = b.u_mid
        dd = geom_unit(np.asarray(b.axis_dir, float))
        x = np.asarray(b.axis_x_dir, float) if b.axis_x_dir is not None else None
        Pp = P[self.model.parent_of[bid]]
        if x is not None:
            x = geom_unit(x - (x @ dd) * dd)
            y = np.cross(dd, x)
            radial = Pp[:3, :3] @ (math.cos(u) * x + math.sin(u) * y)
            up = -radial
        else:
            c = _apply(P[self.model.child_of[bid]],
                       self.model.flange_pts[self.model.child_of[bid]]).mean(axis=0)
            up = a - c
        up = up - (up @ d) * d
        up /= np.linalg.norm(up)
        origin = a + d * (lo + hi) / 2.0 - up * b.r_inner
        return _frame(origin, d * s, up), P, (hi - lo) / 2.0

    def start_frame(self, formed: frozenset, bid: int, s: int):
        """State (bend not made) -> press: the sheet lying on the die, the
        middle of the bend zone on its inside face at the origin."""
        b, model = self.part.bends[bid], self.model
        P = _poses(model, formed)
        a, d, lo, hi = self._extent(bid, P)
        p = model.parent_of[bid]
        Pp = P[p]
        n_p, o_p, _f, _side = model.sides[p]
        n0 = Pp[:3, :3] @ np.asarray(n_p, float)
        o0 = _apply(Pp, np.asarray(o_p, float)[None])[0]
        up = n0 if (a - o0) @ n0 >= 0 else -n0     # toward the axis: the inside
        foot = a - up * b.r_inner                  # parent's tangent line, inside
        cp = _apply(Pp, model.flange_pts[p]).mean(axis=0) \
            if len(model.flange_pts[p]) else foot - up
        across = foot - cp
        across -= (across @ d) * d + (across @ up) * up
        n = np.linalg.norm(across)
        across = across / n if n > 1e-9 else np.zeros(3)
        origin = foot + d * (lo + hi) / 2.0 + across * max(b.flat_width, 0.0) / 2.0
        return _frame(origin, d * s, up), P, (hi - lo) / 2.0

    def _points(self, M, P, formed, skip_bend=None):
        """(N,3) part points in the press. A bend not yet made is flat
        between its flanges and left out (a strip as wide as the zone)."""
        chunks = []
        for fid, pts in self.model.flange_pts.items():
            if len(pts):
                chunks.append(_apply(M @ P[fid], pts))
        for bid in formed:
            pts = self.model.bend_pts.get(bid)
            if bid == skip_bend or pts is None or not len(pts):
                continue
            chunks.append(_apply(M @ P[self.model.parent_of[bid]], pts))
        return np.vstack(chunks) if chunks else np.zeros((0, 3))

    # -- the check -----------------------------------------------------------

    def check(self, formed, bid: int, s: int) -> Check:
        formed = frozenset(formed)
        key = (formed, bid, s)
        hit = self._cache.get(key)
        if hit is None:
            self.checks += 1
            hit = self._check(formed, bid, s)
            self._cache[key] = hit
        return hit

    def _check(self, formed: frozenset, bid: int, s: int) -> Check:
        b = self.part.bends[bid]
        t, r, v = b.thickness, b.r_actual_or_cad, self._v(b)
        punch = b.tool.punch if b.tool is not None else None
        die = b.tool.die if b.tool is not None else None
        tol = TOL_MM + 0.1 * t
        out = Check()
        prof = punch_profile(punch, r, t, v)

        M, P, half_len = self.end_frame(formed, bid, s)
        top = formed_die_top(b.angle, r, t, v)
        pts_e = self._points(M, P, formed | {bid}, skip_bend=bid)
        near = pts_e[:, 1] ** 2 + pts_e[:, 2] ** 2 < (v / 2.0 + t) ** 2
        pts_e = pts_e[~near]
        die_e = die_profile(die, v, top)

        M, P, half_s = self.start_frame(formed, bid, s)
        H_p = float(prof[:, 1].max())
        H_d = die.height_or_standard if die is not None else _standard("die_height")
        gap = self.press.open_height - H_p - H_d   # die top to punch tip, ram up
        pts_s = self._points(M, P, formed)
        prof_s = prof + np.array([0.0, gap - t])

        # The punch and the die: each as long as the bend and a little, or
        # shorter to clear what stands near its ends -- down to the bend less
        # t at each end.
        full = half_len + max(2.0 * t, 5.0)
        die_s = die_profile(die, v, -t)

        def length(e_prof, s_prof):
            block = min(_punch_block(pts_e, full, e_prof, tol),
                        _punch_block(pts_s, full, s_prof, tol))
            if block < full:
                return max(block - tol, half_len - t), True
            return full, False

        punch_half, cut = length(prof, prof_s)
        if cut:
            out.punch_len = 2.0 * punch_half
        die_half, cut = length(die_e, die_s)
        if cut:
            out.die_len = 2.0 * die_half

        # How far each tool may reach each way, for the stations
        # (stations.Window); a horn end only meets what is low enough to
        # be beside its nose.
        from .stations import Window

        def lims(frames, zcut=None):
            got = []
            for sign in (1, -1):
                got.append(min(_side_block(p, poly, sign, tol,
                                           None if zcut is None else zc)
                               for p, poly, zc in frames))
            return got

        horn_z = HORN_DEPTH * H_p
        pf = [(pts_e, prof, float(prof[:, 1].min()) + horn_z),
              (pts_s, prof_s, float(prof_s[:, 1].min()) + horn_z)]
        bp, bn = lims(pf)
        hp, hn = lims(pf, zcut=True)
        need = half_len - t
        out.win_punch = Window(half_len, need, bp, bn, hp, hn)
        dp, dn = lims([(pts_e, die_e, None), (pts_s, die_s, None)])
        out.win_die = Window(half_len, need, dp, dn)
        horns_clear = False
        if punch is not None and punch.has_horns:
            hl = punch.horn_or_standard
            horns_clear = all(lb >= need or min(lh, lb + hl) >= need
                              for lb, lh in ((bp, hp), (bn, hn)))

        for f in self._hits(pts_e, half_len, t, tol, prof, die_e, top, die,
                            punch_half=punch_half, die_half=die_half):
            if not (horns_clear and f == "punch"):
                out.hits.append(("end", f))
        for f in self._hits(pts_s, half_s, t, tol, prof_s, die_s, -t,
                            die, open_height=True, punch_half=punch_half,
                            die_half=die_half):
            if not (horns_clear and f.startswith("punch")):
                out.hits.append(("start", f))
        out.gauge = self._gauge(pts_s, t)
        if len(pts_s):
            off = np.abs(pts_s[:, 1]) > v / 2.0
            n_b = int((pts_s[off, 1] < 0).sum())
            n_f = int((pts_s[off, 1] > 0).sum())
            out.behind = n_b / max(n_b + n_f, 1)
        return out

    def _hits(self, pts, half_len, t, tol, punch_yz, die_yz, die_top, die,
              open_height=False, punch_half=None, die_half=None) -> list[str]:
        if not len(pts):
            return []
        press = self.press
        X, Y, Z = pts[:, 0], pts[:, 1], pts[:, 2]
        found = []
        full = half_len + max(2.0 * t, 5.0)
        ph = full if punch_half is None else punch_half
        YZ = np.column_stack([Y, Z])
        yz = YZ[np.abs(X) <= ph + 1e-9]
        if len(yz) and _inside_by(punch_yz, yz, tol).any():
            found.append("punch, ram up (open height)" if open_height else "punch")
        dh = full if die_half is None else die_half
        yz = YZ[np.abs(X) <= dh + 1e-9]
        if len(yz) and _inside_by(die_yz, yz, tol).any():
            found.append("die")
        H_p = float(punch_yz[:, 1].max())
        H_d = die.height_or_standard if die is not None else _standard("die_height")
        in_bed = np.abs(X) <= press.bed_length / 2.0
        if (in_bed & (Z > H_p + tol) & (np.abs(Y) < press.holder_half)).any():
            found.append("ram / punch holder" if not open_height else
                         "ram, ram up (open height)")
        if (in_bed & (Z < die_top - H_d - tol) & (np.abs(Y) < press.bed_half)).any():
            found.append("bed / die holder")
        if ((np.abs(X) > press.housing_gap / 2.0) & (Y < -press.throat_depth)).any():
            found.append("side frame (throat)")
        return found

    def _gauge(self, pts, t) -> float | None:
        """Die center line to the rearmost part edge at finger height."""
        if not len(pts):
            return None
        band = (pts[:, 2] >= -t - 0.5) & (pts[:, 2] <= self.press.finger_height) \
            & (pts[:, 1] < 0)
        return float(-pts[band, 1].min()) if band.any() else None

    # -- handling ---------------------------------------------------------------

    def handling(self, prev, now) -> tuple[bool, bool]:
        """(turned over, turned round) between two steps, each (bend, side).

        Turned over: the bends go opposite ways (up / down), so the other face
        of the sheet has to be on top. Turned round: the part sits in the press
        rotated by more than 45 degrees about the vertical (end for end, or
        round 90), judged on the flat -- the press's X is the bend line times
        the side, and a turned-over part is seen mirrored.
        """
        if prev is None or now is None:
            return False, False
        (b0, s0), (b1, s1) = prev, now
        k0 = self.part.bends[b0].direction or 1
        k1 = self.part.bends[b1].direction or 1
        flip = k0 != k1
        x0 = self.model.flat_dir[b0] * s0
        x1 = self.model.flat_dir[b1] * s1
        if flip:
            # Turning over about X or about Y; the operator takes whichever
            # needs no turn as well: only the line's slope matters.
            ang = abs(math.atan2(x0[0] * x1[1] - x0[1] * x1[0], x0 @ x1))
            ang = min(ang, math.pi - ang)
        else:
            ang = abs(math.atan2(x0[0] * x1[1] - x0[1] * x1[0], x0 @ x1))
        return bool(flip), bool(ang > math.radians(45.0))


def _punch_block(pts, full_half, punch_yz, tol) -> float:
    """|X| of the nearest part point inside the punch's side profile, within
    `full_half` of the middle -- or `full_half` + 1 when none is."""
    if not len(pts):
        return full_half + 1.0
    ax = np.abs(pts[:, 0])
    sel = ax <= full_half
    if not sel.any():
        return full_half + 1.0
    inside = _inside_by(punch_yz, pts[sel][:, 1:3], tol)
    return float(ax[sel][inside].min()) if inside.any() else full_half + 1.0


def _side_block(pts, poly, sign: int, tol: float, zmax=None) -> float:
    """How far from the middle (along +X for `sign` 1, -X for -1) a tool
    of side profile `poly` can reach before it meets a part point, less
    `tol`; infinite when nothing is in its way. With `zmax`, only points no
    higher than that count (a horn's nose)."""
    if not len(pts):
        return math.inf
    sx = pts[:, 0] * sign
    sel = sx > 0
    if zmax is not None:
        sel &= pts[:, 2] <= zmax
    if not sel.any():
        return math.inf
    inside = _inside_by(poly, pts[sel][:, 1:3], tol)
    return float(sx[sel][inside].min()) - tol if inside.any() else math.inf


def geom_unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _standard(key: str) -> float:
    from .tooling import STANDARD

    return STANDARD[key]


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


@dataclass
class Step:
    number: int
    bend_id: int
    side: int                   # +1 / -1: which way round in the press
    setup: str                  # punch / die pair name, or the CAD key
    flip: bool = False          # turn the part over before this step
    turn: bool = False          # turn it round (end for end / 90°)
    gauge: float | None = None  # back gauge, die center to flange edge, mm
    hits: list = field(default_factory=list)
    punch_len: float | None = None   # longest punch that clears, when cut short
    die_len: float | None = None     # longest die that clears, when cut short
    win_punch: object = None         # stations.Window
    win_die: object = None
    setup_no: int | None = None      # the setup it is made in (stations.Plan)
    station: int | None = None       # its station there, from the operator's left

    @property
    def ok(self) -> bool:
        return not self.hits

    def handling_text(self) -> str:
        parts = []
        if self.flip:
            parts.append("flip over")
        if self.turn:
            parts.append("turn round")
        return ", ".join(parts)


@dataclass
class Sequence:
    steps: list[Step] = field(default_factory=list)
    complete: bool = True       # every step collision-free
    manual: bool = False        # the order was set by hand
    checks: int = 0
    note: str = ""
    sequencer: object = field(default=None, repr=False, compare=False)
    plan: object = None          # stations.Plan: the setups on the bed

    def order(self) -> list[int]:
        return [s.bend_id for s in self.steps]

    def step_of(self, bend_id: int) -> Step | None:
        return next((s for s in self.steps if s.bend_id == bend_id), None)

    @property
    def setups(self) -> int:
        if self.plan is not None and self.plan.setups:
            return len(self.plan.setups)
        n, last = 0, None
        for s in self.steps:
            if s.setup != last:
                n += 1
                last = s.setup
        return n

    @property
    def handling(self) -> int:
        return sum(int(s.flip) + int(s.turn) for s in self.steps)


def _key(bend) -> str:
    return bend.tool.name if bend.tool is not None else \
        f"R{bend.r_actual_or_cad:.3f} V{bend.v_die:.2f}"


def _heights(bend) -> tuple[float, float]:
    """(punch, die) heights of a bend's tooling, standard where not given."""
    p = bend.tool.punch if bend.tool is not None else None
    d = bend.tool.die if bend.tool is not None else None
    return (p.height_or_standard if p is not None else _standard("punch_height"),
            d.height_or_standard if d is not None else _standard("die_height"))


def _stage_key(bend) -> str:
    """Bends whose tooling stands the same total height can be staged side
    by side in one setup, so the search counts a setup per height."""
    from .stations import HEIGHT_TOL

    return f"H{round(sum(_heights(bend)) / max(HEIGHT_TOL, 1e-3))}"


def _check(seq: Sequencer, formed, bid, s) -> Check:
    return seq.check(frozenset(formed), bid, s)


def find(part, opts, press: Press | None = None, budget_s: float = 8.0,
         max_checks: int = 6000) -> Sequence:
    """The best collision-free order found within the budget.

    Setups are counted first by tooling height, since tooling of one total
    height can be staged side by side on the bed. When the bed cannot hold
    what that order asks of it, the order that keeps each punch / die pair
    together is tried as well, and the one with fewer setups kept."""
    if not part.bends:
        return Sequence()
    seq = Sequencer(part, opts, press)
    ids = sorted(part.bends)
    t0 = time.time()
    staged = {b: _stage_key(part.bends[b]) for b in ids}
    out = _search(seq, ids, staged, budget_s, max_checks)
    if out.plan is not None and len(out.plan.setups) > len(set(staged.values())):
        pairs = {b: _key(part.bends[b]) for b in ids}
        left = max(budget_s - (time.time() - t0), 0.25 * budget_s)
        other = _search(seq, ids, pairs, left, seq.checks + max_checks)
        if (not other.complete, other.setups, other.handling) < \
                (not out.complete, out.setups, out.handling):
            out = other
    return out


def _search(seq: Sequencer, ids, keys, budget_s, max_checks) -> Sequence:
    """Best-first search for the order, a setup counted at each change of
    `keys` (bend -> key)."""
    part, opts, press = seq.part, seq.opts, seq.press
    t0 = time.time()

    def h(remaining, last_key):
        ks = {keys[b] for b in remaining}
        return SETUP_COST * (len(ks) - (1 if last_key in ks else 0))

    # (f = g + h, tiebreak, g, formed, last_bend, last_side, path)
    heap = [(h(ids, None), 0, 0.0, frozenset(), None, None, ())]
    best_g: dict = {}
    counter = 1
    best_partial = ((), 0, float("inf"))
    found_path = None
    timed_out = False
    while heap:
        f, _tb, g, formed, last_b, last_s, path = heapq.heappop(heap)
        if len(formed) == len(ids):
            found_path = path
            break
        if time.time() - t0 > budget_s or seq.checks > max_checks:
            timed_out = True
            break
        state = (formed, last_b, last_s)
        if best_g.get(state, float("inf")) < g:
            continue
        if len(path) > len(best_partial[0]) or (
                len(path) == len(best_partial[0]) and g < best_partial[2]):
            best_partial = (path, len(path), g)
        last_key = keys[last_b] if last_b is not None else None
        prev = (last_b, last_s) if last_b is not None else None
        for b in ids:
            if b in formed:
                continue
            for s in (1, -1):
                c = _check(seq, formed, b, s)
                if not c.ok:
                    continue
                flip, turn = seq.handling(prev, (b, s))
                cost = (SETUP_COST if keys[b] != last_key else 0.0) \
                    + FLIP_COST * flip + TURN_COST * turn + gauge_cost(c)
                g2 = g + cost
                nf = formed | {b}
                st = (nf, b, s)
                if g2 >= best_g.get(st, float("inf")):
                    continue
                best_g[st] = g2
                rem = [x for x in ids if x not in nf]
                heapq.heappush(heap, (g2 + h(rem, keys[b]), counter, g2, nf, b, s,
                                      path + ((b, s),)))
                counter += 1

    if found_path is not None:
        return _build(seq, list(found_path), manual=False)
    # No complete order within the budget: finish the best partial one.
    order = [b for b, _s in best_partial[0]]
    rest = [b for b in ids if b not in order]
    out = evaluate(part, opts, order + rest, press, _seq=seq)
    out.manual = False
    out.complete = all(s.ok for s in out.steps)
    out.note = ("No collision-free order was found"
                + (" within the search budget" if timed_out else "")
                + "; the steps that hit are marked.")
    LOGGER.info("bend sequence: %s after %d checks", out.note, seq.checks)
    return out


def _build(seq: Sequencer, path, manual: bool) -> Sequence:
    steps, formed, prev = [], set(), None
    for i, (b, s) in enumerate(path, start=1):
        c = _check(seq, formed, b, s)
        flip, turn = seq.handling(prev, (b, s))
        steps.append(Step(i, b, s, _key(seq.part.bends[b]), flip, turn, c.gauge,
                          list(c.hits), c.punch_len, c.die_len, c.win_punch, c.win_die))
        prev = (b, s)
        formed.add(b)
    out = Sequence(steps, all(st.ok for st in steps), manual, seq.checks,
                   sequencer=seq)
    try:
        out.plan = plan_stations(seq, out)
    except Exception:  # noqa: BLE001 -- the order stands without the bed plan
        LOGGER.exception("the setups could not be planned on the bed")
        out.plan = None
    if out.plan is not None:
        for st in steps:
            st.setup_no, st.station = out.plan.by_step.get(st.number, (None, None))
    return out


def _step_frames(seq: Sequencer, formed, bid: int, s: int) -> list:
    """The part in the press at the end and the start of a step, with where
    its own punch tip and die top are: [(points, tip_z, die_top), ...]."""
    b = seq.part.bends[bid]
    t, r, v = b.thickness, b.r_actual_or_cad, seq._v(b)
    H_p, H_d = _heights(b)
    M, P, _h = seq.end_frame(formed, bid, s)
    pts_e = seq._points(M, P, formed | {bid}, skip_bend=bid)
    top = formed_die_top(b.angle, r, t, v)
    Ms, Ps, _h = seq.start_frame(formed, bid, s)
    pts_s = seq._points(Ms, Ps, formed)
    gap = seq.press.open_height - H_p - H_d
    return [(pts_e, 0.0, top), (pts_s, gap - t, -t)]


def plan_stations(seq: Sequencer, sequence: Sequence):
    """The setups on the bed for this order (stations.plan), with the gap
    between two stations the part needs: while it is formed at one, nothing
    of it inside the tools of the next."""
    from .stations import GAP_CLEAR, StepNeed, plan

    part = seq.part
    order = sequence.order()
    needs, frames, bends = [], {}, {}
    for i, st in enumerate(sequence.steps):
        b = part.bends[st.bend_id]
        if st.win_punch is None or st.win_die is None:
            return None
        hp, hd = _heights(b)
        pair = b.tool
        needs.append(StepNeed(st.number, _key(b), pair.punch if pair else None,
                              pair.die if pair else None, hp + hd,
                              st.win_punch, st.win_die))
        bends[st.number] = b
        frames[st.number] = (frozenset(order[:i]), st.bend_id, st.side)
    geo: dict = {}

    def frames_of(n):
        if n not in geo:
            geo[n] = _step_frames(seq, *frames[n])
        return geo[n]

    def profiles(station, at_bend, frame_tip, frame_top):
        """The station's punch and die in another step's frame."""
        b0 = bends[station.steps[0]]
        hp0, hd0 = _heights(at_bend)
        hp, hd = _heights(b0)
        v = seq._v(b0)
        prof = punch_profile(station.punch, b0.r_actual_or_cad, b0.thickness, v)
        prof = prof + np.array([0.0, frame_tip + hp0 - hp])
        die = die_profile(station.die, v, frame_top + hd - hd0)
        return prof, die

    def overhang(station, other, sign):
        """How far the part, at `station`, reaches past its end on side
        `sign` into `other`'s tools."""
        worst = 0.0
        end = station.extent / 2.0
        for n in station.steps:
            b = bends[n]
            o = station.offsets.get(n, 0.0)
            tol = TOL_MM + 0.1 * b.thickness
            for pts, tip, top in frames_of(n):
                if not len(pts):
                    continue
                x = (pts[:, 0] + o) * sign - end
                sel = x > 0
                if not sel.any():
                    continue
                prof, die = profiles(other, b, tip, top)
                yz = pts[sel][:, 1:3]
                hit = _inside_by(prof, yz, tol) | _inside_by(die, yz, tol)
                if hit.any():
                    worst = max(worst, float(x[sel][hit].max()))
        return worst

    def gap_fn(left, right):
        # `left` stands at larger X: the part at `left` reaches toward -X.
        return GAP_CLEAR + max(overhang(left, right, -1), overhang(right, left, 1))

    return plan(needs, seq.press.bed_length, gap_fn)


def evaluate(part, opts, order: list[int], press: Press | None = None,
             _seq: Sequencer | None = None) -> Sequence:
    """Check a given order, each step the way round that hits least, then
    handles least."""
    seq = _seq or Sequencer(part, opts, press)
    formed, prev, path = set(), None, []
    for b in order:
        best = None
        for s in (1, -1):
            c = _check(seq, formed, b, s)
            flip, turn = seq.handling(prev, (b, s))
            score = (len(c.hits), FLIP_COST * flip + TURN_COST * turn + gauge_cost(c))
            if best is None or score < best[0]:
                best = (score, s)
        path.append((b, best[1]))
        prev = (b, best[1])
        formed.add(b)
    out = _build(seq, path, manual=True)
    if not out.complete:
        out.note = "This order does not form; the steps that hit are marked."
    return out


def _section(loop: np.ndarray) -> list[np.ndarray]:
    """Where the plane X = 0 cuts a closed 3D loop: its (2,2) YZ segments."""
    q = np.asarray(loop, float)
    if len(q) < 3:
        return []
    x = q[:, 0]
    cuts = []
    for k in range(len(q)):
        a, b = q[k], q[(k + 1) % len(q)]
        if (a[0] > 0) != (b[0] > 0):
            f = a[0] / (a[0] - b[0])
            cuts.append((a + f * (b - a))[1:3])
    if len(cuts) < 2 or x.min() > 0 or x.max() < 0:
        return []
    c = np.asarray(cuts)
    axis = c[np.argmax(np.linalg.norm(c - c[0], axis=1))] - c[0]
    c = c[np.argsort(c @ axis)]
    return [c[k:k + 2] for k in range(0, len(c) - 1, 2)]


def _side_view(seq: Sequencer, M, P, made) -> tuple[list, list]:
    """The part in the press frame, seen from the side: (cut, beyond) --
    its section at the middle of the bend (X = 0), and the outlines of the
    faces that the section misses (a box's end walls)."""
    part, model = seq.part, seq.model
    cut, beyond = [], []
    for fid, fl in part.flanges.items():
        for side in (0, 1):
            for region in fl.regions_for_side(side):
                if not region or len(region[0]) < 2:
                    continue
                q = _apply(M @ P[fid], np.asarray(region[0], float)[:, :3])
                segs = _section(q)
                if segs:
                    cut += segs
                elif side == 0:
                    beyond.append(np.vstack([q[:, 1:3], q[:1, 1:3]]))
    for bid, bb in part.bends.items():
        if bb.axis_x_dir is None or bid not in model.parent_of:
            continue
        dd = geom_unit(np.asarray(bb.axis_dir, float))
        Pp = M @ P[model.parent_of[bid]]
        Pc = M @ P[model.child_of[bid]]
        if abs(float((Pp[:3, :3] @ dd) @ np.array([1.0, 0.0, 0.0]))) < 0.9:
            continue                         # across the view: not cut as an arc
        x = geom_unit(np.asarray(bb.axis_x_dir, float) - (np.asarray(bb.axis_x_dir) @ dd) * dd)
        y = np.cross(dd, x)
        u = np.linspace(bb.u_min, bb.u_max, 16)
        for rr in (bb.r_inner, bb.r_inner + bb.thickness):
            arc = np.asarray(bb.axis_point) + rr * (np.cos(u)[:, None] * x
                                                    + np.sin(u)[:, None] * y)
            if bid in made:
                cut.append(_apply(Pp, arc)[:, 1:3])
                continue
            # Not made: flat between the flanges -- each end of the arc where
            # the flange it touches has put it.
            cp = model.flange_pts[model.parent_of[bid]]
            near0 = (np.linalg.norm(cp - arc[0], axis=1).min() if len(cp) else 0.0) <= \
                (np.linalg.norm(cp - arc[-1], axis=1).min() if len(cp) else 1.0)
            e_par, e_chi = (arc[0], arc[-1]) if near0 else (arc[-1], arc[0])
            seg = np.vstack([_apply(Pp, e_par[None]), _apply(Pc, e_chi[None])])
            cut.append(seg[:, 1:3])
    return cut, beyond


def step_view(seq: Sequencer, sequence: Sequence, index: int) -> dict:
    """The side view of one step, in the press frame (Y across, Z up, mm):

        part     [(N,2)] the part with the bend made, cut at the middle of
                 the bend: flange faces edge-on, formed bends as arcs
        beyond   [(N,2)] outlines of faces the cut misses (walls standing at
                 the ends of the bend), to draw faint
        start    [(N,2)] the part as it lies on the die before the bend
        punch, die   (N,2) profiles
        gauge    die center to the gauged edge at the start, mm, or None
        punch_len    the longest punch that clears, when cut short, or None
    """
    st = sequence.steps[index]
    formed = frozenset(sequence.order()[:index])
    b = seq.part.bends[st.bend_id]
    M, P, _half = seq.end_frame(formed, st.bend_id, st.side)
    lines, beyond = _side_view(seq, M, P, formed | {st.bend_id})
    Ms, Ps, _h = seq.start_frame(formed, st.bend_id, st.side)
    start, _b = _side_view(seq, Ms, Ps, formed)
    v = seq._v(b)
    r, t = b.r_actual_or_cad, b.thickness
    pair = b.tool
    top = formed_die_top(b.angle, r, t, v)
    # The start is drawn on the same die: lift it from its own die top (-t).
    start = [ln + np.array([0.0, top + t]) for ln in start]
    return {
        "part": lines,
        "beyond": beyond,
        "start": start,
        "punch": punch_profile(pair.punch if pair else None, r, t, v),
        "die": die_profile(pair.die if pair else None, v, top),
        "die_top": top,
        "gauge": st.gauge,
        "punch_len": st.punch_len,
        "die_len": st.die_len,
    }


def _newell(q: np.ndarray) -> np.ndarray:
    n = np.zeros(3)
    for k in range(len(q)):
        a, b = q[k], q[(k + 1) % len(q)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]),
                       (a[0] - b[0]) * (a[1] + b[1])])
    L = float(np.linalg.norm(n))
    return n / L if L > 1e-12 else n


def top_view(seq: Sequencer, sequence: Sequence, index: int) -> dict:
    """The plan view of one step as the part is loaded, seen from above the
    press (mm): X along the bend line, Y across it, +Y toward the operator,
    the middle of the bend at the origin.

        faces    [((N,2) outline, lying)] every flange face, `lying` for one
                 that lies flat (a wall standing up is drawn as its outline)
        bend     (x0, x1) the bend being made, along Y = 0
        punch    half the punch's length (cut short or the full working length)
        die      (half its length, half its width)
        gauge    die center to the gauged edge (Y = -gauge), or None
    """
    st = sequence.steps[index]
    formed = frozenset(sequence.order()[:index])
    b = seq.part.bends[st.bend_id]
    M, P, half = seq.start_frame(formed, st.bend_id, st.side)
    faces = []
    for fid, fl in seq.part.flanges.items():
        for region in fl.regions_for_side(0):
            if not region or len(region[0]) < 3:
                continue
            q = _apply(M @ P[fid], np.asarray(region[0], float)[:, :3])
            faces.append((q[:, :2].copy(), abs(float(_newell(q)[2])) > 0.5))
    t = b.thickness
    full = half + max(2.0 * t, 5.0)
    die = b.tool.die if b.tool is not None else None
    from .tooling import standard_die_width

    v = seq._v(b)
    die_w = die.width_or_standard if die is not None else standard_die_width(v)
    return {
        "faces": faces,
        "bend": (-half, half),
        "punch": (st.punch_len / 2.0) if st.punch_len else full,
        "die": ((st.die_len / 2.0) if st.die_len else full, die_w / 2.0),
        "gauge": st.gauge,
    }


def step_force(part, opts, bend, unit) -> float:
    """Estimated air bending force for the whole bend, in `unit`'s force
    unit (tons for inch, metric tons for mm). See materials.air_bend_tonnage."""
    from .materials import air_bend_tonnage
    from .report import resolve_material

    v = float(bend.tool.v_opening) if bend.tool is not None else \
        float(bend.v_die or 8.0 * bend.thickness)
    L = bend.length_material
    if L <= 0 or v <= 0:
        return 0.0
    return air_bend_tonnage(L, bend.thickness, v, resolve_material(part, opts),
                            newtons_per_unit=unit.newtons_per_force_unit)


# ---------------------------------------------------------------------------
# tooling that would clear a collision
# ---------------------------------------------------------------------------

#: Tried for a step that hits the punch or ram (mm): straight punches taller
#: than the one in use, then goosenecks by relief, each at these heights.
PUNCH_HEIGHTS = (101.6, 127.0, 152.4, 203.2)
GOOSENECK_RELIEFS = (25.0, 40.0, 50.0, 65.0, 80.0, 100.0)
#: Die heights tried for a step that hits the bed or die holder (mm).
DIE_HEIGHTS = (63.5, 88.9, 101.6, 127.0)


@dataclass(frozen=True)
class Fix:
    """The least change of punch and / or die that clears a step."""

    pair: object                # tooling.ToolPair that clears it
    text: str                   # e.g. "a gooseneck punch with 50 mm relief"


def suggest_fix(sequence: Sequence, index: int, unit=None) -> Fix | None:
    """Tooling that would let step `index` be made where it stands, or None.

    Variants of the step's own punch and die are checked in order of how
    much they change: taller straight punch, gooseneck (smallest relief,
    then height), narrower die, taller die, then a gooseneck with a narrower
    die. The first that clears the step, either way round, is returned."""
    from dataclasses import replace

    from .tooling import Die, Punch, ToolPair

    seq = sequence.sequencer
    if seq is None:
        return None
    st = sequence.steps[index]
    if st.ok:
        return None
    part = seq.part
    b = part.bends[st.bend_id]
    formed = frozenset(sequence.order()[:index])
    what = " ".join(w for _when, w in st.hits)
    v = seq._v(b)
    base = b.tool or ToolPair(Punch("CAD", b.r_actual_or_cad), Die("CAD", v))
    p0, d0 = base.punch, base.die
    H0 = p0.height_or_standard
    W0 = d0.width_or_standard
    Hd0 = d0.height_or_standard

    def L(mm):
        return unit.length(mm) if unit is not None else f"{mm:.1f} mm"

    punches = [(None, p0)]
    if "punch" in what or "ram" in what:
        for H in PUNCH_HEIGHTS:
            if H > H0 + 1e-6:
                punches.append((f"a straight punch at least {L(H)} tall",
                                replace(p0, height=H, recommended=True)))
        for rel in GOOSENECK_RELIEFS:
            for H in PUNCH_HEIGHTS:
                if H >= H0 - 1e-6:
                    punches.append((
                        f"a gooseneck punch with at least {L(rel)} relief"
                        + (f", {L(H)} tall" if H > H0 + 1e-6 else ""),
                        replace(p0, height=H, style="gooseneck", relief=rel,
                                recommended=True)))
    dies = [(None, d0)]
    if "die" in what or "bed" in what:
        floor = max(v + 6.0, 1.15 * v)
        for w in sorted({max(floor, x) for x in (v + 20.0, v + 12.0, v + 6.0,
                                                 1.15 * v)}, reverse=True):
            if w < W0 - 1e-6:
                dies.append((f"a die no wider than {L(w)}",
                             replace(d0, width=w, recommended=True)))
        for H in DIE_HEIGHTS:
            if H > Hd0 + 1e-6:
                dies.append((f"a die at least {L(H)} tall",
                             replace(d0, height=H, recommended=True)))

    trials = [(p, d) for p in punches for d in dies if p[0] or d[0]]
    trials.sort(key=lambda pd: (bool(pd[0][0]) + bool(pd[1][0])))   # one change first
    saved = b.tool
    try:
        for (pt, p), (dt, d) in trials:
            b.tool = ToolPair(p, d)
            if any(seq._check(formed, st.bend_id, s).ok for s in (1, -1)):
                text = " with ".join(x for x in (pt, dt) if x)
                return Fix(ToolPair(p, d), text)
    finally:
        b.tool = saved
    return None
