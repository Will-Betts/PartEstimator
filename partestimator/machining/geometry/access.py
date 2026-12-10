"""Tool access: which faces a flat end mill can finish, and which tool it takes.

The finishing estimate used to price faces by their surface type alone: flat
faces at the end-mill rate, every curved face at the ball-nose rate. That
misses two things a machinist sees at once:

  * A cylinder or cone whose axis runs along the spindle -- a wall corner
    radius, a round boss, a circular pocket, a drafted wall -- is cut by the
    SIDE of the end mill in the same profile pass as the straight walls. It
    is not ball-nose work.
  * A face can only be finished by a tool that fits: a pocket corner tighter
    than the cutter, a slot narrower than it, a wall under an overhang or
    deeper than the tool reaches.

So access is simulated, the way a CAM z-map simulation does it:

  1. For each setup direction (the stock's top and bottom, then its four
     sides) the part is projected onto a grid: the HEIGHT MAP, the highest
     point of the part over each cell, seen from the tool's side.
  2. A flat end mill of radius r coming down from that side can put its
     centre wherever no part material within r stands above the level it is
     cutting at. The ground it sweeps is everything within r of those
     centres. At a given level L that is two distance transforms:

         blocked  = height map > L
         centres  = distance to blocked  >  r
         swept    = distance to centres  <= r

     A prismatic part has a handful of distinct heights, and the answer only
     changes when L crosses one, so few levels are needed.
  3. Each flat face and each spindle-parallel curved face is sampled. A
     sample is finished by the tool if the tool sweeps the open side of it
     (just outside a wall, on top of a floor) at the sample's own height,
     no deeper than the tool's reach (REACH_DIAMETERS x its diameter, from
     the top of the part on that side).

Tools are tried largest first (TOOLS_IN): the standard 1/2" finisher, then
1/4" and 1/8". What none of them can finish within reach but one can reach
is long-reach work; what none can reach at all is left to the ball nose
(curved faces) or flagged (flat faces). Hole bores are left out entirely:
the hole term times them.

Pure numpy/scipy: it works on triangles, so it needs no CAD kernel.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

MM_PER_IN = 25.4
MM2_PER_IN2 = MM_PER_IN ** 2

#: Flat end mills tried, largest first: the standard finisher, then smaller.
TOOLS_IN = (0.500, 0.250, 0.125)
#: How deep below the top of the part, in tool diameters, a finisher works
#: before it needs a long-reach tool.
REACH_DIAMETERS = 3.0
#: An axis or normal within this of a setup direction counts as on it.
PARALLEL_DEG = 2.0
#: Heights closer than this are the same level.
HEIGHT_TOL_MM = 0.02
#: A concave radius under the standard ball's radius needs a smaller ball.
SMALL_RADIUS_MM = 6.35
#: Rounds and fillets up to this radius are BLENDS: edges, not surfaces. A
#: shop cuts a fillet between a floor and a wall with the corner radius of
#: the end mill in the same passes, and an edge round with a corner-rounding
#: tool in one pass along the edge: time by length, not by scallop area.
BLEND_RADIUS_MM = 6.35
#: The cross-section a blend is taken to sweep (a quarter round), for its
#: length along the edge: area / (radius x this).
BLEND_SWEEP_RAD = math.pi / 2.0
#: A wall is finished with the side of the end mill, one pass along its
#: length per step-down. A finisher takes a wall this deep in one pass
#: (about 2 diameters of the 0.500 in finisher, inside its flute length).
WALL_STEP_MM = 25.4
#: A wall face shorter than this is still one pass, not a sliver of one.
MIN_WALL_HEIGHT_MM = 1.0
#: A floor this close to the part's top or bottom is faced.
FACING_TOL_MM = 0.05
#: More distinct heights than this are thinned (curved tops).
MAX_LEVELS = 48

# Grid cells for the stock's footprint: the standard pass, and Detailed.
CELLS = {False: 80_000, True: 1_000_000}
MIN_CELL_MM = {False: 0.4, True: 0.15}

KIND_OTHER, KIND_PLANE, KIND_CYLINDER, KIND_CONE, KIND_SPHERE, KIND_TORUS, KIND_FREEFORM = \
    range(7)

_DEBUG: dict | None = None     # set to a dict to keep the per-sample arrays

# Per-sample outcome: a tool index (0, 1, 2) within reach, then these.
LONG, BLOCKED, UNTESTED = 3, 4, 5


@dataclass
class FaceInfo:
    """What access needs to know about each face, indexed like the face map
    (0-based): its surface kind, its axis (cylinder, cone, torus) or normal
    (plane), a point on that axis, its radius (cylinder: radius; torus: the
    tube radius) and whether it is concave."""
    kind: np.ndarray
    axis: np.ndarray
    point: np.ndarray
    radius: np.ndarray
    concave: np.ndarray

    @classmethod
    def from_records(cls, records) -> "FaceInfo":
        n = len(records)
        kind = np.zeros(n, dtype=np.int8)
        axis = np.zeros((n, 3))
        point = np.zeros((n, 3))
        radius = np.zeros(n)
        concave = np.zeros(n, dtype=bool)
        for i, (k, a, p, r, c) in enumerate(records):
            kind[i] = k
            if a is not None:
                axis[i] = a
            if p is not None:
                point[i] = p
            radius[i] = r
            concave[i] = c
        return cls(kind, axis, point, radius, concave)


@dataclass
class AccessResult:
    """Finished area by how it is finished, mm²."""
    cell_mm: float = 0.0
    seconds: float = 0.0
    detailed: bool = False
    planar_std: float = 0.0
    planar_small: dict = field(default_factory=dict)    # tool dia (in) -> mm²
    planar_long: float = 0.0
    planar_blocked: float = 0.0
    wall_std: float = 0.0
    wall_small: dict = field(default_factory=dict)
    wall_long: float = 0.0
    ball_small: float = 0.0
    side_only: float = 0.0
    # Blends no end mill finishes as a wall (see BLEND_RADIUS_MM): mm², mm.
    blend_concave: float = 0.0
    blend_convex: float = 0.0
    blend_concave_len: float = 0.0
    blend_convex_len: float = 0.0
    blend_corner: float = 0.0        # small spheres where blends meet: mm²
    # Walls the standard finisher profiles (planar and spindle-parallel
    # curved): the flat ones' area, and the length of side passes they
    # take, each wall's length (area / height) x its step-downs.
    planar_wall_std: float = 0.0     # mm², part of planar_std
    # Floors at the very top or bottom of the part (facing a face mill
    # takes), mm², part of planar_std.
    facing: float = 0.0
    wall_pass_len: float = 0.0       # mm

    def features(self) -> dict:
        """The derived-feature columns (in², scalars)."""
        f = {
            "access_checked": 1.0,
            "access_detailed": 1.0 if self.detailed else 0.0,
            "access_cell_mm": self.cell_mm,
            "access_planar_std_in2": self.planar_std / MM2_PER_IN2,
            "access_planar_long_in2": self.planar_long / MM2_PER_IN2,
            "access_planar_blocked_in2": self.planar_blocked / MM2_PER_IN2,
            "access_wall_std_in2": self.wall_std / MM2_PER_IN2,
            "access_wall_long_in2": self.wall_long / MM2_PER_IN2,
            "access_ball_small_in2": self.ball_small / MM2_PER_IN2,
            "access_side_only_in2": self.side_only / MM2_PER_IN2,
            "access_blend_concave_in2": self.blend_concave / MM2_PER_IN2,
            "access_blend_convex_in2": self.blend_convex / MM2_PER_IN2,
            "access_blend_concave_length_in": self.blend_concave_len / MM_PER_IN,
            "access_blend_convex_length_in": self.blend_convex_len / MM_PER_IN,
            "access_blend_corner_in2": self.blend_corner / MM2_PER_IN2,
            "access_planar_wall_std_in2": self.planar_wall_std / MM2_PER_IN2,
            "access_wall_pass_length_in": self.wall_pass_len / MM_PER_IN,
            "access_facing_in2": self.facing / MM2_PER_IN2,
        }
        for dia in TOOLS_IN[1:]:
            tag = small_key(dia)
            f[f"access_planar_small_{tag}_in2"] = self.planar_small.get(dia, 0.0) / MM2_PER_IN2
            f[f"access_wall_small_{tag}_in2"] = self.wall_small.get(dia, 0.0) / MM2_PER_IN2
        return f


def small_key(dia_in: float) -> str:
    """0.25 -> '250', 0.125 -> '125' (thousandths of an inch)."""
    return f"{round(dia_in * 1000):03d}"


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


_R2 = (0.7548776662466927, 0.5698402909980532)    # low-discrepancy steps


def _area_samples(a, b, c, spacing: float):
    """(points, owner triangle, area each): about one point per spacing² of
    each triangle, spread evenly over it (a low-discrepancy sequence mapped
    onto the triangle). Interior points only, so a sample never sits on the
    edge between two faces, and a long sliver gets few, not many."""
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = np.clip(np.ceil(area / (spacing * spacing)), 1, 200_000).astype(int)
    owner = np.repeat(np.arange(len(a)), k)
    if not len(owner):
        return np.zeros((0, 3)), owner, np.zeros(0)
    i = np.arange(len(owner)) - np.repeat(np.cumsum(k) - k, k)
    r1 = (0.5 + _R2[0] * (i + 1)) % 1.0
    r2 = (0.5 + _R2[1] * (i + 1)) % 1.0
    s1 = np.sqrt(r1)[:, None]
    pts = (1 - s1) * a[owner] + s1 * (1 - r2[:, None]) * b[owner] + s1 * r2[:, None] * c[owner]
    return pts, owner, (area / k)[owner]


def surface_points(points, triangles, cell: float) -> np.ndarray:
    """Points over the whole surface, for the height maps: every edge at
    half a cell, every triangle filled at about six points a cell. Sampled
    once in 3D and projected for each direction (a projection only brings
    points closer together)."""
    P = np.asarray(points, float)
    T = np.asarray(triangles, int)
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    out = []
    for X, Y in ((A, B), (B, C), (C, A)):
        n = np.clip(np.ceil(np.linalg.norm(Y - X, axis=1) / (0.5 * cell)), 1,
                    1_000_000).astype(int)
        own = np.repeat(np.arange(len(X)), n + 1)
        t = (np.arange(len(own)) - np.repeat(np.cumsum(n + 1) - (n + 1), n + 1)) / n[own]
        out.append((X[own] + (Y - X)[own] * t[:, None]).astype(np.float32))
    inner, _own, _w = _area_samples(A, B, C, 0.4 * cell)
    big = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1) >= 0.25 * cell * cell
    out.append(inner[big[_own]].astype(np.float32))
    return np.vstack(out)


def _height_map(S, x0: float, y0: float, nx: int, ny: int, cell: float) -> np.ndarray:
    """The highest point over each cell of `S` (x, y, height)."""
    H = np.full(nx * ny, -np.inf)
    ix = np.floor((S[:, 0] - x0) / cell).astype(np.int64)
    iy = np.floor((S[:, 1] - y0) / cell).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.maximum.at(H, ix[ok] * ny + iy[ok], S[ok, 2].astype(float))
    return H.reshape(nx, ny)


# ---------------------------------------------------------------------------
# holes
# ---------------------------------------------------------------------------


def hole_faces(faces: FaceInfo, holes) -> np.ndarray:
    """Faces that are the bores and countersinks of the detected holes: on a
    hole's axis line, and (cylinders) at one of its step radii."""
    out = np.zeros(len(faces.kind), dtype=bool)
    round_ = (faces.kind == KIND_CYLINDER) | (faces.kind == KIND_CONE)
    if not round_.any():
        return out
    idx = np.nonzero(round_)[0]
    ax = faces.axis[idx]
    pt = faces.point[idx]
    for h in holes or ():
        d = np.asarray(getattr(h, "axis_direction", (0, 0, 1)), float)
        d = d / (np.linalg.norm(d) or 1.0)
        p0 = np.asarray(getattr(h, "axis_point", (0, 0, 0)), float)
        parallel = np.abs(ax @ d) > math.cos(math.radians(1.0))
        rel = pt - p0
        off = np.linalg.norm(rel - np.outer(rel @ d, d), axis=1)
        on_axis = parallel & (off < 0.05 + 1e-3 * float(getattr(h, "major_diameter_mm", 0) or 0))
        if not on_axis.any():
            continue
        radii = {float(getattr(h, "nominal_diameter_mm", 0) or 0) / 2.0,
                 float(getattr(h, "major_diameter_mm", 0) or 0) / 2.0}
        radii |= {float(getattr(s, "diameter_mm", 0) or 0) / 2.0
                  for s in getattr(h, "steps", None) or ()}
        r = faces.radius[idx]
        match = np.zeros(len(idx), dtype=bool)
        for rr in radii:
            if rr > 0:
                match |= np.abs(r - rr) <= 0.05 + 0.005 * rr
        cone = faces.kind[idx] == KIND_CONE
        out[idx[on_axis & (match | cone)]] = True
    return out


def _hole_floors(plane, normal, centroid, holes) -> np.ndarray:
    """Flat triangles that belong to a hole: counterbore floors and flat
    hole bottoms, square to its axis and inside its largest diameter."""
    out = np.zeros(len(plane), dtype=bool)
    idx = np.nonzero(plane)[0]
    if not len(idx):
        return out
    cos1 = math.cos(math.radians(1.0))
    for h in holes or ():
        d = np.asarray(getattr(h, "axis_direction", (0, 0, 1)), float)
        d = d / (np.linalg.norm(d) or 1.0)
        p0 = np.asarray(getattr(h, "axis_point", (0, 0, 0)), float)
        r = 0.5 * max([float(getattr(h, "major_diameter_mm", 0) or 0),
                       float(getattr(h, "nominal_diameter_mm", 0) or 0)]
                      + [float(getattr(st, "diameter_mm", 0) or 0)
                         for st in getattr(h, "steps", None) or ()])
        if r <= 0:
            continue
        rel = centroid[idx] - p0
        off = np.linalg.norm(rel - np.outer(rel @ d, d), axis=1)
        out[idx[(np.abs(normal[idx] @ d) > cos1) & (off <= r + 0.05)]] = True
    return out


# ---------------------------------------------------------------------------
# the simulation
# ---------------------------------------------------------------------------


@dataclass
class _Direction:
    d: np.ndarray
    u: np.ndarray
    v: np.ndarray
    primary: bool


def _directions(axes, extents) -> list[_Direction]:
    """Top and bottom of the stock (its thinnest direction) first, then its
    four sides."""
    axes = np.asarray(axes, float)
    order = list(np.argsort(np.asarray(extents, float)))     # thinnest first
    out = []
    for k in order:
        others = [i for i in range(3) if i != k]
        for s in (1.0, -1.0):
            out.append(_Direction(s * axes[k], axes[others[0]], s * axes[others[1]],
                                  primary=(k == order[0])))
    return out


def _levels(H: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Each sample's effective level: the highest distinct part height at or
    below it -- nothing changes for the tool between two heights. Every
    sample below all of them shares one level. On a curved top with many
    heights, the MAX_LEVELS levels holding the most samples are kept (so a
    floor always keeps its own) and the rest move up to the next kept one."""
    finite = H[np.isfinite(H)]
    if not len(finite):
        return np.full(len(z), -1.0)
    lv = np.unique(np.round(finite / HEIGHT_TOL_MM) * HEIGHT_TOL_MM)
    pos = np.searchsorted(lv, z + HEIGHT_TOL_MM, side="right") - 1
    level = np.where(pos >= 0, lv[np.clip(pos, 0, len(lv) - 1)], lv[0] - 1.0)
    used, count = np.unique(level, return_counts=True)
    if len(used) <= MAX_LEVELS:
        return level
    kept = np.sort(used[np.argsort(-count, kind="stable")[:MAX_LEVELS]])
    up = np.searchsorted(kept, level, side="left")
    return np.where(up < len(kept), kept[np.clip(up, 0, len(kept) - 1)], kept[-1])


def _corner_residue(swept, blocked, r: float, cell: float) -> np.ndarray:
    """Open cells the tool misses only as the residue of a sharp inside
    corner: each patch of open, unswept ground that opens onto swept ground
    and is no longer than about the tool's radius. A slot narrower than the
    tool leaves a long patch, a pocket smaller than it a patch walled in on
    every side; neither is excused."""
    from scipy import ndimage

    missed = ~swept & ~blocked
    labels, n = ndimage.label(missed)
    out = np.zeros(missed.shape, dtype=bool)
    if not n:
        return out
    touching = np.unique(labels[ndimage.binary_dilation(swept) & missed])
    limit = r + 2.0 * cell
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None or k not in touching:
            continue
        size = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * cell
        if size <= limit:
            out[sl] |= labels[sl] == k
    return out


def _outcomes(direction: _Direction, surface, samples, normals, test,
              cell: float, cancelled=None, lenient=None) -> np.ndarray:
    """Per sample, from this direction: the first tool (index) that finishes
    it within reach, LONG, or BLOCKED. Samples not `test`ed are UNTESTED.

    `lenient` samples (flat faces) also count as finished when they lie in
    a sharp inside corner's residue (see _corner_residue): what a cutter
    leaves there is its own radius, and no tool cuts a drawn corner sharp."""
    from scipy import ndimage

    out = np.full(len(samples), UNTESTED, dtype=np.int8)
    idx = np.nonzero(test)[0]
    if not len(idx):
        return out
    d, u, v = direction.d, direction.u, direction.v
    radii = [t * MM_PER_IN / 2.0 for t in TOOLS_IN]
    pad = max(radii) + 3 * cell

    frame = np.column_stack([u, v, d]).astype(np.float32)
    XYZ = surface @ frame
    x0, y0 = float(XYZ[:, 0].min()) - pad, float(XYZ[:, 1].min()) - pad
    nx = int(math.ceil((float(XYZ[:, 0].max()) + pad - x0) / cell)) + 1
    ny = int(math.ceil((float(XYZ[:, 1].max()) + pad - y0) / cell)) + 1
    H = _height_map(XYZ, x0, y0, nx, ny, cell)
    top = float(XYZ[:, 2].max())

    q = samples[idx]
    n = normals[idx]
    dn = n @ d
    nh = n - np.outer(dn, d)
    ln = np.linalg.norm(nh, axis=1)
    side = ln > 0.5                         # a wall: step just outside it
    nh[side] /= ln[side][:, None]
    nh[~side] = 0.0
    # A cell out from a wall: its top edge can land in the cell just
    # outside it, so the probe and the reach both allow for that cell.
    probe = q + nh * cell
    cx = np.clip(np.floor((probe @ u - x0) / cell).astype(int), 0, nx - 1)
    cy = np.clip(np.floor((probe @ v - y0) / cell).astype(int), 0, ny - 1)
    z = q @ d
    depth = top - z
    level = _levels(H, z)

    soft = (np.zeros(len(idx), dtype=bool) if lenient is None
            else np.asarray(lenient, bool)[idx])
    res = np.full(len(idx), BLOCKED, dtype=np.int8)
    # Only what lies within two tool radii of a sample can matter to it, so
    # each level works on a window round its own samples.
    margin = int(math.ceil(2.0 * max(radii) / cell)) + 3
    for L in np.unique(level):
        if cancelled is not None and cancelled():
            break
        m = np.nonzero(level == L)[0]
        i0, i1 = max(int(cx[m].min()) - margin, 0), min(int(cx[m].max()) + margin + 1, nx)
        j0, j1 = max(int(cy[m].min()) - margin, 0), min(int(cy[m].max()) + margin + 1, ny)
        mx, my = cx[m] - i0, cy[m] - j0
        blocked = H[i0:i1, j0:j1] > L + HEIGHT_TOL_MM
        if blocked.any():
            dist = ndimage.distance_transform_edt(~blocked) * cell
        else:
            dist = np.full(blocked.shape, np.inf)
        best = np.full(len(m), BLOCKED, dtype=np.int8)
        reached_any = np.zeros(len(m), dtype=bool)
        for t, r in enumerate(radii):
            todo = best > t                 # not yet finished by a bigger tool
            if not todo.any():
                break
            centres = dist > r - 0.5 * cell
            if not centres.any():
                continue
            swept = ndimage.distance_transform_edt(~centres) * cell <= r + 0.75 * cell
            hit = swept[mx, my]
            corner = soft[m] & ~hit & todo
            if corner.any():
                hit = hit | (corner & _corner_residue(swept, blocked, r, cell)[mx, my])
            reached_any |= hit
            within = depth[m] <= REACH_DIAMETERS * 2.0 * r + HEIGHT_TOL_MM
            win = todo & hit & within
            best[win] = t
        best[(best == BLOCKED) & reached_any] = LONG
        res[m] = best
    out[idx] = res
    return out


def _wall_passes(out: AccessResult, P, T, tri_face, axes, extents, q_tri, qn, qplane,
                 qaxis, weight, final, n_faces) -> None:
    """The side passes the standard finisher makes on the walls it finishes
    from the top or bottom: per wall face, its length (finished area over
    its height along the spindle) times its step-downs (WALL_STEP_MM).
    Priced by area at a floor's stepover instead, a 2 in wall cost six
    passes where it takes two, and a 0.1 in one a third of the one it
    takes."""
    d = np.asarray(axes, float)[int(np.argmin(np.asarray(extents, float)))]
    cos_p = math.cos(math.radians(PARALLEL_DEG))
    sin_p = math.sin(math.radians(PARALLEL_DEG))
    is_wall = ((qplane & (np.abs(qn @ d) < sin_p))
               | (~qplane & (np.abs(qaxis @ d) > cos_p)))
    done = is_wall & (final == 0)
    out.planar_wall_std = float(weight[done & qplane].sum())
    # Facing: the flats at the part's top and bottom, open to a face mill.
    z_all = P @ d
    zq = P[T[q_tri]].mean(axis=1) @ d
    flat = qplane & (np.abs(np.abs(qn @ d) - 1.0) < 1.0 - cos_p) & (final == 0)
    top = flat & (zq >= z_all.max() - FACING_TOL_MM)
    bottom = flat & (zq <= z_all.min() + FACING_TOL_MM)
    out.facing = float(weight[top | bottom].sum())
    if not done.any():
        return
    face = tri_face[q_tri[done]]
    area_f = np.bincount(face, weights=weight[done], minlength=n_faces)
    z = P[T] @ d                                     # (triangles, 3)
    lo = np.full(n_faces, np.inf)
    hi = np.full(n_faces, -np.inf)
    np.minimum.at(lo, tri_face, z.min(axis=1))
    np.maximum.at(hi, tri_face, z.max(axis=1))
    walls = np.nonzero(area_f > 0)[0]
    h = np.maximum(hi[walls] - lo[walls], MIN_WALL_HEIGHT_MM)
    steps = np.maximum(np.ceil(h / WALL_STEP_MM - 1e-9), 1.0)
    out.wall_pass_len = float((area_f[walls] / h * steps).sum())


def analyze(points, triangles, tri_face, faces: FaceInfo, axes, extents, holes=(),
            detailed: bool = False, cancelled=None) -> AccessResult:
    """Access for a part: `points`/`triangles` its mesh (mm), `tri_face` the
    face (index into `faces`) of each triangle, `axes`/`extents` the stock
    frame (rows of `axes` are its directions)."""
    t0 = time.perf_counter()
    P = np.asarray(points, float)
    T = np.asarray(triangles, int)
    tri_face = np.asarray(tri_face, int)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cross = np.cross(b - a, c - a)
    norm = np.linalg.norm(cross, axis=1)
    good = norm > 1e-12
    normal = np.zeros_like(cross)
    normal[good] = cross[good] / norm[good][:, None]
    area = 0.5 * norm

    kind = faces.kind[tri_face]
    in_hole = hole_faces(faces, holes)[tri_face]
    in_hole |= _hole_floors(kind == KIND_PLANE, normal, (a + b + c) / 3.0, holes)
    axis = faces.axis[tri_face]
    plane = kind == KIND_PLANE
    axial = ((kind == KIND_CYLINDER) | (kind == KIND_CONE)) & ~in_hole
    plane &= ~in_hole
    tested = (plane | axial) & good

    ext = np.sort(np.asarray(extents, float))
    footprint = max(ext[1] * ext[2], 1.0)
    cell = max(MIN_CELL_MM[detailed], math.sqrt(footprint / CELLS[detailed]))
    surface = surface_points(P, T, cell)
    spacing = max(cell, 0.5) if detailed else max(2.0 * cell, 1.0)
    q, owner, weight = _area_samples(a[tested], b[tested], c[tested], spacing)
    tri = np.nonzero(tested)[0][owner]
    qn = normal[tri]
    qplane = plane[tri]
    qaxis = axis[tri]
    # Blends (see BLEND_RADIUS_MM) are edges: from the top or bottom a
    # vertical one is profiled with the walls, but no side setup is made
    # for a horizontal one.
    q_blend = ((faces.radius > 0) & (faces.radius <= BLEND_RADIUS_MM)
               & (faces.kind == KIND_CYLINDER))[tri_face][tri]

    cos_p = math.cos(math.radians(PARALLEL_DEG))
    sin_p = math.sin(math.radians(PARALLEL_DEG))
    primary = np.full(len(q), UNTESTED, dtype=np.int8)
    sides = np.full(len(q), UNTESTED, dtype=np.int8)
    for direction in _directions(axes, extents):
        if cancelled is not None and cancelled():
            break
        dn = qn @ direction.d
        floor = qplane & (dn > cos_p)
        wall = (qplane & (np.abs(dn) < sin_p)) | (~qplane & (np.abs(qaxis @ direction.d) > cos_p))
        test = floor | wall
        if not direction.primary:
            # A side setup only matters for what top and bottom cannot finish.
            test &= (primary >= BLOCKED) & ~q_blend
            if not test.any():
                continue
        res = _outcomes(direction, surface, q, qn, test, cell, cancelled, lenient=qplane)
        if not direction.primary:
            # Long reach from the side is a long tool down the length of the
            # part (an edge round seen end-on): not an end-mill job.
            res[(res == LONG) & ~qplane] = BLOCKED
        target = primary if direction.primary else sides
        np.minimum(target, res, out=target)

    final = np.where(primary < BLOCKED, primary, np.minimum(primary, sides))
    side_only = (primary == BLOCKED) & (sides < BLOCKED)

    out = AccessResult(cell_mm=cell, detailed=detailed)
    if _DEBUG is not None:
        _DEBUG.update(q=q, weight=weight, qplane=qplane, qn=qn, primary=primary, sides=sides,
                      final=final, tri=tri, kind=kind)
    for is_plane in (True, False):
        m = qplane == is_plane
        f, w = final[m], weight[m]
        std = float(w[f == 0].sum())
        small = {TOOLS_IN[t]: float(w[f == t].sum()) for t in (1, 2)}
        long_ = float(w[f == LONG].sum())
        if is_plane:
            # Sloped flats are not on any setup direction: priced as before.
            out.planar_std = std + float(w[f == UNTESTED].sum())
            out.planar_small, out.planar_long = small, long_
            out.planar_blocked = float(w[f == BLOCKED].sum())
        else:
            out.wall_std, out.wall_small, out.wall_long = std, small, long_
    out.side_only = float(weight[side_only].sum())
    _wall_passes(out, P, T, tri_face, axes, extents, q_tri=tri, qn=qn, qplane=qplane,
                 qaxis=qaxis, weight=weight, final=final, n_faces=len(faces.kind))

    # Small concave radii the ball nose is left with: fillets that are not
    # spindle-parallel walls (or that no end mill reaches), and tori.
    small_r = faces.concave & (faces.radius > 0) & (faces.radius < SMALL_RADIUS_MM)
    tri_small = small_r[tri_face] & ~in_hole
    ball_tris = tri_small & ((kind == KIND_TORUS) | (kind == KIND_SPHERE))
    out.ball_small = float(area[ball_tris].sum())
    axial_q = ~qplane & tri_small[tri] & (final >= BLOCKED)
    out.ball_small += float(weight[axial_q].sum())

    # Blends: small-radius cylinders and tori, concave (fillets) or convex
    # (edge rounds), that no end mill profiles as a wall.
    blend_face = ((faces.radius > 0) & (faces.radius <= BLEND_RADIUS_MM)
                  & ((faces.kind == KIND_CYLINDER) | (faces.kind == KIND_TORUS)))
    tri_blend = blend_face[tri_face] & ~in_hole & good
    tri_r = faces.radius[tri_face]
    tri_concave = faces.concave[tri_face]
    torus_t = tri_blend & (kind == KIND_TORUS)
    cyl_q = tri_blend[tri] & (kind[tri] == KIND_CYLINDER) & (final >= BLOCKED)
    for concave_side in (True, False):
        ta = area[torus_t & (tri_concave == concave_side)]
        tr = tri_r[torus_t & (tri_concave == concave_side)]
        qm = cyl_q & (tri_concave[tri] == concave_side)
        qa, qr = weight[qm], tri_r[tri][qm]
        a_sum = float(ta.sum() + qa.sum())
        length = float((ta / tr).sum() + (qa / qr).sum()) / BLEND_SWEEP_RAD
        if concave_side:
            out.blend_concave, out.blend_concave_len = a_sum, length
        else:
            out.blend_convex, out.blend_convex_len = a_sum, length
    # The corner patches where blends meet are left by the same passes.
    corner = ((faces.radius > 0) & (faces.radius <= BLEND_RADIUS_MM)
              & (faces.kind == KIND_SPHERE))[tri_face] & ~in_hole & good
    out.blend_corner = float(area[corner].sum())

    out.seconds = time.perf_counter() - t0
    return out
