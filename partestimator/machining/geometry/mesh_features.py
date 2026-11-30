"""Faces, edges and holes recovered from a bare triangle mesh.

A mesh file (STL, OBJ, ...) has no faces, only triangles. This rebuilds
approximately what the exact-geometry scan (face_scan.py) finds, so the
rest of the estimate works the same way:

1. The triangles are split into REGIONS at sharp edges (a dihedral angle
   over SMOOTH_DEG): roughly the CAD model's faces, with tangent faces
   (a plane running into a fillet) kept together.
2. Each region is tried as a PLANE (every normal the same), then as a
   CYLINDER or CONE: the normals of either all make one angle with the
   axis, and every normal line passes through it. The radius comes from
   the vertices, which lie on the true surface however coarse the mesh,
   so a 24-facet hole still measures its real diameter.
3. A region that is neither is split into its big flat patches, and what
   is left is tried again piece by piece; anything still unrecognised is
   counted as freeform.
4. Concave cylinders, cones and planes go through the same hole builder as
   exact geometry (round_surfaces._merge_coaxial_bores and
   holes.build_hole_features): through and blind holes, counterbores,
   countersinks, and partial cylinders as fillets.

Sharp edges are chained into polylines for the viewer.

Holes are not ray-probed for tool access (that needs the exact solid):
each is marked probe_skipped. numpy and scipy only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Edges sharper than this split regions (degrees between face normals).
SMOOTH_DEG = 40.0
#: Edges sharper than this are drawn.
DRAW_DEG = 30.0
#: A plane's normals all lie within this of their mean (degrees).
PLANE_DEG = 1.0
#: A flat patch inside a mixed region counts as a face only above this
#: share of the region's area (a curved surface's single facets are smaller).
PATCH_SHARE = 0.05
#: A cylinder or cone: normals within this of the fitted angle to the axis
#: (as a sine), and vertices within this fraction of the radius off the fit.
#: The normal test is loose (a coarse cone's flat triangles tilt); the
#: vertices, which lie on the true surface, decide.
NORMAL_FIT = 0.10
RADIUS_FIT = 0.02
#: Bends turning about one line within this make one cylinder's axis.
HINGE_DEG = 3.0
#: Normals within this of perpendicular to the axis: a cylinder, not a cone.
CYLINDER_SIN = np.sin(np.radians(2.0))


@dataclass
class MeshFeatures:
    planes: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    holes: list = field(default_factory=list)
    fillets: list = field(default_factory=list)
    cones: list = field(default_factory=list)
    surface_split: dict = field(default_factory=dict)
    region_count: int = 0
    # Every face found, as turning.analyze_turning takes them in place of a shape.
    surfaces: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# triangle adjacency
# ---------------------------------------------------------------------------

class Topology:
    """Normals, areas and the edge pairs of a triangle mesh."""

    def __init__(self, points: np.ndarray, triangles: np.ndarray):
        self.p = np.asarray(points, dtype=np.float64)
        self.t = np.asarray(triangles, dtype=np.int64)
        a, b, c = self.p[self.t[:, 0]], self.p[self.t[:, 1]], self.p[self.t[:, 2]]
        cross = np.cross(b - a, c - a)
        norm = np.linalg.norm(cross, axis=1)
        self.area = 0.5 * norm
        self.normal = cross / np.where(norm > 0, norm, 1.0)[:, None]
        self.centroid = (a + b + c) / 3.0
        n = len(self.t)
        e = np.vstack([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]])
        owner = np.tile(np.arange(n), 3)
        key = np.sort(e, axis=1)
        order = np.lexsort((key[:, 1], key[:, 0]))
        key, owner = key[order], owner[order]
        # Runs of the same edge: where each starts, and how many triangles.
        new = np.ones(len(key), dtype=bool)
        new[1:] = (key[1:] != key[:-1]).any(axis=1)
        starts = np.nonzero(new)[0]
        counts = np.diff(np.append(starts, len(key)))
        two = starts[counts == 2]            # an ordinary edge between two triangles
        self.edge = key[two]
        self.pair = np.column_stack([owner[two], owner[two + 1]])
        self.cos = np.einsum("ij,ij->i", self.normal[self.pair[:, 0]],
                             self.normal[self.pair[:, 1]])
        self.border = key[starts[counts == 1]]           # open edges
        self.nonmanifold = int((counts > 2).sum())

    def components(self, keep_edge: np.ndarray, subset: np.ndarray | None = None):
        """Labels of the connected groups of triangles joined by the edges
        where keep_edge is True (restricted to `subset`, a bool mask)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        n = len(self.t)
        pr = self.pair[keep_edge]
        if subset is not None:
            pr = pr[subset[pr[:, 0]] & subset[pr[:, 1]]]
        g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n))
        _k, labels = connected_components(g, directed=False)
        return labels


def _groups(labels: np.ndarray, mask: np.ndarray | None = None) -> list[np.ndarray]:
    """Triangle indices per label (only those in `mask`)."""
    idx = np.arange(len(labels)) if mask is None else np.nonzero(mask)[0]
    if not len(idx):
        return []
    lab = labels[idx]
    order = np.argsort(lab, kind="stable")
    idx, lab = idx[order], lab[order]
    cuts = np.nonzero(np.diff(lab))[0] + 1
    return np.split(idx, cuts)


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------

@dataclass
class _Fit:
    kind: str                   # "plane", "cylinder", "cone"
    area: float
    normal: np.ndarray = None   # plane
    offset: float = 0.0
    centroid: np.ndarray = None
    axis_point: np.ndarray = None
    axis: np.ndarray = None
    radius: float = 0.0         # cylinder
    r_lo: float = 0.0           # cone radii and axial range (from axis_point)
    r_hi: float = 0.0
    z_lo: float = 0.0
    z_hi: float = 0.0
    half_angle: float = 0.0
    sweep: float = 0.0
    sweep_start: float = 0.0
    x_dir: np.ndarray = None
    concave: bool = False


def _fit_plane(topo: Topology, tri: np.ndarray) -> _Fit | None:
    w = topo.area[tri]
    total = float(w.sum())
    if total <= 0:
        return None
    n = (topo.normal[tri] * w[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(n))
    if norm <= 0:
        return None
    n /= norm
    if float((topo.normal[tri] @ n).min()) < np.cos(np.radians(PLANE_DEG)):
        return None
    c = (topo.centroid[tri] * w[:, None]).sum(axis=0) / total
    return _Fit("plane", total, normal=n, offset=float(n @ c), centroid=c)


def _fit_round(topo: Topology, tri: np.ndarray, axis: np.ndarray | None = None,
               strict: bool = True) -> _Fit | None:
    """A cylinder or cone through the region's triangles, or None. `axis`
    gives the direction when it is known; not `strict`, a cylinder is
    returned however poorly it fits (for trimming, see _trimmed_cylinder)."""
    if len(tri) < 3:
        return None
    w = topo.area[tri]
    total = float(w.sum())
    if total <= 0:
        return None
    nrm = topo.normal[tri]
    if axis is None:
        mean = (nrm * w[:, None]).sum(axis=0) / total
        d = nrm - mean
        cov = (d * w[:, None]).T @ d / total
        vals, vecs = np.linalg.eigh(cov)
        if vals[1] < 1e-4:                       # normals barely vary: flat, not round
            return None
        axis = vecs[:, 0]
    s = nrm @ axis
    c_mean = float((s * w).sum() / total)
    if strict and float(np.abs(s - c_mean).max()) > NORMAL_FIT:
        return None
    # The axis line: the point nearest every normal line, in the plane
    # across the axis.
    u = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    basis = np.array([u, v])
    c2 = topo.centroid[tri] @ basis.T
    n2 = nrm @ basis.T
    n2n = np.linalg.norm(n2, axis=1)
    ok = n2n > 1e-9
    if ok.sum() < 3:
        return None
    n2 = n2[ok] / n2n[ok][:, None]
    c2w, ww = c2[ok], w[ok]
    proj = np.eye(2)[None] - n2[:, :, None] * n2[:, None, :]
    a_mat = (proj * ww[:, None, None]).sum(axis=0)
    b_vec = np.einsum("nij,nj,n->i", proj, c2w, ww)
    if abs(np.linalg.det(a_mat)) < 1e-12 * max(1.0, float(np.trace(a_mat))) ** 2:
        return None
    q2 = np.linalg.solve(a_mat, b_vec)
    verts = np.unique(topo.t[tri].ravel())
    pv = topo.p[verts]
    z = pv @ axis
    rel = pv @ basis.T - q2
    rho = np.linalg.norm(rel, axis=1)
    axis_point = q2 @ basis          # on the axis, at axial position 0 (z is p . axis)
    # Concave (a bore, seen from the material): the normals point at the axis.
    to_axis = (q2 - c2)
    concave = float((np.einsum("ij,ij->i", n2, to_axis[ok]) * ww).sum()) > 0
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    a_sorted = np.sort(ang)
    gaps = np.diff(np.concatenate([a_sorted, a_sorted[:1] + 2 * np.pi]))
    k = int(np.argmax(gaps))
    sweep = float(2 * np.pi - gaps[k])
    start = float(a_sorted[(k + 1) % len(a_sorted)])
    if abs(c_mean) < CYLINDER_SIN or not strict:
        r = float(rho.mean() if strict else np.median(rho))
        if r <= 0 or (strict and float(np.abs(rho - r).max()) > RADIUS_FIT * r + 1e-6):
            return None
        return _Fit("cylinder", total, axis_point=axis_point, axis=axis, radius=r,
                    z_lo=float(z.min()), z_hi=float(z.max()), sweep=sweep,
                    sweep_start=start, x_dir=u, concave=concave)
    # A cone: radius linear in z.
    A = np.column_stack([np.ones_like(z), z])
    coef, *_ = np.linalg.lstsq(A, rho, rcond=None)
    fit = A @ coef
    span = float(rho.max() - rho.min())
    if float(np.abs(rho - fit).max()) > RADIUS_FIT * max(float(rho.max()), 1e-6) + 1e-6 \
            or span <= 0:
        return None
    return _Fit("cone", total, axis_point=axis_point, axis=axis,
                r_lo=float(rho.min()), r_hi=float(rho.max()), z_lo=float(z.min()),
                z_hi=float(z.max()), half_angle=float(np.arctan(abs(coef[1]))),
                sweep=sweep, sweep_start=start, x_dir=u, concave=concave)


# ---------------------------------------------------------------------------
# the analysis
# ---------------------------------------------------------------------------

def _trimmed_cylinder(topo: Topology, tri: np.ndarray, axis: np.ndarray,
                      smooth: np.ndarray) -> tuple[_Fit | None, np.ndarray]:
    """A cylinder about `axis` in triangles that also take in a strip of a
    neighbouring round: fitted loosely, the triangles off it dropped, and
    the biggest connected part fitted again. (fit or None, its triangles)."""
    loose = _fit_round(topo, tri, axis=axis, strict=False)
    if loose is None:
        return None, tri
    d = topo.p - loose.axis_point
    rho = np.linalg.norm(d - np.outer(d @ axis, axis), axis=1)
    on = np.abs(rho - loose.radius) <= RADIUS_FIT * loose.radius
    keep = np.zeros(len(topo.t), dtype=bool)
    keep[tri[on[topo.t[tri]].all(axis=1)]] = True
    parts = _groups(topo.components(smooth, keep), keep)
    if not parts:
        return None, tri
    best = max(parts, key=lambda g: float(topo.area[g].sum()))
    if topo.area[best].sum() < 0.5 * topo.area[tri].sum():
        return None, tri
    f = _fit_round(topo, best, axis=axis)
    return (f, best) if f is not None and f.kind == "cylinder" else (None, tri)


def _inside_edges(topo: Topology, mask: np.ndarray, min_deg: float = 1.0) -> np.ndarray:
    """The smooth, bent edges between two triangles of `mask`."""
    return (mask[topo.pair[:, 0]] & mask[topo.pair[:, 1]]
            & (topo.cos < np.cos(np.radians(min_deg)))
            & (topo.cos >= np.cos(np.radians(SMOOTH_DEG))))


def _hinges(topo: Topology, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unit vectors, edge lengths) of the bends inside the piece: the line
    each turns about. On a cylinder every one is parallel to its axis.
    Weighted by length, since a coarse cylinder bends along a few long edges
    and a fillet beside it along many short ones."""
    sel = _inside_edges(topo, mask)
    h = np.cross(topo.normal[topo.pair[sel, 0]], topo.normal[topo.pair[sel, 1]])
    e = topo.edge[sel]
    length = np.linalg.norm(topo.p[e[:, 1]] - topo.p[e[:, 0]], axis=1)
    norm = np.linalg.norm(h, axis=1)
    ok = norm > 0
    return h[ok] / norm[ok][:, None], length[ok]


def _hinge_directions(h: np.ndarray, w: np.ndarray, most: int = 6) -> list[np.ndarray]:
    """The directions much of the bending turns about, best supported first:
    the axes of the piece's cylinders (and of its revolved rounds)."""
    out = []
    cos_tol = np.cos(np.radians(HINGE_DEG))
    total = float(w.sum())
    rng = np.random.default_rng(0)
    left, lw = h, w
    while len(left) >= 3 and len(out) < most and lw.sum() > 0:
        if len(left) <= 300:
            cand = left
        else:
            cand = left[rng.choice(len(left), 300, replace=False, p=lw / lw.sum())]
        support = (np.abs(cand @ left.T) >= cos_tol).astype(float) @ lw
        k = int(np.argmax(support))
        if support[k] < 0.05 * total:
            break
        near = np.abs(left @ cand[k]) >= cos_tol
        # Refine: the weighted mean of the supporters, signs aligned.
        sgn = np.sign(left[near] @ cand[k])
        a = (left[near] * (sgn * lw[near])[:, None]).sum(axis=0)
        a /= np.linalg.norm(a)
        out.append(a)
        keep = np.abs(left @ a) < cos_tol
        left, lw = left[keep], lw[keep]
    return out


#: A surface of revolution: its normal lines pass within this share of its
#: size of one axis line.
REVOLVED_FIT = 0.03


def _revolved(topo: Topology, mask: np.ndarray):
    """(axis direction, a point on the axis) when a curved piece is a
    surface of revolution (a torus round or fillet, say), else None. On
    one, every normal line lies in a plane through the axis, so it meets
    the axis: tried for the likely axis directions (the normals' principal
    directions and the bends'), with the axis position fitted to the normal
    lines."""
    tri = np.nonzero(mask)[0]
    if len(tri) < 4:
        return None
    w = topo.area[tri]
    n = topo.normal[tri]
    c = topo.centroid[tri]
    size = float(np.linalg.norm(np.ptp(c, axis=0)))
    if size <= 0:
        return None
    _vals, vecs = np.linalg.eigh((n * w[:, None]).T @ n)
    candidates = [vecs[:, k] for k in range(3)]
    h, hw = _hinges(topo, mask)
    if len(h) >= 3:
        candidates += _hinge_directions(h, hw, most=2)
    for a in candidates:
        m = np.cross(n, a)
        mn = np.linalg.norm(m, axis=1)
        ok = mn > 0.05                      # a normal along the axis says nothing
        if ok.sum() < 4:
            continue
        m = m[ok] / mn[ok][:, None]
        rhs = np.einsum("ij,ij->i", m, c[ok])
        sw = np.sqrt(w[ok])
        q, *_ = np.linalg.lstsq(m * sw[:, None], rhs * sw, rcond=None)
        miss = np.abs(m @ q - rhs)          # normal line to axis line distance
        rms = float(np.sqrt((w[ok] * miss ** 2).sum() / w[ok].sum()))
        if rms <= REVOLVED_FIT * size:
            return a, q
    return None


def _round_profile(topo: Topology, mask: np.ndarray, axis, point) -> tuple[float, bool]:
    """(radius, concave?) of a revolved round: its vertices, seen in the
    plane through the axis (distance from it, height along it), lie on a
    circle of the round's radius. Concave (a fillet) when the normals point
    at the circle's centre, as a bore's point at its axis."""
    tri = np.nonzero(mask)[0]
    verts = np.unique(topo.t[tri].ravel())
    d = topo.p[verts] - point
    z = d @ axis
    rho = np.linalg.norm(d - np.outer(z, axis), axis=1)
    A = np.column_stack([2 * rho, 2 * z, np.ones_like(z)])
    sol, *_ = np.linalg.lstsq(A, rho ** 2 + z ** 2, rcond=None)
    cr, cz, k = sol
    r2 = k + cr * cr + cz * cz
    if r2 <= 0:
        return 0.0, False
    dc = topo.centroid[tri] - point
    zc = dc @ axis
    radial = dc - np.outer(zc, axis)
    rc = np.linalg.norm(radial, axis=1)
    rhat = radial / np.where(rc > 0, rc, 1.0)[:, None]
    nr = np.einsum("ij,ij->i", topo.normal[tri], rhat)
    nz = topo.normal[tri] @ axis
    toward = (cr - rc) * nr + (cz - zc) * nz
    concave = float((topo.area[tri] * np.sign(toward)).sum()) > 0
    return float(np.sqrt(r2)), concave


#: A flat patch smaller than PATCH_SHARE is still a face when it is broad
#: (narrow side at least this share of its long side) and not tiny: a
#: shallow milled flat on a shaft, not one facet of a round.
BROAD = 0.2
MIN_BROAD_SHARE = 0.005


def _is_face(topo: Topology, patch: np.ndarray, region_area: float) -> bool:
    """Whether a flat patch inside a mixed region is a face of its own,
    rather than one facet of a curved surface (a long thin strip)."""
    area = float(topo.area[patch].sum())
    if area >= PATCH_SHARE * region_area:
        return True
    if area < MIN_BROAD_SHARE * region_area:
        return False
    pts = topo.p[np.unique(topo.t[patch].ravel())]
    ext = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((pts - pts.mean(axis=0)).T)), 0.0))
    return bool(ext[-1] > 0 and ext[1] >= BROAD * ext[-1])


@dataclass
class _Classified:
    fits: list
    fillets: list
    torus_area: float
    freeform: float
    regions: int
    # The rounds and freeform bits, as turning.analyze_turning takes them.
    surfaces: list = field(default_factory=list)


def _classify(topo: Topology, smooth: np.ndarray) -> _Classified:
    """Fits for every region, fillets, the revolved (torus) and freeform
    (unrecognised) areas, and the number of regions."""
    from .round_surfaces import FilletFace

    labels = topo.components(smooth)
    fits: list[_Fit] = []
    fillets: list = []
    freeform = 0.0
    torus = 0.0
    surfaces: list = []
    regions = _groups(labels)
    flat_edge = topo.cos >= np.cos(np.radians(PLANE_DEG / 2.0))
    # The line each edge's bend turns about (its length: the bend's sine).
    hinge = np.cross(topo.normal[topo.pair[:, 0]], topo.normal[topo.pair[:, 1]])
    hinge_len = np.linalg.norm(hinge, axis=1)
    for tri in regions:
        f = _fit_plane(topo, tri) or _fit_round(topo, tri)
        if f is not None:
            fits.append(f)
            continue
        # Mixed: its big flat patches first, then the rest piece by piece.
        mask = np.zeros(len(topo.t), dtype=bool)
        mask[tri] = True
        sub = topo.components(flat_edge, mask)
        region_area = float(topo.area[tri].sum())
        rest = mask.copy()
        for patch in _groups(sub, mask):
            if not _is_face(topo, patch, region_area):
                continue
            pf = _fit_plane(topo, patch)
            if pf is not None:
                fits.append(pf)
                rest[patch] = False
        if not rest.any():
            continue
        left = topo.components(smooth, rest)
        for piece in _groups(left, rest):
            f = _fit_round(topo, piece)
            if f is not None:
                fits.append(f)
                continue
            # Tangent faces of several kinds: a boss with its base fillet and
            # top round, or a rounded edge running into a curved end. Its
            # cylinders are the triangles square to an axis its bends turn
            # about; what is left is rounds (tori), small flats and freeform.
            pmask = np.zeros(len(topo.t), dtype=bool)
            pmask[piece] = True
            piece_area = float(topo.area[piece].sum())
            for axis in _hinge_directions(*_hinges(topo, pmask)):
                square = pmask & (np.abs(topo.normal @ axis) < CYLINDER_SIN)
                # Joined only where the bend turns about this axis (or there
                # is none): a strip of another round whose normals happen to
                # be square to it as well stays out.
                along = smooth & (np.abs(hinge @ axis) >= hinge_len * np.cos(
                    np.radians(HINGE_DEG)))
                for cyl in _groups(topo.components(along | flat_edge, square), square):
                    if len(cyl) < 4 or topo.area[cyl].sum() < 0.01 * piece_area:
                        continue
                    cf = _fit_round(topo, cyl)
                    if cf is None or cf.kind != "cylinder":
                        cf, cyl = _trimmed_cylinder(topo, cyl, axis, smooth)
                    if cf is not None:
                        fits.append(cf)
                        pmask[cyl] = False
            for ring in _groups(topo.components(smooth, pmask), pmask):
                rmask = np.zeros(len(topo.t), dtype=bool)
                rmask[ring] = True
                ring_area = float(topo.area[ring].sum())
                # Flats too small to count against the whole region (a boss's
                # top) still count against what is left round them.
                for patch in _groups(topo.components(flat_edge, rmask), rmask):
                    if topo.area[patch].sum() >= 2 * PATCH_SHARE * ring_area:
                        pf = _fit_plane(topo, patch)
                        if pf is not None:
                            fits.append(pf)
                            rmask[patch] = False
                for bit in _groups(topo.components(smooth, rmask), rmask):
                    bmask = np.zeros(len(topo.t), dtype=bool)
                    bmask[bit] = True
                    area = float(topo.area[bit].sum())
                    axis = _revolved(topo, bmask)
                    if axis is None:
                        freeform += area
                        surfaces.append({"kind": "other", "axis": None, "point": None,
                                         "area": area, "outward": True})
                        continue
                    torus += area
                    radius, concave = _round_profile(topo, bmask, *axis)
                    surfaces.append({"kind": "round", "axis": axis[0], "point": axis[1],
                                     "area": area, "outward": not concave})
                    if concave and radius > 0:
                        fillets.append(FilletFace(radius_mm=radius, area_mm2=area,
                                                  surface_type="torus"))
    return _Classified(fits, fillets, torus, freeform, len(regions), surfaces)


def _edge_polylines(topo: Topology) -> list[np.ndarray]:
    """Sharp and open edges, chained into polylines (mm)."""
    sharp = topo.edge[topo.cos < np.cos(np.radians(DRAW_DEG))]
    edges = np.vstack([sharp, topo.border]) if len(topo.border) else sharp
    if not len(edges):
        return []
    adj: dict[int, list[int]] = {}
    for a, b in edges.tolist():
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    used: set = set()
    out = []

    def walk(start, nxt):
        chain = [start]
        prev, cur = start, nxt
        while True:
            used.add((min(prev, cur), max(prev, cur)))
            chain.append(cur)
            if len(adj[cur]) != 2:
                break
            cand = [x for x in adj[cur] if (min(cur, x), max(cur, x)) not in used]
            if not cand:
                break
            prev, cur = cur, cand[0]
        return chain

    # Open chains from their ends (and branch points), then closed loops.
    for v in [v for v, ns in adj.items() if len(ns) != 2] + list(adj):
        for n in adj[v]:
            if (min(v, n), max(v, n)) not in used:
                out.append(topo.p[walk(v, n)])
    return out


def analyze(points: np.ndarray, triangles: np.ndarray, edges: bool = True) -> MeshFeatures:
    from . import holes as holes_mod
    from . import round_surfaces as rs
    from .face_scan import ConeFace, PlaneFace

    topo = Topology(points, triangles)
    if not len(topo.t):
        return MeshFeatures()
    smooth = topo.cos >= np.cos(np.radians(SMOOTH_DEG))
    found = _classify(topo, smooth)

    planes, cones, cyl_faces = [], [], []
    surfaces = list(found.surfaces)
    by_type = {"Plane": 0.0, "Cylinder": 0.0, "Cone": 0.0, "Torus": found.torus_area}
    for f in found.fits:
        if f.kind == "plane":
            planes.append(PlaneFace(normal=f.normal, offset_mm=f.offset, area_mm2=f.area,
                                    centroid=f.centroid))
            by_type["Plane"] += f.area
            surfaces.append({"kind": "plane", "axis": f.normal, "point": f.centroid,
                             "area": f.area, "outward": True})
            continue
        surfaces.append({"kind": "round", "axis": f.axis, "point": f.axis_point,
                         "area": f.area, "outward": not f.concave})
        if f.kind == "cone":
            cones.append(ConeFace(axis_point=f.axis_point, axis_direction=f.axis,
                                  radius_min_mm=f.r_lo, radius_max_mm=f.r_hi,
                                  axial_start=f.z_lo, axial_end=f.z_hi,
                                  half_angle_rad=f.half_angle, area_mm2=f.area))
            by_type["Cone"] += f.area
        else:
            by_type["Cylinder"] += f.area
            if f.concave:
                cyl_faces.append(rs._ConcaveCylFace(
                    radius_mm=f.radius, sweep_rad=f.sweep, depth_mm=f.z_hi - f.z_lo,
                    area_mm2=f.area, axis_point=f.axis_point, axis_direction=f.axis,
                    axial_start=f.z_lo, axial_end=f.z_hi, sweep_start=f.sweep_start,
                    x_dir=f.x_dir))
    bores, fillets = rs._merge_coaxial_bores(cyl_faces)
    holes = holes_mod.build_hole_features(bores, cones, planes)
    for h in holes:
        h.probe_skipped = True          # no exact solid to probe tool access with
    analytic = sum(by_type.values())
    split = {"analytic_area_mm2": analytic, "freeform_area_mm2": found.freeform,
             "other_area_mm2": 0.0, "by_type_mm2": dict(by_type)}
    return MeshFeatures(planes=planes, edges=_edge_polylines(topo) if edges else [],
                        holes=holes, fillets=fillets + found.fillets, cones=cones,
                        surface_split=split, region_count=found.regions, surfaces=surfaces)
