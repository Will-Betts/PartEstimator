"""Make a flat pattern machinable: dogbone reliefs for a minimum cut radius.

A flat cut out on a mill rather than a laser or punch cannot have a sharp
inside corner: the cutter is round, and in every corner where the material
turns in on itself (a notch in the outline, a corner of a cut-out) it leaves
a fillet of its own radius behind. A fillet in that corner moves the edge,
and a bend relief or a slot that has to take a mating part then does not.

The usual answer is a DOGBONE: let the cutter run on along the corner's
bisector until its edge reaches the corner itself. The corner is then cut
clean and the extra cut lies inside the part, where nothing mates with it.
The cutter's path in from where it first touched both edges to where it
touches the corner sweeps an OBROUND (a slot of the cutter's width), and
that obround is the relief cut here.

    corner c, open wedge angle theta (the angle the cut region has there),
    bisector u pointing into the cut region, cutter radius r:

      touches both edges at   f = c + r / sin(theta/2) * u
      touches the corner at   g = c + r * u
      relief                  the obround of radius r from g to f

For a square corner f and g are 0.41 r apart: a near-round relief. The
sharper the corner, the longer the slot.

What gets a relief:
  * every vertex where the outline turns in on the material (a reflex corner
    of the outline, any corner of a cut-out), when sharper than straight by
    more than CORNER_MIN_DEG;
  * every inside arc smaller than the cutter (a fillet the cutter cannot
    follow), from the corner its two tangent lines meet at.

What does not, and is reported instead:
  * a slot, notch or relief narrower than the cutter: no relief makes it
    cuttable (the cutter cannot get in), so it is listed for the programmer;
  * a round hole smaller than the cutter: it is drilled, not milled.

Works on the largest planar face of the flat solid -- one side of the
blank -- and cuts every relief through the whole thickness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: A junction must turn by more than this to be a corner (degrees).
CORNER_MIN_DEG = 0.5
#: An open wedge narrower than this (degrees) is a slot end, not a corner.
WEDGE_MIN_DEG = 10.0
#: Geometric tolerance (mm): about a thou.
TOL_MM = 0.025
MM_PER_INCH = 25.4


@dataclass
class Relief:
    corner: tuple          # the corner the cutter reaches (mm)
    start: tuple           # cutter centre where it first touches both edges
    end: tuple             # cutter centre where it touches the corner
    wedge_deg: float       # the cut region's angle at the corner


@dataclass
class MachinableResult:
    shape: object = None                   # the relieved solid
    radius_mm: float = 0.0
    reliefs: list = field(default_factory=list)       # Relief
    too_narrow: list = field(default_factory=list)    # (point mm, why)
    small_holes: int = 0                   # round holes smaller than the cutter
    volume_removed_mm3: float = 0.0

    def summary(self, unit_in: bool = True) -> str:
        r = self.radius_mm / MM_PER_INCH if unit_in else self.radius_mm
        u = '"' if unit_in else " mm"
        parts = [f"{len(self.reliefs)} relief(s) for a {r:.4g}{u} minimum cut radius"]
        if self.too_narrow:
            parts.append(f"{len(self.too_narrow)} spot(s) narrower than the cutter, "
                         f"left as drawn")
        if self.small_holes:
            parts.append(f"{self.small_holes} hole(s) smaller than the cutter (drilled)")
        return "; ".join(parts) + "."


class MachinableError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# reading the face's boundary
# ---------------------------------------------------------------------------

@dataclass
class _Edge:
    p0: np.ndarray            # start, in the direction the wire runs
    p1: np.ndarray            # end
    t0: np.ndarray            # unit tangent at the start
    t1: np.ndarray            # unit tangent at the end
    circle: bool = False
    radius: float = 0.0
    centre: np.ndarray | None = None
    sweep: float = 0.0        # radians, for a circle
    closed: bool = False


def _vec(v) -> np.ndarray:
    return np.array([v.X(), v.Y(), v.Z()], dtype=float)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-15 else v


def _edges_of(wire, face) -> list[_Edge]:
    """The wire's edges in order, each read in the direction the wire runs."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomAbs import GeomAbs_Circle
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_REVERSED

    from .topo import edge_has_curve

    out = []
    ex = BRepTools_WireExplorer(wire, face)
    while ex.More():
        edge = ex.Current()
        ex.Next()
        if not edge_has_curve(edge):
            continue                       # a seam or degenerate edge: no corner
        c = BRepAdaptor_Curve(edge)
        a, b = c.FirstParameter(), c.LastParameter()
        rev = edge.Orientation() == TopAbs_REVERSED
        ends = []
        for u in (a, b):
            p, v = gp_Pnt(), gp_Vec()
            c.D1(u, p, v)
            ends.append((_vec(p), _unit(_vec(v))))
        (pa, ta), (pb, tb) = ends
        if rev:
            e = _Edge(pb, pa, -tb, -ta)
        else:
            e = _Edge(pa, pb, ta, tb)
        if np.linalg.norm(e.p1 - e.p0) < 1e-9 and abs(b - a) < 1e-12:
            continue                       # degenerate
        if c.GetType() == GeomAbs_Circle:
            circ = c.Circle()
            e.circle = True
            e.radius = circ.Radius()
            e.centre = _vec(circ.Location())
            e.sweep = abs(b - a)
            e.closed = e.sweep > 2 * math.pi - 1e-6
        out.append(e)
    return out


def _largest_plane(shape):
    """(face, outward unit normal, a point on it) of the largest planar face."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    best, best_area = None, 0.0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face_s(ex.Current())
        ex.Next()
        s = BRepAdaptor_Surface(f)
        if s.GetType() != GeomAbs_Plane:
            continue
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, props)
        if props.Mass() > best_area:
            best, best_area = f, props.Mass()
    if best is None:
        raise MachinableError("the flat has no planar face")
    pln = BRepAdaptor_Surface(best).Plane()
    n = _vec(pln.Axis().Direction())
    if best.Orientation() == TopAbs_REVERSED:
        n = -n
    return best, _unit(n), _vec(pln.Location())


def _signed_area(pts: list[np.ndarray], n: np.ndarray) -> float:
    total = np.zeros(3)
    for i in range(len(pts)):
        total += np.cross(pts[i], pts[(i + 1) % len(pts)])
    return 0.5 * float(total @ n)


def _wire_points(edges: list[_Edge]) -> list[np.ndarray]:
    pts = []
    for e in edges:
        pts.append(e.p0)
        if e.circle:
            # Enough of the arc that a round wire has an area.
            mid = e.centre + e.radius * _unit((e.p0 + e.p1) / 2 - e.centre) \
                if np.linalg.norm((e.p0 + e.p1) / 2 - e.centre) > 1e-9 else e.p0
            pts.append(mid)
    return pts


# ---------------------------------------------------------------------------
# the corners
# ---------------------------------------------------------------------------

@dataclass
class _Corner:
    point: np.ndarray        # the corner the cutter must reach
    bisector: np.ndarray     # unit, into the cut region
    wedge: float             # the cut region's angle there, radians


def _corners(edges: list[_Edge], n: np.ndarray, side: float, radius: float,
             tol: float, result: MachinableResult) -> list[_Corner]:
    """The corners of one wire a cutter of `radius` cannot reach. `side` is +1
    when the material lies to the left of the wire's direction (about n)."""
    out = []
    corner_min = math.radians(CORNER_MIN_DEG)
    wedge_min = math.radians(WEDGE_MIN_DEG)
    k = len(edges)
    for i, e in enumerate(edges):
        # An inside arc the cutter cannot follow.
        if e.circle:
            mid_dir = (e.p0 + e.p1) / 2 - e.centre
            left = np.cross(n, e.t0)
            # Material on the left; an inside (concave) arc has its centre
            # on the cut side, the right.
            concave = side * float((e.centre - e.p0) @ left) < 0
            if concave and e.radius < radius - tol:
                if e.closed:
                    result.small_holes += 1
                elif e.sweep >= math.pi - wedge_min:
                    result.too_narrow.append(
                        (tuple(e.centre), "a slot end or notch narrower than the cutter"))
                else:
                    a = np.column_stack([e.t0, e.t1])
                    sol, *_ = np.linalg.lstsq(a, e.p1 - e.p0, rcond=None)
                    c = e.p0 + sol[0] * e.t0
                    bis = _unit(e.t1 - e.t0)
                    if float(np.linalg.norm(mid_dir)) > 1e-12 and float(bis @ mid_dir) > 0:
                        bis = -bis              # into the cut region, past the arc
                    out.append(_Corner(c, bis, math.pi - e.sweep))
        # The junction with the next edge.
        if k < 2 and not (k == 1 and not e.closed):
            continue
        nxt = edges[(i + 1) % k]
        t1, t2 = e.t1, nxt.t0
        turn = side * float(np.cross(t1, t2) @ n)
        phi = math.acos(max(-1.0, min(1.0, float(t1 @ t2))))
        if turn >= 0 or phi < corner_min:
            continue                            # straight on, or an outside corner
        wedge = math.pi - phi
        if wedge < wedge_min:
            result.too_narrow.append(
                (tuple(e.p1), "a slit or notch narrower than the cutter"))
            continue
        out.append(_Corner(e.p1.copy(), _unit(t2 - t1), wedge))
    return out


# ---------------------------------------------------------------------------
# the reliefs
# ---------------------------------------------------------------------------

def P(v):
    """A gp_Pnt at the 3-vector `v`."""
    from OCP.gp import gp_Pnt

    return gp_Pnt(*map(float, v))


def _obround_face(a: np.ndarray, b: np.ndarray, r: float, n: np.ndarray):
    """A planar face: the obround of radius r from centre a to centre b."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
                                    BRepBuilderAPI_MakeWire)
    from OCP.GC import GC_MakeArcOfCircle, GC_MakeSegment
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir

    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        circ = gp_Circ(gp_Ax2(P(a), gp_Dir(*map(float, n))), float(r))
        wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circ).Edge()).Wire()
        return BRepBuilderAPI_MakeFace(wire, True).Face()
    u = d / length
    w = _unit(np.cross(n, u))
    segs = [
        GC_MakeSegment(P(a + r * w), P(b + r * w)).Value(),
        GC_MakeArcOfCircle(P(b + r * w), P(b + r * u), P(b - r * w)).Value(),
        GC_MakeSegment(P(b - r * w), P(a - r * w)).Value(),
        GC_MakeArcOfCircle(P(a - r * w), P(a - r * u), P(a + r * w)).Value(),
    ]
    mw = BRepBuilderAPI_MakeWire()
    for s in segs:
        mw.Add(BRepBuilderAPI_MakeEdge(s).Edge())
    return BRepBuilderAPI_MakeFace(mw.Wire(), True).Face()


def _distance(point: np.ndarray, shape) -> float:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
    d = BRepExtrema_DistShapeShape(v, shape)
    return float(d.Value()) if d.IsDone() else math.inf


def _volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    return abs(p.Mass())


def _merged(spots, within: float):
    """One report per place: a narrow slot has two corners at its end."""
    out = []
    for point, why in spots:
        if all(np.linalg.norm(np.subtract(point, q)) > within for q, _ in out):
            out.append((point, why))
    return out


def make_machinable(solid, radius_mm: float, tol_mm: float = TOL_MM) -> MachinableResult:
    """The flat `solid` with an obround dogbone in every inside corner a
    cutter of `radius_mm` cannot reach (see the module notes)."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Trsf, gp_Vec
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_VERTEX, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_ListOfShape
    from OCP.BRep import BRep_Tool

    if solid is None or solid.IsNull():
        raise MachinableError("there is no flat solid")
    r = float(radius_mm)
    result = MachinableResult(shape=solid, radius_mm=r)
    if r <= tol_mm:
        return result

    face, n, origin = _largest_plane(solid)

    # How thick the flat is behind that face, for cutting right through.
    depth = 0.0
    ex = TopExp_Explorer(solid, TopAbs_VERTEX)
    while ex.More():
        p = _vec(BRep_Tool.Pnt_s(TopoDS.Vertex_s(ex.Current())))
        ex.Next()
        depth = max(depth, float((origin - p) @ n))
    if depth <= tol_mm:
        raise MachinableError("the flat has no thickness")

    # Which side of a wire's direction the material lies: the outer wire,
    # traced as the face sees it, goes round the material anticlockwise
    # about the outward normal when the material is on its left.
    outer = BRepTools.OuterWire_s(face)
    outer_edges = _edges_of(outer, face)
    side = 1.0 if _signed_area(_wire_points(outer_edges), n) > 0 else -1.0

    corners: list[_Corner] = []
    wx = TopExp_Explorer(face, TopAbs_WIRE)
    while wx.More():
        wire = TopoDS.Wire_s(wx.Current())
        wx.Next()
        edges = outer_edges if wire.IsSame(outer) else _edges_of(wire, face)
        corners.extend(_corners(edges, n, side, r, tol_mm, result))

    tools = TopTools_ListOfShape()
    margin = max(1.0, 0.1 * depth)
    for c in corners:
        half = c.wedge / 2.0
        start = c.point + (r / math.sin(half)) * c.bisector
        end = c.point + r * c.bisector
        # The cutter has to be able to stand at the start: a notch narrower
        # than the cutter has nowhere for it to come from.
        if _distance(start, face) < r - tol_mm:
            result.too_narrow.append((tuple(c.point), "a notch or slot narrower "
                                                      "than the cutter"))
            continue
        result.reliefs.append(Relief(tuple(c.point), tuple(start), tuple(end),
                                     math.degrees(c.wedge)))
        prof = _obround_face(end, start, r, n)
        shift = gp_Trsf()
        shift.SetTranslation(gp_Vec(*map(float, n * margin)))
        prof = BRepBuilderAPI_Transform(prof, shift, True).Shape()
        tools.Append(BRepPrimAPI_MakePrism(
            prof, gp_Vec(*map(float, -n * (depth + 2 * margin)))).Shape())

    result.too_narrow = _merged(result.too_narrow, 2.0 * r + tol_mm)
    if not result.reliefs:
        return result

    args = TopTools_ListOfShape()
    args.Append(solid)
    cut = BRepAlgoAPI_Cut()
    cut.SetArguments(args)
    cut.SetTools(tools)
    cut.Build()
    if not cut.IsDone():
        raise MachinableError("the reliefs could not be cut")
    out = cut.Shape()
    unify = ShapeUpgrade_UnifySameDomain(out, True, True, True)
    unify.Build()
    out = unify.Shape()
    if out is None or out.IsNull() or not BRepCheck_Analyzer(out).IsValid():
        raise MachinableError("cutting the reliefs left an invalid solid")
    before, after = _volume(solid), _volume(out)
    if not 0.0 < after < before:
        raise MachinableError("cutting the reliefs did not remove material")
    result.shape = out
    result.volume_removed_mm3 = before - after
    return result


def write_machinable(solid, radius_mm: float, path) -> MachinableResult:
    """make_machinable, written to the STEP file `path`."""
    from .load import export_step

    res = make_machinable(solid, radius_mm)
    export_step(res.shape, path)
    return res
