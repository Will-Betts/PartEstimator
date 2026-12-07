"""Edge convexity: how much of the part's edge length is INTERNAL corners.

Total edge length is a poor complexity measure -- it's dominated by tangent
edges and by however the modeller happened to split surfaces. Concave edge
length is much better aligned with machining effort, because internal
corners are exactly what force small tools, slow contouring passes and
extra finishing work. An outside corner costs nothing; an inside corner
costs a tool change and a feed reduction.

Convexity test
--------------
For an edge shared by faces F1 and F2, with OUTWARD normals n1 and n2 at a
point on the edge, and t the edge tangent oriented along F1's wire
direction (interior of F1 on the left):

    dot(n1 x n2, t) > 0  ->  CONVEX   (outside corner)
    dot(n1 x n2, t) < 0  ->  CONCAVE  (inside corner)

Derived on two cases with known answers -- the outside corner of a box, and
the inside corner where a wall meets a slab -- and asserted in selftest.py
against a real box (which must have zero concave edge length) and a plate
with a bore (whose two circular edges must be concave).

Orientation bookkeeping: the tangent from the curve is flipped if the edge
is REVERSED within F1, and flipped again if F1 itself is REVERSED, since
both invert the effective wire direction.

Detail
------
Finishing is priced by area, which misses small detail: a hundred 0.01 in
steps have the area of one 1 in step but each needs its own pass. So the
same walk also measures, leaving out the faces of holes (the hole term
times those):

  * the DETAIL edge length: sharp edges, convex and concave, where neither
    face is a hole's;
  * the detail REGIONS: faces joined across tangent edges (a wall and the
    fillets that blend into it, a cylinder split in two by the modeller)
    count as one -- roughly one region per toolpath.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape

from .normals import sampled_outward_normal

# Below this angle between the two face normals the edge is "smooth"
# (tangent-continuous) and neither convex nor concave in any meaningful
# sense -- e.g. where a fillet blends into a wall. Counting those would
# reintroduce exactly the noise this measure exists to avoid.
SMOOTH_EDGE_ANGLE_RAD = np.radians(5.0)


@dataclass
class EdgeConvexityResult:
    concave_length_mm: float = 0.0
    convex_length_mm: float = 0.0
    smooth_length_mm: float = 0.0
    total_length_mm: float = 0.0
    concave_edge_count: int = 0
    convex_edge_count: int = 0
    # Detail (see the module notes): hole faces left out.
    detail_concave_mm: float = 0.0
    detail_convex_mm: float = 0.0
    detail_region_count: int = 0

    @property
    def detail_length_mm(self) -> float:
        return self.detail_concave_mm + self.detail_convex_mm

    @property
    def concave_fraction(self) -> float:
        classified = self.concave_length_mm + self.convex_length_mm
        return (self.concave_length_mm / classified) if classified > 0 else 0.0


def _uv_on_face(edge, face, param):
    """Parameter-space point (u, v) on `face` for a point at curve parameter
    `param` on `edge`, via the edge's pcurve. Returns None when the edge has
    no pcurve on that face."""
    result = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
    if result is None:
        return None
    curve2d = result[0] if isinstance(result, (tuple, list)) else result
    if curve2d is None:
        return None
    pnt2d = curve2d.Value(param)
    return pnt2d.X(), pnt2d.Y()


class _Regions:
    """Union-find over face indices."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def compute_edge_convexity(shape: TopoDS_Shape, should_cancel=None, face_map=None,
                           skip_faces=None) -> EdgeConvexityResult:
    """Classifies every two-face edge as concave, convex or smooth and sums
    their lengths; and measures the detail (module notes). `skip_faces`,
    indexed like `face_map` from 0 (TopExp.MapShapes order, as the face scan
    numbers them), marks the faces of holes."""
    result = EdgeConvexityResult()

    edge_to_faces = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, edge_to_faces)
    if face_map is None:
        face_map = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    n_faces = face_map.Extent()
    skip = [False] * n_faces
    if skip_faces is not None and len(skip_faces) == n_faces:
        skip = [bool(s) for s in skip_faces]
    regions = _Regions(n_faces)

    def index(face) -> int:
        return face_map.FindIndex(face) - 1           # -1: not in the map

    for i in range(1, edge_to_faces.Extent() + 1):
        if should_cancel is not None and (i % 512 == 0) and should_cancel():
            break

        edge = TopoDS.Edge_s(edge_to_faces.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        faces = edge_to_faces.FindFromIndex(i)
        if faces.Extent() != 2:
            continue  # boundary edge of an open shell, or a non-manifold join

        try:
            curve = BRepAdaptor_Curve(edge)
            length = float(GCPnts_AbscissaPoint.Length_s(curve))
            if length <= 0:
                continue
            mid = 0.5 * (curve.FirstParameter() + curve.LastParameter())

            face_list = [TopoDS.Face_s(shp) for shp in faces]
            if len(face_list) != 2:
                continue
            f1, f2 = face_list
            i1, i2 = index(f1), index(f2)
            detail = i1 >= 0 and i2 >= 0 and not skip[i1] and not skip[i2]

            normals = []
            ok = True
            for f in (f1, f2):
                uv = _uv_on_face(edge, f, mid)
                if uv is None:
                    ok = False
                    break
                adaptor = BRepAdaptor_Surface(f, True)
                n = sampled_outward_normal(f, adaptor, uv[0], uv[1])
                if n is None:
                    ok = False
                    break
                normals.append(n)
            if not ok:
                continue
            n1, n2 = normals

            cross = np.cross(n1, n2)
            sin_angle = float(np.linalg.norm(cross))
            result.total_length_mm += length
            if sin_angle < np.sin(SMOOTH_EDGE_ANGLE_RAD):
                result.smooth_length_mm += length
                if detail:
                    regions.join(i1, i2)
                continue

            # Tangent, oriented along f1's wire direction.
            d1 = curve.DN(mid, 1)
            tangent = np.array([d1.X(), d1.Y(), d1.Z()], dtype=float)
            norm = np.linalg.norm(tangent)
            if norm < 1e-12:
                continue
            tangent /= norm

            edge_orientation_in_f1 = _edge_orientation_in_face(edge, f1)
            if edge_orientation_in_f1 == TopAbs_REVERSED:
                tangent = -tangent
            # NOTE: no separate flip for f1 being REVERSED. TopExp_Explorer
            # composes orientations as it descends, so the edge orientation
            # read from inside f1 already includes f1's own reversal.
            # Flipping again (as v2.5 did) classified half of a plain box's
            # edges as concave.

            if float(np.dot(cross, tangent)) < 0:
                result.concave_length_mm += length
                result.concave_edge_count += 1
                if detail:
                    result.detail_concave_mm += length
            else:
                result.convex_length_mm += length
                result.convex_edge_count += 1
                if detail:
                    result.detail_convex_mm += length
        except Exception:  # noqa: BLE001 - one bad edge shouldn't lose the metric
            continue

    result.detail_region_count = len({regions.find(i) for i in range(n_faces) if not skip[i]})
    return result


def _edge_orientation_in_face(edge, face):
    """The edge's orientation as recorded within `face` (which can differ
    from the edge's standalone orientation)."""
    explorer = TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        candidate = explorer.Current()
        if candidate.IsSame(edge):
            return candidate.Orientation()
        explorer.Next()
    return edge.Orientation()
