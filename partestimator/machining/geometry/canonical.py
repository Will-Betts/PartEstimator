"""Spline faces that are really planes, cylinders, cones, spheres or tori.

Some CAD systems, and some STEP export settings, write every face as a
B-spline, the flat ones included. Read as they are, such a part has no
planar faces, no cylindrical holes and no walls: every square inch is
"freeform", priced as ball-nose surfacing, and the holes are not found.
A plate came out at more than twice its measured time this way.

Each B-spline or Bezier face is tested against the analytic surfaces
(OCCT's GeomConvert_SurfToAnaSurf); one that matches to within
RECOGNISE_TOL_MM is rebuilt on that surface, with the same boundary.
Neighbouring faces that are now one surface (an exporter often splits a
flat face into patches) are merged. A shape with no spline face is
returned as it is, so ordinary files are untouched.
"""
from __future__ import annotations

#: How far a spline face may stray from the analytic surface (mm) and still
#: be read as it. Well inside any machining tolerance, well outside the
#: exporter's own approximation of a plane or cylinder.
RECOGNISE_TOL_MM = 1e-3


def recognize(shape, tol_mm: float = RECOGNISE_TOL_MM):
    """(shape, n): `shape` with each spline face that is really an analytic
    surface rebuilt on it, and how many were. `shape` itself when none."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_BSplineSurface
    from OCP.GeomConvert import GeomConvert_SurfToAnaSurf
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_FACE, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    if shape is None or shape.IsNull():
        return shape, 0
    spline = (GeomAbs_BSplineSurface, GeomAbs_BezierSurface)
    reshape = BRepTools_ReShape()
    builder = BRep_Builder()
    n = 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face_s(ex.Current())
        ex.Next()
        try:
            if BRepAdaptor_Surface(face).GetType() not in spline:
                continue
            loc = TopLoc_Location()
            surf = BRep_Tool.Surface_s(face, loc)
            conv = GeomConvert_SurfToAnaSurf(surf)
            analytic = conv.ConvertToAnalytical(tol_mm)
        except Exception:  # noqa: BLE001 -- a face that will not convert stays as it is
            continue
        if analytic is None:
            continue
        new = TopoDS.Face_s(face.EmptyCopied())
        builder.UpdateFace(new, analytic, loc,
                           max(BRep_Tool.Tolerance_s(face), float(conv.Gap())))
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        while wires.More():
            builder.Add(new, wires.Current())
            wires.Next()
        reshape.Replace(face, new)
        n += 1
    if not n:
        return shape, 0
    try:
        out = reshape.Apply(shape)
        # The edges carry their curves on the old spline surfaces: rebuilt
        # on the new ones.
        fix = ShapeFix_Shape(out)
        fix.Perform()
        out = fix.Shape()
        unify = ShapeUpgrade_UnifySameDomain(out, True, True, True)
        unify.Build()
        out = unify.Shape()
    except Exception:  # noqa: BLE001 -- the file as it was is still usable
        return shape, 0
    if out is None or out.IsNull() or not _valid_like(shape, out):
        return shape, 0
    return out, n


def _valid_like(before, after) -> bool:
    """The rebuilt shape is as valid as the original and holds the same
    volume (to 0.1%), or the original is kept."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    if not BRepCheck_Analyzer(after).IsValid() and BRepCheck_Analyzer(before).IsValid():
        return False

    def volume(s):
        p = GProp_GProps()
        BRepGProp.VolumeProperties_s(s, p)
        return abs(p.Mass())

    v0, v1 = volume(before), volume(after)
    return v0 <= 0 or abs(v1 - v0) <= 1e-3 * v0
