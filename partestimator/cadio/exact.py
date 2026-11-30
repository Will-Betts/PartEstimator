"""Exact (equation-driven) files through the CAD kernel, and STEP out.

STEP, IGES and BREP become a TopoDS_Shape in millimetres. A STEP file can
also hold only triangles (AP242 tessellated geometry, as this tool writes
for a mesh): `mesh_only` spots a shape with no real surfaces, so it is
handled as the mesh it is.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np


class ExactReadError(RuntimeError):
    pass


@contextmanager
def _statics(**values):
    """Set Interface_Static string values for the block, then put them back:
    they are process-wide, and the fixture export writes STEP too."""
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Controller

    STEPControl_Controller.Init_s()          # registers the write.step.* names
    old = {}
    for k, v in values.items():
        k = k.replace("__", ".")
        old[k] = Interface_Static.CVal_s(k)
        Interface_Static.SetCVal_s(k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            if v:
                Interface_Static.SetCVal_s(k, v)


def read_shape(path) -> "TopoDS_Shape":
    """The shape in a STEP, IGES or BREP file, in mm."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static

    path = Path(path)
    ext = path.suffix.lower()
    if not path.exists():
        raise ExactReadError(f"File not found: {path}")
    if ext in (".step", ".stp", ".iges", ".igs"):
        Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
        if ext in (".step", ".stp"):
            from OCP.STEPControl import STEPControl_Reader

            reader = STEPControl_Reader()
        else:
            from OCP.IGESControl import IGESControl_Reader

            reader = IGESControl_Reader()
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise ExactReadError(f"Could not read {path.name}")
        if reader.TransferRoots() < 1:
            raise ExactReadError(f"{path.name} contained no transferable roots")
        shape = reader.OneShape()
    elif ext in (".brep", ".brp"):
        from OCP.BRep import BRep_Builder
        from OCP.BRepTools import BRepTools
        from OCP.TopoDS import TopoDS_Shape

        shape = TopoDS_Shape()
        if not BRepTools.Read_s(shape, str(path), BRep_Builder()):
            raise ExactReadError(f"Could not read {path.name}")
    else:
        raise ExactReadError(f"Not an exact CAD file: {path.name}")
    if shape is None or shape.IsNull():
        raise ExactReadError(f"{path.name} produced no geometry")
    return solidify(shape)


#: Gap closed when stitching loose faces into a solid (mm). IGES is mostly
#: trimmed surfaces, written to the sending system's own tolerance.
SEW_TOLERANCE_MM = 0.01


def solidify(shape):
    """`shape` as solids: unchanged when it has any; else its faces sewn,
    and each closed shell made a solid. Faces that do not close stay as
    they are (a surface model: volume-based measures will be zero)."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepLib import BRepLib
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    if TopExp_Explorer(shape, TopAbs_SOLID).More() or not TopExp_Explorer(
            shape, TopAbs_FACE).More() or mesh_only(shape):
        return shape
    sew = BRepBuilderAPI_Sewing(SEW_TOLERANCE_MM)
    sew.Add(shape)
    sew.Perform()
    sewn = sew.SewedShape()
    solids = []
    ex = TopExp_Explorer(sewn, TopAbs_SHELL)
    while ex.More():
        shell = TopoDS.Shell_s(ex.Current())
        if BRep_Tool.IsClosed_s(shell):
            made = BRepBuilderAPI_MakeSolid(shell)
            if made.IsDone():
                solid = made.Solid()
                BRepLib.OrientClosedSolid_s(solid)
                solids.append(solid)
        ex.Next()
    if not solids:
        return sewn
    if len(solids) == 1:
        return solids[0]
    comp, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(comp)
    for s in solids:
        b.Add(comp, s)
    return comp


def _faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        yield TopoDS.Face_s(ex.Current())
        ex.Next()


def mesh_only(shape) -> bool:
    """True when no face has a surface: triangles only (tessellated STEP)."""
    from OCP.BRep import BRep_Tool

    any_face = False
    for f in _faces(shape):
        any_face = True
        if BRep_Tool.Surface_s(f) is not None:      # a null handle comes back as None
            return False
    return any_face


def triangles_of(shape) -> tuple[np.ndarray, np.ndarray]:
    """The stored triangulation of every face, as (points, triangles) in mm."""
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location

    pts, tris, base = [], [], 0
    for f in _faces(shape):
        loc = TopLoc_Location()
        t = BRep_Tool.Triangulation_s(f, loc)
        if t is None:
            continue
        trsf = loc.Transformation()
        n = t.NbNodes()
        p = np.empty((n, 3))
        for i in range(1, n + 1):
            q = t.Node(i).Transformed(trsf)
            p[i - 1] = (q.X(), q.Y(), q.Z())
        m = t.NbTriangles()
        tr = np.empty((m, 3), dtype=np.int64)
        for i in range(1, m + 1):
            tr[i - 1] = t.Triangle(i).Get()
        pts.append(p)
        tris.append(tr - 1 + base)
        base += n
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.vstack(pts), np.vstack(tris)


def write_shape_step(shape, out_path) -> None:
    """An exact shape to STEP (AP214, mm)."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    with _statics(write__step__unit="MM"):
        w = STEPControl_Writer()
        if w.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone:
            raise ExactReadError("The shape could not be translated to STEP")
        if w.Write(str(out_path)) != IFSelect_RetDone:
            raise ExactReadError(f"Could not write {out_path}")


def mesh_face(points: np.ndarray, triangles: np.ndarray):
    """A face holding only a triangulation (no surface)."""
    from OCP.BRep import BRep_Builder
    from OCP.gp import gp_Pnt
    from OCP.Poly import Poly_Triangle, Poly_Triangulation
    from OCP.TopoDS import TopoDS_Face

    tri = Poly_Triangulation(len(points), len(triangles), False)
    for i, p in enumerate(np.asarray(points, dtype=float).tolist(), 1):
        tri.SetNode(i, gp_Pnt(*p))
    for i, (a, b, c) in enumerate((np.asarray(triangles) + 1).tolist(), 1):
        tri.SetTriangle(i, Poly_Triangle(a, b, c))
    face = TopoDS_Face()
    BRep_Builder().MakeFace(face, tri)
    return face


def write_mesh_step(points, triangles, out_path) -> None:
    """A mesh to STEP as AP242 tessellated geometry: compact, and current
    CAD systems open it (as a mesh/graphics body; it has no exact faces to
    give them)."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    face = mesh_face(points, triangles)
    with _statics(write__step__schema="AP242DIS", write__step__tessellated="OnNoBRep",
                  write__step__unit="MM"):
        w = STEPControl_Writer()
        if w.Transfer(face, STEPControl_AsIs) != IFSelect_RetDone:
            raise ExactReadError("The mesh could not be translated to STEP")
        if w.Write(str(out_path)) != IFSelect_RetDone:
            raise ExactReadError(f"Could not write {out_path}")


#: Above this, a faceted STEP (a planar face per triangle) is too big to be
#: useful: about 5 kB and 0.5 ms per triangle.
MAX_FACETED_TRIANGLES = 50_000


def faceted_solid(points, triangles):
    """A mesh as a solid of planar faces, one per triangle: opens as a solid
    in any CAD system, but large and slow. Returns the shape."""
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon,
                                    BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing)
    from OCP.BRepLib import BRepLib
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    pts = np.asarray(points, dtype=float)
    tris = np.asarray(triangles, dtype=np.int64)
    if len(tris) > MAX_FACETED_TRIANGLES:
        raise ExactReadError(f"{len(tris):,} triangles is too many for a faceted STEP "
                             f"(limit {MAX_FACETED_TRIANGLES:,}).")
    sew = BRepBuilderAPI_Sewing(1e-6 * max(1.0, float(np.ptp(pts, axis=0).max())))
    gp = [gp_Pnt(*p) for p in pts.tolist()]
    for a, b, c in tris.tolist():
        poly = BRepBuilderAPI_MakePolygon(gp[a], gp[b], gp[c], True)
        if not poly.IsDone():
            continue
        f = BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if f.IsDone():
            sew.Add(f.Face())
    sew.Perform()
    shape = sew.SewedShape()
    ex = TopExp_Explorer(shape, TopAbs_SHELL)
    if ex.More():
        shell = TopoDS.Shell_s(ex.Current())
        made = BRepBuilderAPI_MakeSolid(shell)
        if made.IsDone():
            solid = made.Solid()
            BRepLib.OrientClosedSolid_s(solid)
            return solid
    return shape
