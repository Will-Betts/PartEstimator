"""The separate bodies in a file, and one of them on its own.

A STEP export of an assembly, or of a multi-body part, holds several solids:
the part you want to estimate and the bolts, fixtures or other components
round it. `list_bodies` names them (from the STEP assembly tree where it
has names) with their sizes; `extract_body` writes one to a file of its own,
which is then opened like any other: classified, analysed, unfolded and
exported, as that body alone.

Exact files (STEP, IGES, BREP): the solids. A mesh: its connected pieces
(written out as STL in millimetres).

The extracted files are kept (in %LOCALAPPDATA%\\PartEstimator\\bodies, or
$PE_BODIES_DIR), named after the file and the body, and made again only
when the file changes.
"""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .formats import MESH, kind_of


@dataclass
class Body:
    index: int
    name: str
    volume_mm3: float
    extents_mm: tuple          # sorted, largest first

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# exact geometry
# ---------------------------------------------------------------------------

def _named_step_solids(path: Path) -> list[tuple[str, object]]:
    """(name, solid) for every solid in a STEP file, read through its
    assembly tree so each has its product (or instance) name and is placed
    where the assembly puts it. [] when the tree gives nothing."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool

    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        return []
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name_of(label) -> str:
        attr = TDataStd_Name()
        if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
            return attr.Get().ToExtString().strip()
        return ""

    out: list[tuple[str, object]] = []

    def walk(label, loc, name, depth=0):
        if depth > 32:
            return
        if XCAFDoc_ShapeTool.IsAssembly_s(label):
            comps = TDF_LabelSequence()
            XCAFDoc_ShapeTool.GetComponents_s(label, comps, False)
            for i in range(1, comps.Length() + 1):
                comp = comps.Value(i)
                ref = TDF_Label()
                if not XCAFDoc_ShapeTool.GetReferredShape_s(comp, ref):
                    continue
                inner = loc.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(comp))
                walk(ref, inner, name_of(ref) or name_of(comp) or name, depth + 1)
            return
        shape = XCAFDoc_ShapeTool.GetShape_s(label)
        if shape is None or shape.IsNull():
            return
        for solid in _solids(shape.Moved(loc)):
            out.append((name_of(label) or name, solid))

    roots = TDF_LabelSequence()
    tool.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        root = roots.Value(i)
        walk(root, TopLoc_Location(), name_of(root))
    return out


def _solids(shape) -> list:
    """The solids in `shape` (loose faces stitched into solids first)."""
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .exact import solidify

    shape = solidify(shape)
    out = []
    ex = TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        out.append(TopoDS.Solid_s(ex.Current()))
        ex.Next()
    return out


def _exact_solids(path: Path) -> list[tuple[str, object]]:
    """(name, solid) for every body of an exact file, in a fixed order."""
    from .exact import read_shape

    named = []
    if path.suffix.lower() in (".step", ".stp"):
        try:
            named = _named_step_solids(path)
        except Exception:  # noqa: BLE001 -- the plain reader is the fallback
            named = []
    if not named:
        named = [("", s) for s in _solids(read_shape(path))]
    return _unique_names(named)


#: Names that say nothing: what a translator writes when the body had none.
_NO_NAME = re.compile(r"^(open cascade step translator.*|none|unnamed|solid|body|\s*)$",
                      re.IGNORECASE)


def _unique_names(named):
    """Every body a name of its own: "Body 3" for none, "Bolt (2)" for the
    second of several."""
    seen: dict[str, int] = {}
    out = []
    for i, (name, solid) in enumerate(named, 1):
        name = name if not _NO_NAME.match(name or "") else f"Body {i}"
        seen[name] = seen.get(name, 0) + 1
        out.append((name if seen[name] == 1 else f"{name} ({seen[name]})", solid))
    return out


def _measure(solid) -> tuple[float, tuple]:
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, g)
    box = Bnd_Box()
    BRepBndLib.Add_s(solid, box, True)
    x0, y0, z0, x1, y1, z1 = box.Get()
    ext = tuple(sorted((x1 - x0, y1 - y0, z1 - z0), reverse=True))
    return abs(float(g.Mass())), ext


# ---------------------------------------------------------------------------
# meshes
# ---------------------------------------------------------------------------

def _mesh_pieces(path: Path, units) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, points mm, triangles) for each connected piece of a mesh,
    biggest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .meshfiles import read_mesh

    m = read_mesh(path, units)
    t = m.triangles
    n = len(m.points)
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _k, label = connected_components(g, directed=False)
    pieces = []
    for lab in np.unique(label[t[:, 0]]):
        tri = t[label[t[:, 0]] == lab]
        used = np.unique(tri)
        remap = np.full(n, -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        pieces.append((m.points[used], remap[tri]))
    pieces.sort(key=lambda pt: -len(pt[1]))
    return [(f"Body {i}", p, tr) for i, (p, tr) in enumerate(pieces, 1)]


def _mesh_volume(p, t) -> float:
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))


def write_stl(path: Path, points, triangles) -> None:
    """A binary STL (mm)."""
    p = np.asarray(points, dtype=np.float32)
    t = np.asarray(triangles, dtype=np.int64)
    rec = np.zeros(len(t), dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)),
                                           ("a", "<u2")]))
    rec["v"] = p[t]
    with open(path, "wb") as fh:
        fh.write(b"PartEstimator body (mm)".ljust(80, b" "))
        fh.write(np.uint32(len(t)).tobytes())
        fh.write(rec.tobytes())


# ---------------------------------------------------------------------------
# the two calls
# ---------------------------------------------------------------------------

def list_bodies(path, units: str | None = None) -> list[Body]:
    """The bodies in `path`, in a fixed order (the same order
    extract_body's index refers to)."""
    path = Path(path)
    out = []
    if kind_of(path) == MESH:
        for i, (name, p, t) in enumerate(_mesh_pieces(path, units)):
            ext = tuple(sorted(np.ptp(p, axis=0).tolist(), reverse=True))
            out.append(Body(i, name, _mesh_volume(p, t), ext))
        return out
    for i, (name, solid) in enumerate(_exact_solids(path)):
        vol, ext = _measure(solid)
        out.append(Body(i, name, vol, ext))
    return out


def list_bodies_to_dicts(path, units: str | None = None) -> list[dict]:
    """list_bodies, picklable (for a worker process)."""
    return [b.to_dict() for b in list_bodies(path, units)]


def bodies_dir() -> Path:
    env = os.environ.get("PE_BODIES_DIR")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(base) / "PartEstimator" / "bodies"


def _safe(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")[:60] or "body"


def extract_body(path, index: int, units: str | None = None) -> str:
    """Write body `index` of `path` to a file of its own and return its
    path: STEP for an exact file, STL (mm) for a mesh."""
    path = Path(path).resolve()
    st = path.stat()
    key = f"{str(path).lower()}|{st.st_size}|{st.st_mtime_ns}|{index}|{units}".encode()
    folder = bodies_dir() / hashlib.sha1(key).hexdigest()[:16]
    mesh = kind_of(path) == MESH
    if mesh:
        pieces = _mesh_pieces(path, units)
        if not 0 <= index < len(pieces):
            raise IndexError(f"{path.name} has {len(pieces)} bodies, not {index + 1}")
        name, p, t = pieces[index]
        out = folder / f"{path.stem} - {_safe(name)}.stl"
        if not out.exists():
            folder.mkdir(parents=True, exist_ok=True)
            write_stl(out, p, t)
        return str(out)
    solids = _exact_solids(path)
    if not 0 <= index < len(solids):
        raise IndexError(f"{path.name} has {len(solids)} bodies, not {index + 1}")
    name, solid = solids[index]
    out = folder / f"{path.stem} - {_safe(name)}.step"
    if not out.exists():
        from .exact import write_shape_step

        folder.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(f".{os.getpid()}.tmp")
        write_shape_step(solid, part)
        os.replace(part, out)
    return str(out)
