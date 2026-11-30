"""Opening 3D files of any supported type, and writing STEP.

    model = cadio.load(path, units=None)    # a Model: exact shape or mesh
    shape = cadio.load_shape(path)          # exact (or native, translated) only
    cadio.export_step(path, out)            # anything we open, to STEP

The kinds are in `formats`: EXACT files become a TopoDS_Shape (mm); MESH
files become a Mesh (mm); NATIVE files are translated to STEP first
(`native`), then are EXACT. A STEP file holding only triangles (AP242
tessellated) is opened as the mesh it is.

STEP is the only format written. `load` and `export_step` run the CAD
kernel; the mesh readers alone (`meshfiles`) need only numpy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .formats import (EXACT, MESH, NATIVE, FORMATS, Format, all_extensions,  # noqa: F401
                      dialog_filter, format_of, is_supported, kind_of)
from .meshfiles import (DEFAULT_UNITS, UNIT_NAMES, UNITS, Mesh, MeshReadError,  # noqa: F401
                        guess_units, read_mesh)


class CadLoadError(RuntimeError):
    """A file that cannot be opened, with the reason in words."""


class NotExactError(CadLoadError):
    """Exact geometry was needed and the file is a mesh."""


@dataclass
class Model:
    kind: str                       # EXACT or MESH (a NATIVE file arrives as EXACT)
    path: str                       # the file opened
    format: str                     # e.g. "STEP", "STL", "SolidWorks"
    shape: object = None            # TopoDS_Shape, for EXACT
    mesh: Mesh | None = None        # for MESH
    step_path: str | None = None    # for NATIVE: the translated STEP read
    notes: list = field(default_factory=list)

    @property
    def is_mesh(self) -> bool:
        return self.kind == MESH


def _exact_path(path: Path) -> tuple[Path, str | None]:
    """The file to read exact geometry from: itself, or for a native file
    the STEP it was translated to."""
    if kind_of(path) == NATIVE:
        from . import native

        try:
            return Path(native.to_step(path)), "translated"
        except native.NativeError as exc:
            raise CadLoadError(str(exc)) from exc
    return path, None


def load(path, units: str | None = None) -> Model:
    """Open `path` as a Model. `units` is for mesh files without declared
    units (see meshfiles.read_mesh); exact files carry their own."""
    path = Path(path)
    if not path.exists():
        raise CadLoadError(f"File not found: {path}")
    fmt = format_of(path)
    if fmt is None:
        raise CadLoadError(f"{path.name}: not a file type this tool opens "
                           f"({', '.join(sorted({f.name for f in FORMATS}))}).")
    if fmt.kind == MESH:
        try:
            return Model(MESH, str(path), fmt.name, mesh=read_mesh(path, units))
        except MeshReadError as exc:
            raise CadLoadError(str(exc)) from exc
    src, how = _exact_path(path)
    from . import exact

    try:
        shape = exact.read_shape(src)
    except exact.ExactReadError as exc:
        raise CadLoadError(str(exc)) from exc
    notes = [f"Translated from {fmt.name} to STEP."] if how else []
    if exact.mesh_only(shape):
        pts, tris = exact.triangles_of(shape)
        from .meshfiles import weld

        pts, tris = weld(pts, tris)
        if not len(tris):
            raise CadLoadError(f"{path.name} has no surfaces and no triangles.")
        notes.append(f"{path.name} holds only triangles (tessellated {fmt.name}): "
                     f"opened as a mesh.")
        return Model(MESH, str(path), fmt.name, step_path=str(src) if how else None,
                     mesh=Mesh(pts, tris, units="mm", units_declared=True), notes=notes)
    return Model(EXACT, str(path), fmt.name, shape=shape,
                 step_path=str(src) if how else None, notes=notes)


def load_shape(path):
    """The exact shape in `path` (mm). Raises NotExactError for a mesh."""
    path = Path(path)
    if kind_of(path) == MESH:
        raise NotExactError(f"{path.name} is a mesh ({format_of(path).name}): this needs "
                            f"exact geometry (STEP, IGES, BREP or a native CAD file).")
    m = load(path)
    if m.is_mesh:
        raise NotExactError(m.notes[-1] + " This needs exact geometry.")
    return m.shape


def export_step(path, out_path, units: str | None = None, faceted: bool = False) -> dict:
    """Write what `path` holds to STEP at `out_path`.

    Exact geometry is written as it is (AP214). A mesh is written as AP242
    tessellated geometry, or with `faceted` as a solid of planar faces (one
    per triangle: opens as a solid anywhere, but large; limited to
    exact.MAX_FACETED_TRIANGLES). Returns {"path", "kind", "triangles",
    "notes"}.
    """
    from . import exact

    m = load(path, units)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not m.is_mesh:
            exact.write_shape_step(m.shape, out)
            return {"path": str(out), "kind": EXACT, "triangles": 0, "notes": m.notes}
        if faceted:
            exact.write_shape_step(exact.faceted_solid(m.mesh.points, m.mesh.triangles), out)
            how = "a faceted solid (one planar face per triangle)"
        else:
            exact.write_mesh_step(m.mesh.points, m.mesh.triangles, out)
            how = "tessellated geometry (AP242)"
    except exact.ExactReadError as exc:
        raise CadLoadError(str(exc)) from exc
    notes = list(m.mesh.notes) + list(m.notes)
    notes.append(f"A mesh has no exact surfaces: written as {how}.")
    return {"path": str(out), "kind": MESH, "triangles": int(len(m.mesh.triangles)),
            "notes": notes}
