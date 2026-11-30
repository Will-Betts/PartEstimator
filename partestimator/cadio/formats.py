"""The 3D file types the tool opens, by extension.

Two kinds:

  EXACT   equation-driven geometry the CAD kernel reads itself: STEP, IGES,
          BREP. Everything in the tool works on these.
  MESH    triangles only: STL, OBJ, PLY, OFF, 3MF, glTF/GLB. Viewed, and
          estimated from their shape; features that need exact faces (holes,
          sheet metal) are approximate or not available.

A CAD system's own files (SolidWorks, CATIA, ...) are closed formats that
nothing free reads: save them as STEP from the CAD system.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

EXACT, MESH = "exact", "mesh"


@dataclass(frozen=True)
class Format:
    name: str
    extensions: tuple
    kind: str


FORMATS = (
    Format("STEP", (".step", ".stp"), EXACT),
    Format("IGES", (".iges", ".igs"), EXACT),
    Format("OpenCascade BREP", (".brep", ".brp"), EXACT),
    Format("STL", (".stl",), MESH),
    Format("Wavefront OBJ", (".obj",), MESH),
    Format("PLY", (".ply",), MESH),
    Format("OFF", (".off",), MESH),
    Format("3MF", (".3mf",), MESH),
    Format("glTF", (".gltf", ".glb"), MESH),
)

_BY_EXT = {ext: f for f in FORMATS for ext in f.extensions}


def format_of(path) -> Format | None:
    """The Format for `path`'s extension (any case), or None."""
    return _BY_EXT.get(Path(str(path).lower()).suffix)


def kind_of(path) -> str | None:
    f = format_of(path)
    return f.kind if f else None


def is_supported(path) -> bool:
    return format_of(path) is not None


def all_extensions(kinds=(EXACT, MESH)) -> list[str]:
    return [e for f in FORMATS if f.kind in kinds for e in f.extensions]


def dialog_filter(kinds=(EXACT, MESH)) -> str:
    """A Qt file-dialog filter: all supported files first, then by kind,
    then each format, then everything."""
    def pats(exts):
        out = []
        for e in exts:
            out += [f"*{e}", f"*{e.upper()}"]
        return " ".join(out)

    parts = [f"3D models ({pats(all_extensions(kinds))})"]
    label = {EXACT: "Exact CAD (STEP, IGES, BREP)",
             MESH: "Meshes (STL, OBJ, PLY, OFF, 3MF, glTF)"}
    for k in (EXACT, MESH):
        if k in kinds:
            parts.append(f"{label[k]} ({pats(all_extensions((k,)))})")
    for f in FORMATS:
        if f.kind in kinds:
            parts.append(f"{f.name} ({pats(f.extensions)})")
    parts.append("All files (*)")
    return ";;".join(parts)
