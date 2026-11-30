"""The 3D file types the tool opens, by extension.

Three kinds:

  EXACT   equation-driven geometry the CAD kernel reads itself: STEP, IGES,
          BREP. Everything in the tool works on these.
  MESH    triangles only: STL, OBJ, PLY, OFF, 3MF, glTF/GLB. Viewed, and
          estimated from their shape; features that need exact faces (holes,
          sheet metal) are approximate or not available.
  NATIVE  a CAD system's own files (SolidWorks, CATIA, NX, Creo, Inventor,
          Solid Edge, Parasolid, ACIS, JT). Not readable here directly: they
          are translated to STEP first, by the CAD system itself or a
          converter set up in Settings (cadio/native.py), and then they are
          EXACT.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

EXACT, MESH, NATIVE = "exact", "mesh", "native"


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
    Format("SolidWorks", (".sldprt", ".sldasm"), NATIVE),
    Format("CATIA V5", (".catpart", ".catproduct"), NATIVE),
    Format("CATIA V4", (".model", ".exp"), NATIVE),
    Format("Siemens NX / Creo", (".prt",), NATIVE),
    Format("Inventor", (".ipt", ".iam"), NATIVE),
    Format("Solid Edge", (".par", ".psm", ".asm"), NATIVE),
    Format("Parasolid", (".x_t", ".x_b", ".xmt_txt", ".xmt_bin"), NATIVE),
    Format("ACIS", (".sat", ".sab"), NATIVE),
    Format("JT", (".jt",), NATIVE),
)

_BY_EXT = {ext: f for f in FORMATS for ext in f.extensions}


def format_of(path) -> Format | None:
    """The Format for `path`'s extension (any case), or None."""
    name = str(path).lower()
    # .prt.1, .prt.12: Creo keeps numbered versions.
    stem = Path(name)
    while stem.suffix[1:].isdigit() and stem.suffix:
        stem = stem.with_suffix("")
    return _BY_EXT.get(stem.suffix)


def kind_of(path) -> str | None:
    f = format_of(path)
    return f.kind if f else None


def is_supported(path) -> bool:
    return format_of(path) is not None


def all_extensions(kinds=(EXACT, MESH, NATIVE)) -> list[str]:
    return [e for f in FORMATS if f.kind in kinds for e in f.extensions]


def dialog_filter(kinds=(EXACT, MESH, NATIVE)) -> str:
    """A Qt file-dialog filter: all supported files first, then by kind,
    then each format, then everything."""
    def pats(exts):
        out = []
        for e in exts:
            out += [f"*{e}", f"*{e.upper()}"]
        return " ".join(out)

    parts = [f"3D models ({pats(all_extensions(kinds))})"]
    label = {EXACT: "Exact CAD (STEP, IGES, BREP)",
             MESH: "Meshes (STL, OBJ, PLY, OFF, 3MF, glTF)",
             NATIVE: "Native CAD (translated to STEP)"}
    for k in (EXACT, MESH, NATIVE):
        if k in kinds:
            parts.append(f"{label[k]} ({pats(all_extensions((k,)))})")
    for f in FORMATS:
        if f.kind in kinds:
            parts.append(f"{f.name} ({pats(f.extensions)})")
    parts.append("All files (*)")
    return ";;".join(parts)
