"""Mesh files, read with numpy: STL, OBJ, PLY, OFF, 3MF, glTF/GLB.

Every reader returns triangles in the file's own units and the unit the
file declares, if it declares one (3MF and glTF do; STL, OBJ, PLY and OFF
do not). `read_mesh` welds the vertices (STL repeats every corner per
triangle), drops degenerate triangles and converts to millimetres.

No CAD kernel is needed here.
"""
from __future__ import annotations

import base64
import json
import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

#: Millimetres per unit.
UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8, "um": 0.001}
UNIT_NAMES = {"mm": "millimetres", "cm": "centimetres", "m": "metres", "in": "inches",
              "ft": "feet", "um": "microns"}
DEFAULT_UNITS = "mm"


class MeshReadError(RuntimeError):
    """The file is not a mesh this module can read."""


@dataclass
class Mesh:
    points: np.ndarray            # (n, 3) float, mm
    triangles: np.ndarray         # (m, 3) int64
    units: str = DEFAULT_UNITS    # the unit the file's numbers were read as
    units_declared: bool = False  # True when the file itself said so
    notes: list = field(default_factory=list)

    @property
    def extents_mm(self) -> np.ndarray:
        if not len(self.points):
            return np.zeros(3)
        return self.points.max(axis=0) - self.points.min(axis=0)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def read_raw(path) -> tuple[np.ndarray, np.ndarray, str | None]:
    """(points, triangles, declared unit or None), in the file's units,
    before welding. Triangles may be None for a triangle soup (STL): then
    points is (3m, 3), three per triangle."""
    path = Path(path)
    ext = path.suffix.lower()
    if not path.exists():
        raise MeshReadError(f"File not found: {path}")
    readers = {".stl": _read_stl, ".obj": _read_obj, ".ply": _read_ply, ".off": _read_off,
               ".3mf": _read_3mf, ".gltf": _read_gltf, ".glb": _read_gltf}
    if ext not in readers:
        raise MeshReadError(f"Not a mesh file this tool reads: {path.name}")
    try:
        return readers[ext](path)
    except MeshReadError:
        raise
    except Exception as exc:  # noqa: BLE001 -- a malformed file, said plainly
        raise MeshReadError(f"Could not read {path.name}: {type(exc).__name__}: {exc}") from exc


def read_mesh(path, units: str | None = None) -> Mesh:
    """The mesh in `path`, welded, in mm.

    `units` is how to read the numbers. None takes the unit the file
    declares, else DEFAULT_UNITS (noted as assumed). Given, it overrides
    even a declared unit (for a file that declares the wrong one).
    """
    pts, tris, declared = read_raw(path)
    notes = []
    if units is None:
        units = declared or DEFAULT_UNITS
        if declared is None:
            notes.append(f"{Path(path).suffix.upper()[1:]} files carry no units: "
                         f"read as {UNIT_NAMES[units]}.")
    if units not in UNITS:
        raise MeshReadError(f"Unknown units {units!r}: one of {', '.join(UNITS)}")
    pts, tris = weld(pts, tris)
    if not len(tris):
        raise MeshReadError(f"{Path(path).name} has no triangles.")
    return Mesh(points=pts * UNITS[units], triangles=tris, units=units,
                units_declared=declared is not None and units == declared, notes=notes)


def guess_units(extents) -> str:
    """A guess at the units of a unitless mesh from its size: a machined
    part is rarely under 5 mm or over 60 in. Only a default for the
    question asked; ambiguous sizes give DEFAULT_UNITS."""
    big = float(np.max(extents)) if len(extents) else 0.0
    if 0.0 < big < 5.0:
        return "in"
    return DEFAULT_UNITS


def weld(points: np.ndarray, triangles: np.ndarray | None):
    """Merge coincident vertices and drop degenerate triangles."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if triangles is None:
        tris = np.arange(len(pts), dtype=np.int64).reshape(-1, 3)
    else:
        tris = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if not len(pts) or not len(tris):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    finite = np.isfinite(pts).all(axis=1)
    tris = tris[((tris >= 0) & (tris < len(pts))).all(axis=1)]
    tris = tris[finite[tris].all(axis=1)]
    span = float(np.ptp(pts[finite], axis=0).max()) if finite.any() else 0.0
    tol = max(span * 1e-9, 1e-12)
    q = np.round(np.where(finite[:, None], pts, 0.0) / tol).astype(np.int64)
    _u, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    tris = inverse[tris]
    pts = pts[first]
    ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    tris = tris[ok]
    used = np.unique(tris)
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return pts[used], remap[tris]


def _fan(polys) -> np.ndarray:
    """Triangles from polygons (lists of indices), as fans."""
    out = []
    for p in polys:
        for k in range(1, len(p) - 1):
            out.append((p[0], p[k], p[k + 1]))
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


# ---------------------------------------------------------------------------
# STL
# ---------------------------------------------------------------------------

_STL_DTYPE = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])


def _read_stl(path: Path):
    data = path.read_bytes()
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=_STL_DTYPE, count=n, offset=84)
            return rec["v"].reshape(-1, 3).astype(np.float64), None, None
    head = data[:512].lstrip().lower()
    if head.startswith(b"solid"):
        nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data)
        if not nums:
            raise MeshReadError(f"{path.name}: an ASCII STL with no vertices")
        pts = np.array(nums, dtype=np.float64)
        if len(pts) % 3:
            raise MeshReadError(f"{path.name}: facets without three vertices")
        return pts, None, None
    raise MeshReadError(f"{path.name} is not a binary or ASCII STL")


# ---------------------------------------------------------------------------
# OBJ, OFF
# ---------------------------------------------------------------------------

def _read_obj(path: Path):
    verts, polys = [], []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    # 1-based; negative counts back from the latest vertex.
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                polys.append(idx)
    if not verts:
        raise MeshReadError(f"{path.name}: no vertices")
    return np.array(verts, dtype=np.float64), _fan(polys), None


def _read_off(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [l.split("#")[0].strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    if not lines or not lines[0].upper().endswith("OFF"):
        raise MeshReadError(f"{path.name} is not an OFF file")
    head = lines[0][:-3].split() if len(lines[0]) > 3 else []
    rest = lines[1:]
    if len(head) < 2:
        head, rest = rest[0].split(), rest[1:]
    nv, nf = int(head[0]), int(head[1])
    verts = np.array([r.split()[:3] for r in rest[:nv]], dtype=np.float64)
    polys = []
    for r in rest[nv:nv + nf]:
        t = r.split()
        k = int(t[0])
        polys.append([int(x) for x in t[1:1 + k]])
    return verts, _fan(polys), None


# ---------------------------------------------------------------------------
# PLY
# ---------------------------------------------------------------------------

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2",
              "int16": "i2", "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4",
              "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
              "double": "f8", "float64": "f8"}


def _read_ply(path: Path):
    data = path.read_bytes()
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise MeshReadError(f"{path.name} is not a PLY file")
    body_at = data.index(b"\n", end) + 1
    header = data[:end].decode("ascii", errors="replace").splitlines()
    fmt, elements = None, []
    for line in header:
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            elements.append((t[1], int(t[2]), []))
        elif t[0] == "property" and elements:
            if t[1] == "list":
                elements[-1][2].append(("list", _PLY_TYPES[t[2]], _PLY_TYPES[t[3]], t[4]))
            else:
                elements[-1][2].append(("scalar", _PLY_TYPES[t[1]], t[2]))
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise MeshReadError(f"{path.name}: unknown PLY format {fmt!r}")
    verts = faces = None
    if fmt == "ascii":
        tokens = data[body_at:].split()
        pos = 0
        for name, count, props in elements:
            if all(p[0] == "scalar" for p in props):
                block = np.array(tokens[pos:pos + count * len(props)], dtype=np.float64)
                block = block.reshape(count, len(props))
                pos += count * len(props)
                if name == "vertex":
                    cols = [p[2] for p in props]
                    verts = block[:, [cols.index("x"), cols.index("y"), cols.index("z")]]
                continue
            rows = []
            for _r in range(count):
                row = None
                for p in props:
                    if p[0] == "list":
                        k = int(tokens[pos])
                        vals = [int(x) for x in tokens[pos + 1:pos + 1 + k]]
                        pos += 1 + k
                        if p[3] in ("vertex_indices", "vertex_index"):
                            row = vals
                    else:
                        pos += 1
                rows.append(row or [])
            if name == "face":
                faces = _fan(rows)
    else:
        bo = "<" if fmt == "binary_little_endian" else ">"
        pos = body_at
        for name, count, props in elements:
            if all(p[0] == "scalar" for p in props):
                dt = np.dtype([(p[2], bo + p[1]) for p in props])
                block = np.frombuffer(data, dtype=dt, count=count, offset=pos)
                pos += dt.itemsize * count
                if name == "vertex":
                    verts = np.column_stack([block["x"], block["y"], block["z"]]).astype(
                        np.float64)
                continue
            got, pos = _ply_binary_lists(data, pos, count, props, bo)
            if name == "face":
                faces = got
    if verts is None:
        raise MeshReadError(f"{path.name}: no vertex element")
    if faces is None:
        raise MeshReadError(f"{path.name}: no faces (a point cloud is not a part)")
    return verts, faces, None


def _ply_binary_lists(data, pos, count, props, bo):
    """Faces from a binary element with list properties. Fast when every
    face has the same corner count (the usual case: all triangles)."""
    def dt_for(k):
        fields = []
        for p in props:
            if p[0] == "list":
                fields += [(p[3] + "_n", bo + p[1]), (p[3], bo + p[2], (k,))]
            else:
                fields.append((p[2], bo + p[1]))
        return np.dtype(fields)

    lst = next(p for p in props if p[0] == "list")
    idx_name = lst[3]
    # The first face's corner count, assuming nothing comes before the list.
    if props[0][0] == "list" and count:
        k = int(np.frombuffer(data, dtype=bo + lst[1], count=1, offset=pos)[0])
        dt = dt_for(k)
        if pos + dt.itemsize * count <= len(data):
            block = np.frombuffer(data, dtype=dt, count=count, offset=pos)
            if (block[idx_name + "_n"] == k).all():
                corners = block[idx_name].astype(np.int64)
                tris = corners if k == 3 else _fan(corners.tolist())
                return tris, pos + dt.itemsize * count
    rows = []
    for _r in range(count):
        row = []
        for p in props:
            if p[0] == "list":
                cn = np.dtype(bo + p[1])
                k = int(np.frombuffer(data, dtype=cn, count=1, offset=pos)[0])
                pos += cn.itemsize
                it = np.dtype(bo + p[2])
                vals = np.frombuffer(data, dtype=it, count=k, offset=pos)
                pos += it.itemsize * k
                if p[3] == idx_name:
                    row = vals.astype(np.int64).tolist()
            else:
                pos += np.dtype(bo + p[1]).itemsize
        rows.append(row)
    return _fan(rows), pos


# ---------------------------------------------------------------------------
# 3MF
# ---------------------------------------------------------------------------

_3MF_UNITS = {"micron": "um", "millimeter": "mm", "centimeter": "cm", "inch": "in",
              "foot": "ft", "meter": "m"}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _3mf_matrix(text: str | None) -> np.ndarray:
    """A 3MF transform as a 4x4 acting on column vectors."""
    m = np.eye(4)
    if text:
        v = [float(x) for x in text.split()]
        if len(v) == 12:
            r = np.array(v).reshape(4, 3)          # rows: m00 m01 m02 / ... / m30 m31 m32
            m[:3, :3] = r[:3].T
            m[:3, 3] = r[3]
    return m


def _read_3mf(path: Path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        model_name = None
        if "_rels/.rels" in names:
            rels = ET.fromstring(z.read("_rels/.rels"))
            for r in rels:
                if r.get("Type", "").endswith("/3dmodel"):
                    model_name = r.get("Target", "").lstrip("/")
        if not model_name or model_name not in names:
            model_name = next((n for n in names if n.lower().endswith(".model")), None)
        if model_name is None:
            raise MeshReadError(f"{path.name}: no 3D model inside")
        root = ET.fromstring(z.read(model_name))
    unit = _3MF_UNITS.get(root.get("unit", "millimeter"), "mm")
    objects = {}
    for res in root:
        if _local(res.tag) != "resources":
            continue
        for obj in res:
            if _local(obj.tag) != "object":
                continue
            entry = {"mesh": None, "components": []}
            for child in obj:
                if _local(child.tag) == "mesh":
                    vs, ts = [], []
                    for part in child:
                        if _local(part.tag) == "vertices":
                            vs = [(v.get("x"), v.get("y"), v.get("z")) for v in part]
                        elif _local(part.tag) == "triangles":
                            ts = [(t.get("v1"), t.get("v2"), t.get("v3")) for t in part]
                    entry["mesh"] = (np.array(vs, dtype=np.float64).reshape(-1, 3),
                                     np.array(ts, dtype=np.int64).reshape(-1, 3))
                elif _local(child.tag) == "components":
                    for c in child:
                        entry["components"].append(
                            (c.get("objectid"), _3mf_matrix(c.get("transform"))))
            objects[obj.get("id")] = entry
    pts_all, tris_all = [], []

    def emit(oid, m, depth=0):
        if depth > 32 or oid not in objects:
            return
        entry = objects[oid]
        if entry["mesh"] is not None:
            v, t = entry["mesh"]
            vh = np.column_stack([v, np.ones(len(v))]) @ m.T
            tris_all.append(t + sum(len(p) for p in pts_all))
            pts_all.append(vh[:, :3])
        for cid, cm in entry["components"]:
            emit(cid, m @ cm, depth + 1)

    for build in root:
        if _local(build.tag) == "build":
            for item in build:
                emit(item.get("objectid"), _3mf_matrix(item.get("transform")))
    if not pts_all:
        raise MeshReadError(f"{path.name}: nothing in the build")
    return np.vstack(pts_all), np.vstack(tris_all), unit


# ---------------------------------------------------------------------------
# glTF / GLB
# ---------------------------------------------------------------------------

_GL_TYPES = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
_GL_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_gltf(path: Path):
    data = path.read_bytes()
    bin_chunk = None
    if data[:4] == b"glTF":
        pos, doc = 12, None
        while pos + 8 <= len(data):
            length, kind = struct.unpack_from("<II", data, pos)
            chunk = data[pos + 8:pos + 8 + length]
            if kind == 0x4E4F534A:
                doc = json.loads(chunk.decode("utf-8"))
            elif kind == 0x004E4942:
                bin_chunk = chunk
            pos += 8 + length
        if doc is None:
            raise MeshReadError(f"{path.name}: a GLB with no JSON")
    else:
        doc = json.loads(data.decode("utf-8"))
    used = set(doc.get("extensionsRequired", []))
    if used & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}:
        raise MeshReadError(f"{path.name} is compressed ({', '.join(sorted(used))}), "
                            f"which this tool does not read. Export it uncompressed.")

    buffers = []
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bin_chunk or b"")
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append((path.parent / uri).read_bytes())

    def accessor(i):
        a = doc["accessors"][i]
        width = _GL_WIDTH[a["type"]]
        dt = np.dtype("<" + _GL_TYPES[a["componentType"]])
        count = a["count"]
        if "bufferView" not in a:
            return np.zeros((count, width), dtype=dt)
        bv = doc["bufferViews"][a["bufferView"]]
        buf = buffers[bv["buffer"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * width
        if stride == dt.itemsize * width:
            return np.frombuffer(buf, dtype=dt, count=count * width,
                                 offset=start).reshape(count, width)
        rows = np.lib.stride_tricks.as_strided(
            np.frombuffer(buf, dtype=np.uint8, offset=start),
            shape=(count, dt.itemsize * width), strides=(stride, 1))
        return np.ascontiguousarray(rows).view(dt).reshape(count, width)

    def node_matrix(n):
        if "matrix" in n:
            return np.array(n["matrix"], dtype=float).reshape(4, 4).T   # column-major
        m = np.eye(4)
        if "scale" in n:
            m = np.diag([*n["scale"], 1.0]) @ m
        if "rotation" in n:
            x, y, z, w = n["rotation"]
            r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            rm = np.eye(4)
            rm[:3, :3] = r
            m = rm @ m
        if "translation" in n:
            t = np.eye(4)
            t[:3, 3] = n["translation"]
            m = t @ m
        return m

    pts_all, tris_all = [], []

    def emit_mesh(mi, m):
        for prim in doc["meshes"][mi].get("primitives", []):
            mode = prim.get("mode", 4)
            if mode not in (4, 5, 6) or "POSITION" not in prim.get("attributes", {}):
                continue
            v = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
            idx = (accessor(prim["indices"]).reshape(-1).astype(np.int64)
                   if "indices" in prim else np.arange(len(v), dtype=np.int64))
            if mode == 4:
                t = idx[:len(idx) // 3 * 3].reshape(-1, 3)
            elif mode == 5:                                     # strip
                k = np.arange(len(idx) - 2)
                t = np.column_stack([idx[k], idx[k + 1 + (k % 2)], idx[k + 2 - (k % 2)]])
            else:                                               # fan
                k = np.arange(1, len(idx) - 1)
                t = np.column_stack([np.full(len(k), idx[0]), idx[k], idx[k + 1]])
            vh = np.column_stack([v, np.ones(len(v))]) @ m.T
            tris_all.append(t + sum(len(p) for p in pts_all))
            pts_all.append(vh[:, :3])

    def walk(ni, parent, depth=0):
        if depth > 64:
            return
        n = doc["nodes"][ni]
        m = parent @ node_matrix(n)
        if "mesh" in n:
            emit_mesh(n["mesh"], m)
        for c in n.get("children", []):
            walk(c, m, depth + 1)

    scenes = doc.get("scenes")
    if scenes:
        for ni in scenes[doc.get("scene", 0)].get("nodes", []):
            walk(ni, np.eye(4))
    elif doc.get("nodes"):
        children = {c for n in doc["nodes"] for c in n.get("children", [])}
        for ni in range(len(doc["nodes"])):
            if ni not in children:
                walk(ni, np.eye(4))
    else:
        for mi in range(len(doc.get("meshes", []))):
            emit_mesh(mi, np.eye(4))
    if not pts_all:
        raise MeshReadError(f"{path.name}: no triangle meshes")
    # glTF is in metres by definition.
    return np.vstack(pts_all), np.vstack(tris_all), "m"
