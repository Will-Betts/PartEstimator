"""Opening any 3D file (partestimator.cadio) and writing STEP.

The mesh readers need only numpy and run everywhere: every format is
written here by hand (STL ascii and binary, OBJ, PLY ascii/binary, OFF,
3MF, glTF, GLB) so each reader is checked against known triangles. The
exact formats, the STEP writer, the mesh analysis and the command line
need the CAD kernel.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import shutil
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from partestimator import cadio
from partestimator.cadio import meshfiles

try:
    import OCP  # noqa: F401
    import scipy  # noqa: F401

    HAVE_OCP = True
except Exception:  # noqa: BLE001
    HAVE_OCP = False

MM = 25.4


def box_tris(lx=4.0, ly=2.0, lz=1.0):
    """A closed, outward-facing box: 8 points, 12 triangles."""
    p = np.array([[x, y, z] for z in (0, lz) for y in (0, ly) for x in (0, lx)], dtype=float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    t = []
    for a, b, c, d in quads:
        t += [(a, b, c), (a, c, d)]
    return p, np.array(t)


def write_stl_binary(path, p, t):
    with open(path, "wb") as fh:
        fh.write(b"solid but binary".ljust(80, b" "))       # a header that starts 'solid'
        fh.write(struct.pack("<I", len(t)))
        for tri in t:
            fh.write(struct.pack("<3f", 0, 0, 0))
            for i in tri:
                fh.write(struct.pack("<3f", *p[i]))
            fh.write(b"\0\0")


def write_stl_ascii(path, p, t):
    lines = ["solid box"]
    for tri in t:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += [f"      vertex {p[i][0]:.6e} {p[i][1]:.6e} {p[i][2]:.6e}" for i in tri]
        lines += ["    endloop", "  endfacet"]
    Path(path).write_text("\n".join(lines + ["endsolid box"]) + "\n", encoding="ascii")


def write_obj(path, p, t):
    """Quads where the box has them, with v/vt/vn tokens and a negative index."""
    lines = ["# box", "o box"] + [f"v {x} {y} {z} 1.0" for x, y, z in p] + ["vt 0 0", "vn 0 0 1"]
    for k in range(0, len(t), 2):
        a, b, c = t[k]
        d = t[k + 1][2]
        lines.append(f"f {a + 1}/1/1 {b + 1}/1/1 {c + 1}//1 {d - len(p)}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_off(path, p, t):
    lines = ["OFF", f"{len(p)} {len(t)} 0"] + [f"{x} {y} {z}" for x, y, z in p]
    lines += [f"3 {a} {b} {c}" for a, b, c in t]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_ply(path, p, t, fmt="ascii", quads=False, color=False):
    faces = ([list(t[k]) + [t[k + 1][2]] for k in range(0, len(t), 2)] if quads
             else [list(x) for x in t])
    head = ["ply", f"format {fmt} 1.0", "comment test", f"element vertex {len(p)}",
            "property float x", "property float y", "property float z",
            "property uchar red",
            f"element face {len(faces)}", "property list uchar int vertex_indices"]
    if color:
        head.append("property uchar flag")
    head.append("end_header")
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("ascii"))
        if fmt == "ascii":
            for x, y, z in p:
                fh.write(f"{x} {y} {z} 7\n".encode())
            for f in faces:
                fh.write((f"{len(f)} " + " ".join(map(str, f)) + (" 1" if color else "")
                          + "\n").encode())
            return
        bo = "<" if fmt == "binary_little_endian" else ">"
        for x, y, z in p:
            fh.write(struct.pack(bo + "3fB", x, y, z, 7))
        for f in faces:
            fh.write(struct.pack(bo + "B" + "i" * len(f), len(f), *f))
            if color:
                fh.write(b"\1")


def write_3mf(path, p, t, unit="inch", split=True):
    """The box as two objects joined by a component object, moved by +10 in X."""
    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"

    def mesh_xml(tris):
        vs = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in p)
        ts = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in tris)
        return f"<mesh><vertices>{vs}</vertices><triangles>{ts}</triangles></mesh>"

    half = len(t) // 2
    objs = (f'<object id="1" type="model">{mesh_xml(t[:half])}</object>'
            f'<object id="2" type="model">{mesh_xml(t[half:])}</object>'
            f'<object id="3" type="model"><components><component objectid="1"/>'
            f'<component objectid="2"/></components></object>')
    model = (f'<?xml version="1.0"?><model unit="{unit}" xmlns="{ns}"><resources>{objs}'
             f'</resources><build><item objectid="3" transform="1 0 0 0 1 0 0 0 1 10 0 0"/>'
             f'</build></model>')
    rels = ('<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/'
            'package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="r0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
            '</Relationships>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


def gltf_doc(p, t, mode=4, translate=(0.0, 0.0, 0.0), extra=None):
    pos = np.asarray(p, dtype="<f4").tobytes()
    idx = np.asarray(t, dtype="<u2").reshape(-1).tobytes()
    blob = pos + idx
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"children": [1], "translation": list(translate)},
                  {"mesh": 0, "scale": [1.0, 1.0, 1.0], "rotation": [0, 0, 0, 1]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1,
                                    "mode": mode}]}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                        {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(p),
                       "type": "VEC3"},
                      {"bufferView": 1, "componentType": 5123,
                       "count": int(np.asarray(t).size), "type": "SCALAR"}],
    }
    doc.update(extra or {})
    return doc, blob


def write_gltf(path, p, t, **kw):
    doc, blob = gltf_doc(p, t, **kw)
    doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + \
        base64.b64encode(blob).decode()
    Path(path).write_text(json.dumps(doc), encoding="utf-8")


def write_glb(path, p, t, **kw):
    doc, blob = gltf_doc(p, t, **kw)
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob),
                                                                       0x004E4942) + blob
    with open(path, "wb") as fh:
        fh.write(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)


class Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class TestFormats(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(cadio.kind_of("a.STEP"), cadio.EXACT)
        self.assertEqual(cadio.kind_of("a.igs"), cadio.EXACT)
        self.assertEqual(cadio.kind_of("x/a.Stl"), cadio.MESH)
        self.assertEqual(cadio.kind_of("a.glb"), cadio.MESH)
        self.assertEqual(cadio.kind_of("a.SLDPRT"), cadio.NATIVE)
        self.assertEqual(cadio.kind_of("a.CATPart"), cadio.NATIVE)
        self.assertEqual(cadio.kind_of("a.model"), cadio.NATIVE)
        self.assertEqual(cadio.kind_of("a.prt.12"), cadio.NATIVE)      # Creo versions
        self.assertIsNone(cadio.kind_of("a.txt"))
        self.assertFalse(cadio.is_supported("a.docx"))
        self.assertIn(".x_t", cadio.all_extensions((cadio.NATIVE,)))

    def test_dialog_filter(self):
        f = cadio.dialog_filter()
        self.assertTrue(f.startswith("3D models ("))
        self.assertIn("*.stl", f)
        self.assertIn("*.SLDPRT", f)
        self.assertTrue(f.endswith("All files (*)"))
        exact = cadio.dialog_filter((cadio.EXACT, cadio.NATIVE))
        self.assertNotIn("*.stl", exact)
        self.assertIn("Native CAD", exact)


class TestMeshReaders(Tmp):
    def check(self, path, units=None, shift=(0.0, 0.0, 0.0), scale=1.0, tris=12):
        m = meshfiles.read_mesh(path, units)
        p, _t = box_tris()
        self.assertEqual(len(m.points), 8)
        self.assertEqual(len(m.triangles), tris)
        np.testing.assert_allclose(m.points.min(axis=0), np.array(shift) * scale, atol=1e-4)
        np.testing.assert_allclose(m.extents_mm, np.ptp(p, axis=0) * scale, rtol=1e-5)
        return m

    def test_stl(self):
        p, t = box_tris()
        write_stl_binary(self.tmp / "b.stl", p, t)
        m = self.check(self.tmp / "b.stl")
        self.assertFalse(m.units_declared)
        self.assertIn("carry no units", m.notes[0])
        write_stl_ascii(self.tmp / "a.stl", p, t)
        self.check(self.tmp / "a.stl", units="in", scale=MM)

    def test_obj_off_ply(self):
        p, t = box_tris()
        write_obj(self.tmp / "b.obj", p, t)
        self.check(self.tmp / "b.obj")
        write_off(self.tmp / "b.off", p, t)
        self.check(self.tmp / "b.off")
        for fmt in ("ascii", "binary_little_endian", "binary_big_endian"):
            for quads in (False, True):
                for color in (False, True):
                    with self.subTest(fmt=fmt, quads=quads, color=color):
                        f = self.tmp / f"b_{fmt}_{quads}_{color}.ply"
                        write_ply(f, p, t, fmt, quads, color)
                        self.check(f)

    def test_ply_mixed_polygons_take_the_slow_path(self):
        p, t = box_tris()
        f = self.tmp / "mixed.ply"
        # Quads and triangles mixed: the corner counts differ, so no fixed layout.
        faces = [list(t[0]) + [t[1][2]]] + [list(x) for x in t[2:]]
        head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(p)}",
                "property double x", "property double y", "property double z",
                f"element face {len(faces)}", "property list uchar uint vertex_indices",
                "end_header"]
        with open(f, "wb") as fh:
            fh.write(("\n".join(head) + "\n").encode())
            for v in p:
                fh.write(struct.pack("<3d", *v))
            for face in faces:
                fh.write(struct.pack("<B" + "I" * len(face), len(face), *face))
        self.check(f)

    def test_3mf(self):
        p, t = box_tris()
        write_3mf(self.tmp / "b.3mf", p, t, unit="inch")
        m = self.check(self.tmp / "b.3mf", shift=(10, 0, 0), scale=MM)
        self.assertTrue(m.units_declared)
        self.assertEqual(m.notes, [])
        write_3mf(self.tmp / "c.3mf", p, t, unit="millimeter")
        self.check(self.tmp / "c.3mf", shift=(10, 0, 0))
        # Declared units can be overridden.
        self.check(self.tmp / "b.3mf", units="mm", shift=(10, 0, 0))

    def test_gltf_and_glb(self):
        p, t = box_tris()
        write_gltf(self.tmp / "b.gltf", p, t, translate=(1.0, 0.0, 0.0))
        self.check(self.tmp / "b.gltf", shift=(1, 0, 0), scale=1000.0)    # metres
        write_glb(self.tmp / "b.glb", p, t)
        self.check(self.tmp / "b.glb", scale=1000.0)
        # An external .bin buffer, and a node matrix in place of TRS.
        doc, blob = gltf_doc(p, t)
        (self.tmp / "b.bin").write_bytes(blob)
        doc["buffers"][0]["uri"] = "b.bin"
        doc["nodes"][0] = {"children": [1], "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
                                                       0, 2, 0, 1]}
        (self.tmp / "e.gltf").write_text(json.dumps(doc), encoding="utf-8")
        self.check(self.tmp / "e.gltf", units="mm", shift=(0, 2, 0))

    def test_gltf_strips_fans_and_no_scene(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
        strip = np.array([0, 1, 2, 3])
        write_gltf(self.tmp / "s.gltf", p, strip, mode=5)
        m = meshfiles.read_mesh(self.tmp / "s.gltf", "mm")
        self.assertEqual(len(m.triangles), 2)
        write_gltf(self.tmp / "f.gltf", p, np.array([0, 1, 3, 2]), mode=6)
        self.assertEqual(len(meshfiles.read_mesh(self.tmp / "f.gltf", "mm").triangles), 2)
        doc, blob = gltf_doc(p, np.array([[0, 1, 2], [1, 3, 2]]))
        doc["buffers"][0]["uri"] = "data:x;base64," + base64.b64encode(blob).decode()
        del doc["scenes"], doc["scene"]
        (self.tmp / "n.gltf").write_text(json.dumps(doc), encoding="utf-8")
        self.assertEqual(len(meshfiles.read_mesh(self.tmp / "n.gltf").triangles), 2)
        del doc["nodes"]
        (self.tmp / "m.gltf").write_text(json.dumps(doc), encoding="utf-8")
        self.assertEqual(len(meshfiles.read_mesh(self.tmp / "m.gltf").triangles), 2)

    def test_refusals(self):
        p, t = box_tris()
        bad = {
            "x.stl": b"not an stl at all",
            "e.stl": b"solid empty\nendsolid empty\n",
            "x.ply": b"nope",
            "x.off": b"COFF?\n",
            "x.3mf": b"not a zip",
        }
        for name, data in bad.items():
            (self.tmp / name).write_bytes(data)
            with self.subTest(name=name), self.assertRaises(meshfiles.MeshReadError):
                meshfiles.read_mesh(self.tmp / name)
        with self.assertRaisesRegex(meshfiles.MeshReadError, "not found"):
            meshfiles.read_mesh(self.tmp / "missing.stl")
        (self.tmp / "x.step").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "Not a mesh"):
            meshfiles.read_raw(self.tmp / "x.step")
        write_gltf(self.tmp / "d.gltf", p, t, extra={
            "extensionsRequired": ["KHR_draco_mesh_compression"]})
        with self.assertRaisesRegex(meshfiles.MeshReadError, "compressed"):
            meshfiles.read_mesh(self.tmp / "d.gltf")
        write_stl_binary(self.tmp / "b.stl", p, t)
        with self.assertRaisesRegex(meshfiles.MeshReadError, "Unknown units"):
            meshfiles.read_mesh(self.tmp / "b.stl", "furlong")
        # A point cloud, and a PLY without vertices.
        (self.tmp / "pc.ply").write_bytes(b"ply\nformat ascii 1.0\nelement vertex 1\n"
                                          b"property float x\nproperty float y\n"
                                          b"property float z\nend_header\n0 0 0\n")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "point cloud"):
            meshfiles.read_mesh(self.tmp / "pc.ply")
        (self.tmp / "nv.ply").write_bytes(b"ply\nformat ascii 1.0\nend_header\n")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "no vertex"):
            meshfiles.read_mesh(self.tmp / "nv.ply")
        (self.tmp / "u.ply").write_bytes(b"ply\nformat utf9 1.0\nend_header\n")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "unknown PLY"):
            meshfiles.read_mesh(self.tmp / "u.ply")
        (self.tmp / "o.obj").write_text("# nothing\n", encoding="utf-8")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "no vertices"):
            meshfiles.read_mesh(self.tmp / "o.obj")
        (self.tmp / "t.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 0 0\nf 1 2 3\n",
                                        encoding="utf-8")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "no triangles"):
            meshfiles.read_mesh(self.tmp / "t.obj")          # welded: degenerate
        (self.tmp / "s.stl").write_bytes(b"solid x\nvertex 0 0 0\nvertex 1 0 0\n")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "three"):
            meshfiles.read_mesh(self.tmp / "s.stl")

    def test_3mf_and_gltf_refusals(self):
        with zipfile.ZipFile(self.tmp / "e.3mf", "w") as z:
            z.writestr("readme.txt", "x")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "no 3D model"):
            meshfiles.read_mesh(self.tmp / "e.3mf")
        with zipfile.ZipFile(self.tmp / "n.3mf", "w") as z:
            z.writestr("3D/3dmodel.model", '<model xmlns="x"><resources/><build/></model>')
        with self.assertRaisesRegex(meshfiles.MeshReadError, "nothing in the build"):
            meshfiles.read_mesh(self.tmp / "n.3mf")
        (self.tmp / "n.glb").write_bytes(b"glTF" + struct.pack("<II", 2, 12))
        with self.assertRaisesRegex(meshfiles.MeshReadError, "no JSON"):
            meshfiles.read_mesh(self.tmp / "n.glb")
        (self.tmp / "p.gltf").write_text(json.dumps({"meshes": [{"primitives": [
            {"mode": 0, "attributes": {}}]}]}), encoding="utf-8")
        with self.assertRaisesRegex(meshfiles.MeshReadError, "no triangle meshes"):
            meshfiles.read_mesh(self.tmp / "p.gltf")

    def test_weld_and_guess(self):
        p, t = box_tris()
        soup = p[t].reshape(-1, 3)
        soup = np.vstack([soup, [[np.nan, 0, 0], [0, 0, 0], [1, 1, 1]]])
        pts, tris = meshfiles.weld(soup, None)
        self.assertEqual((len(pts), len(tris)), (8, 12))
        pts, tris = meshfiles.weld(np.zeros((0, 3)), None)
        self.assertEqual(len(tris), 0)
        self.assertEqual(meshfiles.guess_units([4.0, 2.0, 0.5]), "in")
        self.assertEqual(meshfiles.guess_units([100.0, 50.0, 10.0]), "mm")
        self.assertEqual(meshfiles.guess_units([]), "mm")


class TestMassProperties(unittest.TestCase):
    @unittest.skipUnless(HAVE_OCP, "needs scipy")
    def test_box(self):
        from partestimator.machining.geometry.mesh_analysis import mass_properties

        p, t = box_tris(4.0, 2.0, 1.0)
        props, health = mass_properties(p + 5.0, t)
        self.assertAlmostEqual(props.volume_mm3, 8.0)
        self.assertAlmostEqual(props.surface_area_mm2, 28.0)
        np.testing.assert_allclose(props.centroid_mm, [7.0, 6.0, 5.5])
        # A box's inertia about its centre: V/12 (b^2 + c^2) etc.
        want = np.diag([8 / 12 * (4 + 1), 8 / 12 * (16 + 1), 8 / 12 * (16 + 4)])
        np.testing.assert_allclose(props.inertia_tensor_about_centroid, want, atol=1e-9)
        self.assertTrue(health["watertight"])
        self.assertFalse(health["flipped"])
        # Inside out: the volume is still positive, and the flip is reported.
        props, health = mass_properties(p, t[:, ::-1])
        self.assertAlmostEqual(props.volume_mm3, 8.0)
        self.assertTrue(health["flipped"])
        # Open: one triangle missing.
        props, health = mass_properties(p, t[1:])
        self.assertFalse(health["watertight"])
        self.assertEqual(health["open_edges"], 3)


@unittest.skipUnless(HAVE_OCP, "needs the CAD kernel")
class TestExactAndStep(Tmp):
    @classmethod
    def setUpClass(cls):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        cls.box = BRepPrimAPI_MakeBox(100.0, 50.0, 10.0).Shape()

    def write_exact(self):
        from OCP.BRepTools import BRepTools
        from OCP.IGESControl import IGESControl_Writer
        from partestimator.cadio import exact

        w = IGESControl_Writer("MM", 0)
        w.AddShape(self.box)
        w.ComputeModel()
        with contextlib.redirect_stdout(io.StringIO()):
            w.Write(str(self.tmp / "b.igs"))
        BRepTools.Write_s(self.box, str(self.tmp / "b.brep"))
        exact.write_shape_step(self.box, self.tmp / "b.step")

    def test_exact_formats(self):
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        self.write_exact()
        for name in ("b.igs", "b.brep", "b.step"):
            with self.subTest(name=name):
                m = cadio.load(self.tmp / name)
                self.assertEqual(m.kind, cadio.EXACT)
                self.assertFalse(m.is_mesh)
                g = GProp_GProps()
                BRepGProp.VolumeProperties_s(cadio.load_shape(self.tmp / name), g)
                self.assertAlmostEqual(g.Mass(), 50000.0, delta=1.0)

    def test_mesh_to_step_and_back(self):
        p, t = box_tris(100.0, 50.0, 10.0)
        write_stl_binary(self.tmp / "b.stl", p, t)
        info = cadio.export_step(self.tmp / "b.stl", self.tmp / "out" / "b.step")
        self.assertEqual((info["kind"], info["triangles"]), (cadio.MESH, 12))
        self.assertIn("tessellated", info["notes"][-1])
        m = cadio.load(self.tmp / "out" / "b.step")
        self.assertTrue(m.is_mesh)
        self.assertEqual(len(m.mesh.triangles), 12)
        self.assertIn("only triangles", m.notes[0])
        np.testing.assert_allclose(m.mesh.extents_mm, [100, 50, 10], atol=1e-6)
        with self.assertRaisesRegex(cadio.NotExactError, "exact geometry"):
            cadio.load_shape(self.tmp / "out" / "b.step")
        with self.assertRaisesRegex(cadio.NotExactError, "is a mesh"):
            cadio.load_shape(self.tmp / "b.stl")
        # Faceted: a real solid.
        info = cadio.export_step(self.tmp / "b.stl", self.tmp / "f.step", faceted=True)
        self.assertIn("faceted", info["notes"][-1])
        self.assertEqual(cadio.load(self.tmp / "f.step").kind, cadio.EXACT)
        # The STEP writer's settings are put back afterwards.
        from OCP.Interface import Interface_Static

        self.assertNotEqual(Interface_Static.CVal_s("write.step.schema"), "AP242DIS")

    def test_exact_to_step_and_limits(self):
        from partestimator.cadio import exact

        self.write_exact()
        info = cadio.export_step(self.tmp / "b.igs", self.tmp / "i.step")
        self.assertEqual((info["kind"], info["notes"]), (cadio.EXACT, []))
        self.assertEqual(cadio.load(self.tmp / "i.step").kind, cadio.EXACT)
        with mock.patch.object(exact, "MAX_FACETED_TRIANGLES", 5):
            p, t = box_tris()
            write_stl_binary(self.tmp / "b.stl", p, t)
            with self.assertRaisesRegex(cadio.CadLoadError, "too many"):
                cadio.export_step(self.tmp / "b.stl", self.tmp / "x.step", faceted=True)

    def test_loose_faces_are_stitched(self):
        from OCP.BRep import BRep_Builder
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS_Compound
        from partestimator.cadio import exact

        def faces_of(*shapes, drop=0):
            comp, b = TopoDS_Compound(), BRep_Builder()
            b.MakeCompound(comp)
            for s in shapes:
                ex = TopExp_Explorer(s, TopAbs_FACE)
                k = 0
                while ex.More():
                    if k >= drop:
                        b.Add(comp, ex.Current())
                    k += 1
                    ex.Next()
            return comp

        def solids(shape):
            ex, n = TopExp_Explorer(shape, TopAbs_SOLID), 0
            while ex.More():
                n += 1
                ex.Next()
            return n

        a = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
        b = BRepPrimAPI_MakeBox(gp_Pnt(50.0, 0.0, 0.0), 10.0, 10.0, 10.0).Shape()
        self.assertEqual(solids(exact.solidify(faces_of(a))), 1)
        self.assertEqual(solids(exact.solidify(faces_of(a, b))), 2)
        self.assertEqual(solids(exact.solidify(faces_of(a, drop=1))), 0)    # open: as sewn
        self.assertIs(exact.solidify(a), a)

    def test_writer_failures(self):
        from OCP.IFSelect import IFSelect_RetFail
        from partestimator.cadio import exact

        p, t = box_tris()
        w = mock.Mock(Transfer=mock.Mock(return_value=IFSelect_RetFail))
        with mock.patch("OCP.STEPControl.STEPControl_Writer", return_value=w):
            with self.assertRaisesRegex(exact.ExactReadError, "could not be translated"):
                exact.write_shape_step(self.box, self.tmp / "x.step")
            with self.assertRaisesRegex(exact.ExactReadError, "could not be translated"):
                exact.write_mesh_step(p, t, self.tmp / "x.step")
            from OCP.IFSelect import IFSelect_RetDone

            w.Transfer.return_value = IFSelect_RetDone
            w.Write.return_value = IFSelect_RetFail
            with self.assertRaisesRegex(exact.ExactReadError, "Could not write"):
                exact.write_shape_step(self.box, self.tmp / "x.step")
            with self.assertRaisesRegex(exact.ExactReadError, "Could not write"):
                exact.write_mesh_step(p, t, self.tmp / "x.step")

    def test_refusals(self):
        from partestimator.cadio import exact

        with self.assertRaisesRegex(cadio.CadLoadError, "not found"):
            cadio.load(self.tmp / "none.step")
        (self.tmp / "a.txt").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(cadio.CadLoadError, "not a file type"):
            cadio.load(self.tmp / "a.txt")
        for name in ("j.step", "j.igs", "j.brep"):
            (self.tmp / name).write_text("junk", encoding="utf-8")
            with self.subTest(name=name), self.assertRaises(cadio.CadLoadError):
                cadio.load(self.tmp / name)
        (self.tmp / "p.sldprt").write_bytes(b"\0")
        with self.assertRaisesRegex(cadio.CadLoadError, "SolidWorks"):
            cadio.load(self.tmp / "p.sldprt")
        (self.tmp / "e.stl").write_bytes(b"junk")
        with self.assertRaises(cadio.CadLoadError):
            cadio.load(self.tmp / "e.stl")
        with self.assertRaisesRegex(exact.ExactReadError, "not found"):
            exact.read_shape(self.tmp / "none.igs")
        with self.assertRaisesRegex(exact.ExactReadError, "Not an exact"):
            exact.read_shape(self.tmp / "a.txt")
        from OCP.TopoDS import TopoDS_Compound

        self.assertFalse(exact.mesh_only(TopoDS_Compound()))
        pts, tris = exact.triangles_of(TopoDS_Compound())
        self.assertEqual(len(tris), 0)


@unittest.skipUnless(HAVE_OCP, "needs the CAD kernel")
class TestMeshAnalysis(Tmp):
    @classmethod
    def setUpClass(cls):
        from partestimator.machining.geometry import mesh_utils, pipeline
        from tests import occparts

        cls.cls_tmp = Path(tempfile.mkdtemp())
        with contextlib.redirect_stdout(io.StringIO()):
            cls.step = occparts.machined_plate(cls.cls_tmp)
        cls.exact = pipeline.compute_analysis(str(cls.step))
        # The same part as an STL, from its own triangles.
        from partestimator.cadio import exact

        shape = exact.read_shape(cls.step)
        mesh_utils.tessellate(shape, 0.01)
        p, t = mesh_utils.extract_mesh(shape, face_map=mesh_utils.face_map_of(shape))
        cls.stl = cls.cls_tmp / "plate.stl"
        write_stl_binary(cls.stl, np.asarray(p), np.asarray(t).reshape(-1, 3))
        cls.mesh = pipeline.compute_analysis(str(cls.stl))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.cls_tmp, ignore_errors=True)

    def test_matches_the_exact_analysis(self):
        e, m = self.exact, self.mesh
        self.assertEqual((e["model_kind"], m["model_kind"]), ("exact", "mesh"))
        self.assertAlmostEqual(m["shape_props"].volume_mm3, e["shape_props"].volume_mm3,
                               delta=0.002 * e["shape_props"].volume_mm3)
        self.assertAlmostEqual(m["shape_props"].surface_area_mm2,
                               e["shape_props"].surface_area_mm2,
                               delta=0.01 * e["shape_props"].surface_area_mm2)
        np.testing.assert_allclose(sorted(m["rect_box"].extents_mm),
                                   sorted(e["rect_box"].extents_mm), rtol=0.01)
        self.assertEqual(m["primary"], e["primary"])
        self.assertEqual(m["stock"].kind, e["stock"].kind)
        self.assertTrue(m["mesh_health"]["watertight"])
        self.assertIn("carry no units", " ".join(m["model_notes"]))
        self.assertIsNone(m["thin_wall"])
        self.assertEqual(m["turning"] is None, e["turning"] is None)
        self.assertAlmostEqual(m["derived"]["turned_area_fraction"],
                               e["derived"]["turned_area_fraction"], delta=0.02)
        self.assertIn("volume_in3", m["derived"])

    def test_units_and_an_open_mesh(self):
        from partestimator.machining.geometry import pipeline

        r = pipeline.compute_analysis(str(self.stl), {"mesh_units": "cm"})
        self.assertAlmostEqual(r["shape_props"].volume_mm3,
                               self.mesh["shape_props"].volume_mm3 * 1000.0,
                               delta=1e-3 * r["shape_props"].volume_mm3)
        p, t = box_tris(100.0, 50.0, 10.0)
        write_stl_binary(self.tmp / "open.stl", p, t[1:])
        got = []
        r = pipeline.compute_analysis(str(self.tmp / "open.stl"),
                                      {"extrusion_fit": True, "cylinder": False},
                                      progress=got.append)
        self.assertIn("not closed", " ".join(r["model_notes"]))
        self.assertTrue(got)

    def test_options_and_a_failed_extrusion_fit(self):
        from partestimator.machining.geometry import mesh_analysis, pipeline

        r = pipeline.compute_analysis(str(self.stl), {"oriented_box": False})
        self.assertIsNotNone(r["rect_box"])
        r = pipeline.compute_analysis(str(self.stl), {"face_aligned_box": False})
        self.assertIsNotNone(r["rect_box"])
        got = []
        with mock.patch.object(pipeline, "fit_extrusion", side_effect=ValueError("x")):
            mesh_analysis.compute_mesh_analysis(
                str(self.stl), cadio.read_mesh(self.stl), {}, progress=got.append)
        self.assertTrue(any("skipped" in g for g in got))

    def test_refused_where_exact_faces_are_needed(self):
        from partestimator import classify
        from partestimator.machining.geometry import pipeline, step_io
        from partestimator.smt.occ import load as smt_load

        with self.assertRaisesRegex(step_io.StepLoadError, "is a mesh"):
            step_io.load_step_file(self.stl)
        with self.assertRaises(step_io.StepLoadError):
            pipeline.compute_analysis(str(self.tmp / "missing.stl"))
        with self.assertRaisesRegex(smt_load.MeshOnlyError, "exact faces"):
            smt_load.load_step(self.stl)
        c = classify.classify_file(self.stl)
        self.assertEqual(c.kind, classify.MACHINED)
        self.assertIn("STL mesh", c.reason)
        # A tessellated STEP: classified the same way.
        cadio.export_step(self.stl, self.tmp / "t.step")
        c = classify.classify_file(self.tmp / "t.step")
        self.assertIn("Tessellated STEP mesh", c.reason)
        (self.tmp / "a.txt").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(smt_load.LoadError, "not a CAD file"):
            smt_load.load_step(self.tmp / "a.txt")
        (self.tmp / "a.sldprt").write_bytes(b"\0")
        with self.assertRaisesRegex(smt_load.LoadError, "no translator"):
            smt_load.load_step(self.tmp / "a.sldprt")

    def test_exact_formats_through_every_loader(self):
        from partestimator import classify
        from partestimator.machining.geometry import step_io
        from partestimator.smt.occ import load as smt_load

        cadio.export_step(self.step, self.tmp / "p.step")
        from OCP.IGESControl import IGESControl_Writer

        w = IGESControl_Writer("MM", 0)
        w.AddShape(cadio.load_shape(self.step))
        w.ComputeModel()
        with contextlib.redirect_stdout(io.StringIO()):
            w.Write(str(self.tmp / "p.igs"))
        self.assertFalse(step_io.load_step_file(self.tmp / "p.igs").IsNull())
        self.assertFalse(smt_load.load_step(self.tmp / "p.igs").IsNull())
        self.assertEqual(classify.classify_file(self.tmp / "p.igs").kind, classify.MACHINED)


@unittest.skipUnless(HAVE_OCP, "needs the CAD kernel")
class TestConvertCommand(Tmp):
    def run_main(self, argv):
        from partestimator.__main__ import main

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_convert(self):
        p, t = box_tris(4.0, 2.0, 1.0)
        write_stl_binary(self.tmp / "a.stl", p, t)
        write_obj(self.tmp / "b.obj", p, t)
        rc, out, _err = self.run_main(["convert", str(self.tmp / "a.stl"), "--units", "in"])
        self.assertEqual(rc, 0)
        self.assertIn("12 triangles", out)
        m = cadio.load(self.tmp / "a.step")
        np.testing.assert_allclose(m.mesh.extents_mm, [4 * MM, 2 * MM, MM], rtol=1e-6)
        dest = self.tmp / "out"
        rc, out, _err = self.run_main(["convert", str(self.tmp / "*.stl"), str(self.tmp / "b.obj"),
                                       "-o", str(dest), "--faceted"])
        self.assertEqual(rc, 0, out)
        self.assertTrue((dest / "a.step").exists() and (dest / "b.step").exists())
        rc, out, err = self.run_main(["convert", str(self.tmp / "a.step"), "-o",
                                      str(self.tmp / "one.step")])
        self.assertEqual(rc, 0, err)
        self.assertTrue((self.tmp / "one.step").exists())
        rc, _out, err = self.run_main(["convert", str(self.tmp / "missing.stl"),
                                       str(self.tmp / "a.txt")])
        self.assertEqual(rc, 1)
        self.assertIn("no such file", err)
        (self.tmp / "bad.stl").write_bytes(b"junk")
        rc, _out, err = self.run_main(["convert", str(self.tmp / "bad.stl")])
        self.assertEqual(rc, 1)
        self.assertIn("bad.stl", err)

    def test_targets_and_settings_units(self):
        from partestimator.__main__ import convert_target

        self.assertEqual(convert_target(Path("d/a.stl"), None, False), Path("d/a.step"))
        self.assertEqual(convert_target(Path("d/a.step"), None, False),
                         Path("d/a_converted.step"))
        self.assertEqual(convert_target(Path("d/a.stl"), Path("o"), True), Path("o/a.step"))
        self.assertEqual(convert_target(Path("d/a.stl"), Path("o/x.step"), False),
                         Path("o/x.step"))
        settings = self.tmp / "s.json"
        settings.write_text(json.dumps({"mesh_units": "in"}), encoding="utf-8")
        p, t = box_tris(4.0, 2.0, 1.0)
        write_stl_binary(self.tmp / "a.stl", p, t)
        with mock.patch.dict("os.environ", {"PE_SETTINGS": str(settings)}):
            rc, _o, _e = self.run_main(["convert", str(self.tmp / "a.stl")])
        self.assertEqual(rc, 0)
        np.testing.assert_allclose(cadio.load(self.tmp / "a.step").mesh.extents_mm[0], 4 * MM)


@unittest.skipUnless(HAVE_OCP, "needs the CAD kernel")
class TestTuningRefusesMeshes(Tmp):
    def test_refused(self):
        from partestimator.machining import tuning

        p, t = box_tris()
        write_stl_binary(self.tmp / "a.stl", p, t)
        lib = tuning.Library(self.tmp / "lib")
        added, already, errors = tuning.add_files(lib, [self.tmp / "a.stl"])
        self.assertEqual((added, already), ([], []))
        self.assertIn("is a mesh", errors[str(self.tmp / "a.stl")])


class TestMeshUnitsSetting(Tmp):
    def test_text_setting(self):
        from partestimator.settings import Settings

        f = self.tmp / "s.json"
        for raw, want in (("in", "in"), ("parsecs", "ask"), (3, "ask")):
            f.write_text(json.dumps({"mesh_units": raw}), encoding="utf-8")
            self.assertEqual(Settings.load(f).mesh_units, want)


if __name__ == "__main__":
    unittest.main()
