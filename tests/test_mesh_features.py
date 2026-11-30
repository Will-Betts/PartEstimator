"""Faces, edges, holes and the turned profile recovered from bare meshes
(machining/geometry/mesh_features.py), checked against the exact analysis of
the same parts and on hand-built meshes.

The synthetic meshes need numpy and scipy; the comparisons with exact
geometry need the CAD kernel.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import scipy  # noqa: F401

    from partestimator.machining.geometry import mesh_features as mf

    HAVE_SCIPY = True
except Exception:  # noqa: BLE001
    HAVE_SCIPY = False

try:
    import OCP  # noqa: F401

    HAVE_OCP = HAVE_SCIPY
except Exception:  # noqa: BLE001
    HAVE_OCP = False

from tests.test_cadio import box_tris, write_stl_binary


def revolve(profile, n=48, closed=True):
    """A mesh of the profile [(r, z), ...] turned about Z in n steps (r = 0
    rows collapse to one point). Normals outward for a profile walked with
    the material on its left (bottom to top on the outside)."""
    pts, rows = [], []
    for r, z in profile:
        if r == 0:
            rows.append([len(pts)] * n)
            pts.append((0.0, 0.0, z))
            continue
        row = []
        for k in range(n):
            a = 2 * math.pi * k / n
            row.append(len(pts))
            pts.append((r * math.cos(a), r * math.sin(a), z))
        rows.append(row)
    tris = []
    for i in range(len(rows) - 1):
        for k in range(n):
            a, b = rows[i][k], rows[i][(k + 1) % n]
            c, d = rows[i + 1][k], rows[i + 1][(k + 1) % n]
            for t in ((a, b, d), (a, d, c)):
                if len(set(t)) == 3:
                    tris.append(t)
    return np.array(pts, dtype=float), np.array(tris, dtype=np.int64)


def disc_cap(p, t, z, r, n, up):
    """Close a revolved mesh with a fan at height z (rim radius r)."""
    rim = [i for i, q in enumerate(p) if abs(q[2] - z) < 1e-9 and abs(math.hypot(q[0], q[1]) - r) < 1e-6]
    rim.sort(key=lambda i: math.atan2(p[i][1], p[i][0]))
    c = len(p)
    p = np.vstack([p, [0.0, 0.0, z]])
    fan = [(c, rim[k], rim[(k + 1) % n]) if up else (c, rim[(k + 1) % n], rim[k])
           for k in range(n)]
    return p, np.vstack([t, fan])


@unittest.skipUnless(HAVE_SCIPY, "needs scipy")
class TestSynthetic(unittest.TestCase):
    def test_a_box(self):
        p, t = box_tris(4.0, 2.0, 1.0)
        f = mf.analyze(p, t)
        self.assertEqual(len(f.planes), 6)
        self.assertAlmostEqual(f.surface_split["by_type_mm2"]["Plane"], 28.0)
        self.assertEqual(f.surface_split["freeform_area_mm2"], 0.0)
        self.assertEqual((f.holes, f.fillets), ([], []))
        self.assertEqual(len(f.edges), 12)               # corners branch three ways
        self.assertEqual(sum(len(e) - 1 for e in f.edges), 12)
        self.assertEqual(f.region_count, 6)
        self.assertEqual(sum(1 for s in f.surfaces if s["kind"] == "plane"), 6)
        self.assertEqual(mf.analyze(p, t, edges=False).edges, [])
        empty = mf.analyze(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        self.assertEqual(empty.planes, [])

    def test_an_open_mesh_draws_its_border(self):
        p, t = box_tris()
        f = mf.analyze(p, t[2:])                          # the bottom missing
        topo = mf.Topology(p, t[2:])
        self.assertEqual(len(topo.border), 4)
        self.assertTrue(f.edges)

    def test_a_round_bar_and_a_bore(self):
        # A 10 mm radius bar, 30 long, with a 4 mm radius hole through it.
        n = 36
        outer, to = revolve([(10.0, 0.0), (10.0, 30.0)], n)
        inner, ti = revolve([(4.0, 30.0), (4.0, 0.0)], n)
        p = np.vstack([outer, inner])
        t = np.vstack([to, ti + len(outer)])
        # Annular ends.
        def ang(i):
            return math.atan2(p[i][1], p[i][0])

        for z, up in ((0.0, False), (30.0, True)):
            ring_o = sorted((i for i in range(len(outer)) if abs(outer[i][2] - z) < 1e-9),
                            key=ang)
            ring_i = sorted((len(outer) + i for i in range(len(inner))
                             if abs(inner[i][2] - z) < 1e-9), key=ang)
            for k in range(n):
                a, b = ring_o[k], ring_o[(k + 1) % n]
                c, d = ring_i[k], ring_i[(k + 1) % n]
                quad = [(a, b, d), (a, d, c)] if up else [(a, d, b), (a, c, d)]
                t = np.vstack([t, quad])
        f = mf.analyze(p, t)
        self.assertEqual(len(f.holes), 1)
        h = f.holes[0]
        self.assertAlmostEqual(h.nominal_diameter_mm, 8.0, places=6)
        self.assertEqual(h.termination, "through")
        self.assertTrue(h.probe_skipped)
        rounds = [s for s in f.surfaces if s["kind"] == "round"]
        self.assertEqual(sorted(s["outward"] for s in rounds), [False, True])
        # The facets' area: n chords of 2 r sin(pi / n), 30 long, both walls.
        chords = n * 2 * math.sin(math.pi / n) * (10.0 + 4.0)
        self.assertAlmostEqual(f.surface_split["by_type_mm2"]["Cylinder"], chords * 30, delta=1e-6)

    def test_a_cone_and_a_dome(self):
        # A cone frustum: radius 10 at the bottom to 5 at the top, capped.
        n = 48
        p, t = revolve([(10.0, 0.0), (5.0, 8.0)], n)
        p, t = disc_cap(p, t, 0.0, 10.0, n, up=False)
        p, t = disc_cap(p, t, 8.0, 5.0, n, up=True)
        f = mf.analyze(p, t)
        self.assertEqual(len(f.cones), 1)
        c = f.cones[0]
        self.assertAlmostEqual(c.radius_max_mm, 10.0, places=6)
        self.assertAlmostEqual(c.radius_min_mm, 5.0, places=6)
        self.assertAlmostEqual(math.degrees(c.half_angle_rad),
                               math.degrees(math.atan(5.0 / 8.0)), places=4)
        # A hemisphere on a cylinder, both tangent: the dome is a round (a
        # surface of revolution), not freeform.
        prof = [(10.0, 0.0), (10.0, 10.0)]
        prof += [(10 * math.cos(a), 10 + 10 * math.sin(a))
                 for a in np.linspace(0, math.pi / 2, 10)[1:-1]]
        prof += [(0.0, 20.0)]
        p, t = revolve(prof, n)
        p, t = disc_cap(p, t, 0.0, 10.0, n, up=False)
        f = mf.analyze(p, t)
        self.assertGreater(f.surface_split["by_type_mm2"]["Torus"], 0.0)
        self.assertEqual(f.surface_split["freeform_area_mm2"], 0.0)

    def test_a_filleted_boss(self):
        # A plate top at z = 0 rising into a boss of radius 10 through a
        # concave fillet of radius 3: the fillet is found, with its radius.
        n = 64
        prof = [(30.0, 0.0), (13.0, 0.0)]
        prof += [(13 - 3 * math.sin(a), 3 - 3 * math.cos(a))
                 for a in np.linspace(0, math.pi / 2, 9)[1:-1]]
        prof += [(10.0, 3.0), (10.0, 15.0), (0.0, 15.0)]
        p, t = revolve(prof, n)
        # Material below and inside: the plate top faces up.
        a, b, c = p[t[0, 0]], p[t[0, 1]], p[t[0, 2]]
        if np.cross(b - a, c - a)[2] < 0:
            t = t[:, ::-1]
        f = mf.analyze(p, t)
        self.assertEqual(len(f.fillets), 1)
        self.assertAlmostEqual(f.fillets[0].radius_mm, 3.0, delta=0.05)

    def test_freeform(self):
        # A wavy sheet: neither flat nor round.
        xs, ys = np.meshgrid(np.linspace(0, 20, 21), np.linspace(0, 20, 21))
        z = np.sin(xs / 3.0) * np.cos(ys / 4.0) * 2.0
        p = np.column_stack([xs.ravel(), ys.ravel(), z.ravel()])
        t = []
        for i in range(20):
            for j in range(20):
                a = i * 21 + j
                t += [(a, a + 1, a + 22), (a, a + 22, a + 21)]
        f = mf.analyze(p, np.array(t))
        self.assertGreater(f.surface_split["freeform_area_mm2"], 0.0)
        self.assertTrue(any(s["kind"] == "other" for s in f.surfaces))

    def test_helpers_on_too_little(self):
        p, t = box_tris()
        topo = mf.Topology(p, t)
        one = np.array([0])
        self.assertIsNone(mf._fit_round(topo, one))
        self.assertIsNone(mf._fit_round(topo, np.arange(12)))      # not round
        mask = np.zeros(12, dtype=bool)
        mask[:2] = True
        self.assertIsNone(mf._revolved(topo, mask))
        self.assertEqual(mf._hinges(topo, mask)[0].shape, (0, 3))
        self.assertEqual(mf._hinge_directions(np.zeros((0, 3)), np.zeros(0)), [])
        f, kept = mf._trimmed_cylinder(topo, np.arange(12), np.array([0, 0, 1.0]),
                                       topo.cos > 0.5)
        self.assertIsNone(f)
        np.testing.assert_array_equal(kept, np.arange(12))
        zero = mf.Topology(np.zeros((3, 3)), np.array([[0, 1, 2]]))
        self.assertIsNone(mf._fit_plane(zero, np.array([0])))
        self.assertIsNone(mf._fit_round(zero, np.array([0, 0, 0])))
        self.assertFalse(mf._is_face(topo, np.array([0]), 1e9))
        self.assertTrue(mf._is_face(topo, np.array([0, 1]), 1.0))


@unittest.skipUnless(HAVE_OCP, "needs the CAD kernel")
class TestAgainstExact(unittest.TestCase):
    """The same parts analysed from STEP and from STL, fine and coarse."""

    @classmethod
    def setUpClass(cls):
        from partestimator.cadio import exact
        from partestimator.machining.geometry import mesh_utils, pipeline
        from tests import occparts

        cls.tmp = Path(tempfile.mkdtemp())
        cls.res = {}
        for name in ("hole_zoo", "stepped_shaft", "fixture_torture_plate"):
            with contextlib.redirect_stdout(io.StringIO()):
                step = getattr(occparts, name)(cls.tmp)
            out = {"exact": pipeline.compute_analysis(str(step))}
            for label, defl, ang in (("fine", 0.01, 0.2), ("coarse", 0.1, 0.5)):
                shape = exact.read_shape(step)
                mesh_utils.tessellate(shape, defl, ang)
                p, t = mesh_utils.extract_mesh(shape, face_map=mesh_utils.face_map_of(shape))
                stl = cls.tmp / f"{name}_{label}.stl"
                write_stl_binary(stl, np.asarray(p), np.asarray(t).reshape(-1, 3))
                out[label] = pipeline.compute_analysis(str(stl))
            cls.res[name] = out

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    KEYS = ("hole_count", "hole_through_count", "hole_blind_count", "hole_blind_flat_count",
            "hole_counterbored_count", "hole_countersunk_count", "hole_distinct_diameters")

    def test_holes_match(self):
        for name, out in self.res.items():
            e = out["exact"]["derived"]
            for label in ("fine", "coarse"):
                m = out[label]["derived"]
                with self.subTest(part=name, mesh=label):
                    self.assertEqual({k: m[k] for k in self.KEYS}, {k: e[k] for k in self.KEYS})
                    np.testing.assert_allclose(
                        sorted(h.nominal_diameter_mm for h in out[label]["holes"]),
                        sorted(h.nominal_diameter_mm for h in out["exact"]["holes"]),
                        atol=0.02)

    def test_fillet_and_flats(self):
        zoo = self.res["hole_zoo"]
        for label in ("fine", "coarse"):
            m = zoo[label]
            self.assertEqual(len(m["fillets"]), 1)
            self.assertAlmostEqual(m["fillets"][0].radius_mm, 3.175, delta=0.05)
            self.assertEqual(len(m["planes"]), len(zoo["exact"]["planes"]))
            self.assertAlmostEqual(m["derived"]["area_freeform_in2"], 0.0, places=6)
            self.assertAlmostEqual(m["derived"]["area_planar_in2"],
                                   zoo["exact"]["derived"]["area_planar_in2"], delta=0.05)

    def test_turning_matches(self):
        shaft = self.res["stepped_shaft"]
        e = shaft["exact"]["derived"]
        for label in ("fine", "coarse"):
            m = shaft[label]["derived"]
            self.assertAlmostEqual(m["turned_area_fraction"], e["turned_area_fraction"],
                                   delta=0.05)
            self.assertAlmostEqual(m["turn_id_area_in2"], e["turn_id_area_in2"], delta=0.05)
            self.assertAlmostEqual(m["turn_face_area_in2"], e["turn_face_area_in2"], delta=0.05)
            self.assertAlmostEqual(m["turn_max_diameter_in"], e["turn_max_diameter_in"],
                                   delta=0.01)
            self.assertEqual(m["turn_axial_hole_count"], e["turn_axial_hole_count"])

    def test_turning_about_another_axis(self):
        from partestimator.machining.geometry import turning

        r = self.res["stepped_shaft"]["coarse"]
        cyl = r["cylinder"]
        tg = turning.analyze_turning(None, cyl, r["render_points"], r["render_triangles"],
                                     r["holes"], surfaces=r["mesh_surfaces"])
        self.assertGreater(tg.turned_fraction, 0.9)
        # Square across the bar: almost nothing is turned about that axis.
        across = dataclasses.replace(cyl, axis_direction=np.cross(cyl.axis_direction,
                                                                   [1.0, 0.0, 0.0]))
        if np.linalg.norm(across.axis_direction) < 0.5:
            across = dataclasses.replace(cyl, axis_direction=np.cross(cyl.axis_direction,
                                                                       [0.0, 1.0, 0.0]))
        across.axis_direction = across.axis_direction / np.linalg.norm(across.axis_direction)
        tg2 = turning.analyze_turning(None, across, r["render_points"], r["render_triangles"],
                                      r["holes"], surfaces=r["mesh_surfaces"])
        self.assertLess(tg2.turned_fraction, tg.turned_fraction)
        self.assertIsNotNone(turning.analyze_turning(
            None, cyl, r["render_points"], r["render_triangles"], None, surfaces=None))

    def test_curved_region_mostly_recognised(self):
        plate = self.res["fixture_torture_plate"]
        exact_round = plate["exact"]["derived"]["area_cylindrical_in2"]
        for label in ("fine", "coarse"):
            d = plate[label]["derived"]
            # A round running over a rounded end: some is left as freeform,
            # but the holes and flats are all there.
            self.assertLess(d["area_freeform_in2"], 0.6 * exact_round)
            self.assertEqual(len(plate[label]["planes"]) >= 23, True)


if __name__ == "__main__":
    unittest.main()
