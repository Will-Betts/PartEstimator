"""Extrusion sections with their root fillets, fitting asymmetric parts,
faces left as extruded, and sizes entered by hand (snapped to the minimum).

Pure Python and numpy: parts are prisms built here, so this runs on the CI
runner with the timing tests.
"""
from __future__ import annotations

import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from partestimator.machining.geometry import cycle_time as ct
from partestimator.machining.geometry import extrusions as ex
from partestimator.machining.geometry import stock_faces as sf

MM = 25.4


def _ear_clip(poly):
    """Triangles of a simple polygon (indices), any winding."""
    P = np.asarray(poly, dtype=float)
    sign = 1.0 if ex._signed_area([tuple(p) for p in poly]) > 0 else -1.0
    idx, out = list(range(len(P))), []

    def cross(a, b, c):
        return ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * sign

    while len(idx) > 3:
        for k in range(len(idx)):
            i, j, m = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cross(P[i], P[j], P[m]) <= 1e-12:
                continue
            if any(cross(P[i], P[j], P[q]) >= 0 and cross(P[j], P[m], P[q]) >= 0
                   and cross(P[m], P[i], P[q]) >= 0 for q in idx if q not in (i, j, m)):
                continue
            out.append((i, j, m))
            idx.pop(k)
            break
        else:
            raise ValueError("not a simple polygon")
    out.append(tuple(idx))
    return out


def prism(loops_in, length_in):
    """Mesh (mm) of a section (inches, in the YZ plane) swept along X from
    -length/2 to +length/2: one loop, or an outer loop and a bore."""
    pts, tris = [], []
    h = length_in / 2.0
    for loop in loops_in:
        base, n = len(pts), len(loop)
        pts += [(-h * MM, y * MM, z * MM) for y, z in loop]
        pts += [(h * MM, y * MM, z * MM) for y, z in loop]
        for k in range(n):
            k2 = (k + 1) % n
            tris += [(base + k, base + k2, base + n + k2), (base + k, base + n + k2, base + n + k)]
    if len(loops_in) == 1:
        n = len(loops_in[0])
        for a, b, c in _ear_clip(loops_in[0]):
            tris += [(a, b, c), (a + n, b + n, c + n)]
    else:
        (o, n), i = (0, len(loops_in[0])), 2 * len(loops_in[0])
        for end in (0, n):
            for k in range(n):
                k2 = (k + 1) % n
                tris += [(o + end + k, o + end + k2, i + end + k2),
                         (o + end + k, i + end + k2, i + end + k)]
    return np.asarray(pts, dtype=float), np.asarray(tris, dtype=np.int64)


def box_of(pts):
    p = np.asarray(pts) / MM
    lo, hi = p.min(axis=0), p.max(axis=0)
    return SimpleNamespace(extents_mm=(hi - lo) * MM, axes=np.eye(3),
                           center_mm=(lo + hi) / 2 * MM)


def place(profile, pts, tris, **kw):
    return ex.extrusion_stock(profile, box_of(pts), points_mm=ex.surface_samples(pts, tris),
                              mesh=(pts, tris), **kw)


#: A tee cut from 3 x 1.5 tee (stem and flange 1/4), its flange trimmed off
#: centre: 1.2 one side of the stem, 0.8 the other.
OFF_CENTRE_TEE = [(-0.125, 0), (0.125, 0), (0.125, 1.25), (0.8, 1.25), (0.8, 1.5),
                  (-1.2, 1.5), (-1.2, 1.25), (-0.125, 1.25)]
L_BRACKET = [(0, 0), (2, 0), (2, 0.25), (0.25, 0.25), (0.25, 2), (0, 2)]


class TestFillets(unittest.TestCase):
    def test_an_angle_gains_its_root_fillet(self):
        r = 0.25
        plain = ex.sized_profile("angle", a=2, b=2, t=0.25)
        fillet = ex.sized_profile("angle", a=2, b=2, t=0.25, fillet=r)
        self.assertAlmostEqual(plain.section_area_in2, 0.25 * 3.75)
        quarter = r * r * (1 - math.pi / 4)
        # Drawn with six chords: a few percent of a small area over.
        self.assertAlmostEqual(fillet.section_area_in2 - plain.section_area_in2, quarter,
                               delta=0.05 * quarter)
        self.assertEqual(fillet.outline_loops()[0][0], (-1.0, -1.0))    # the heel stays
        self.assertEqual(fillet.envelope_in, plain.envelope_in)

    def test_every_inside_corner_and_no_outside_one(self):
        cases = {"channel": 2, "i_beam": 4, "tee": 2, "zee": 2, "rect_tube": 4}
        dims = {"channel": dict(a=3, b=1.5, t=0.25, t2=0.25),
                "i_beam": dict(a=3, b=2, t=0.25, t2=0.25),
                "tee": dict(a=3, b=1.5, t=0.25, t2=0.25),
                "zee": dict(a=2, b=1, c=1, t=0.125),
                "rect_tube": dict(a=2, b=1, t=0.125)}
        for shape, corners in cases.items():
            with self.subTest(shape=shape):
                plain = ex.sized_profile(shape, **dims[shape])
                filleted = ex.sized_profile(shape, **dims[shape], fillet=0.1)
                added = filleted.section_area_in2 - plain.section_area_in2
                self.assertAlmostEqual(added, corners * 0.01 * (1 - math.pi / 4), delta=4e-4)
                arcs = filleted.segments[3]
                self.assertEqual(int(arcs.sum()), corners * ex.FILLET_SEGMENTS)

    def test_bars_have_none(self):
        for p in (ex.sized_profile("round_tube", a=2, t=0.25), ex.sized_profile("hex_bar", a=1)):
            self.assertEqual(p.fillet, 0.0)

    def test_the_standards_and_catalog_carry_theirs(self):
        p = ex.find_part_number("AND10133-2004")
        self.assertEqual((p.fillet, p.r), (0.25, 0.0))
        self.assertGreater(p.section_area_in2, p.t * (p.a + p.b - p.t))
        bulb = ex.find_part_number("AND10135-1603")
        self.assertGreater(bulb.r, 0)
        self.assertEqual(ex.find("angle", "2 x 2 x 1/4").fillet, 0.25)
        self.assertEqual(ex.find("rect_tube", "2 x 2 x 1/8").fillet, 0.0)

    def test_the_outward_normals_point_away_from_the_metal(self):
        tube = ex.sized_profile("rect_tube", a=2, b=1, t=0.125, fillet=0.05)
        starts, ends, normals, _arc = tube.segments
        mid = (starts + ends) / 2.0
        out = mid + 1e-4 * normals
        inside = ex._point_stats(tube.outline_loops(), out, tol=0.0, on_tol=0.0)[0]
        self.assertFalse(inside.any())


class TestFitting(unittest.TestCase):
    def test_an_off_centre_tee_lines_its_stem_up(self):
        pts, tris = prism([OFF_CENTRE_TEE], 6.0)
        tee = ex.sized_profile("tee", a=3, b=1.5, t=0.25, t2=0.25)
        s = place(tee, pts, tris)
        self.assertTrue(s.fits and s.enough_material)
        self.assertGreaterEqual(s.section_inside, 0.999)
        centre, d, u, v = (np.asarray(a) for a in s.placement)
        self.assertAlmostEqual(abs(d[0]), 1.0)
        # The profile's stem (its x = 0) on the part's stem (y = 0).
        self.assertAlmostEqual(centre[1] / MM, 0.0, places=3)
        self.assertAlmostEqual(abs(u[1]), 1.0)
        # Every side face but the trimmed flange ends is the profile's own.
        self.assertAlmostEqual(s.face_planar_in2, 6.0 * (0.25 + 2 * 1.25 + 0.675 + 1.075 + 2.0),
                               places=6)

    def test_the_parts_long_way_can_be_the_profiles_short_way(self):
        """A stem with only 1 in of a 3 x 1.5 tee's flange: the part's section
        is 1.0 x 1.5, but its 1.5 runs up the tee, not across."""
        sec = [(-0.125, 0), (0.125, 0), (0.125, 1.25), (0.5, 1.25), (0.5, 1.5),
               (-0.5, 1.5), (-0.5, 1.25), (-0.125, 1.25)]
        pts, tris = prism([sec], 6.0)
        s = place(ex.sized_profile("tee", a=3, b=1.5, t=0.25, t2=0.25), pts, tris)
        self.assertTrue(s.fits and s.enough_material)
        self.assertAlmostEqual(abs(s.placement[3][2]), 1.0)      # profile y up the part

    def test_next_fit_steps_through_the_ways_round(self):
        """A flat strip fits any wall of a thick square tube."""
        pts, tris = prism([[(0, 0), (2, 0), (2, 0.4), (0, 0.4)]], 6.0)
        tube = ex.sized_profile("rect_tube", a=3, b=3, t=0.5)
        first = place(tube, pts, tris)
        self.assertGreater(first.pose_count, 1)
        seen = {tuple(np.round(first.placement[0], 3))}
        for k in range(1, first.pose_count):
            s = place(tube, pts, tris, pose=k)
            self.assertEqual(s.pose_index, k)
            self.assertTrue(s.enough_material)
            seen.add(tuple(np.round(s.placement[0], 3)))
        self.assertEqual(len(seen), first.pose_count)
        self.assertEqual(place(tube, pts, tris, pose=first.pose_count).pose_index, 0)

    def test_when_nothing_holds_it_the_nearest_way_round_is_shown(self):
        """A bracket with legs too thick for the angle: drawn along the part
        anyway, the way that holds most of it, and flagged."""
        thick = [(0, 0), (2, 0), (2, 0.4), (0.4, 0.4), (0.4, 2), (0, 2)]
        pts, tris = prism([thick], 6.0)
        s = place(ex.sized_profile("angle", a=2, b=2, t=0.25), pts, tris)
        self.assertFalse(s.enough_material)
        self.assertAlmostEqual(abs(s.placement[1][0]), 1.0)
        self.assertGreater(s.section_inside, 0.5)
        self.assertEqual((s.face_planar_in2, s.face_curved_in2), (0.0, 0.0))


class TestFacesOnTheProfile(unittest.TestCase):
    def test_a_bracket_keeps_the_angles_faces(self):
        pts, tris = prism([L_BRACKET], 6.0)
        sharp = place(ex.sized_profile("angle", a=2, b=2, t=0.25), pts, tris)
        self.assertAlmostEqual(sharp.face_planar_in2, 6.0 * 8.0, places=6)
        # With the die's root fillet the inside faces meet it short of the
        # corner: they are machined, the outside ones are not.
        filleted = place(ex.sized_profile("angle", a=2, b=2, t=0.25, fillet=0.25), pts, tris)
        self.assertAlmostEqual(filleted.face_planar_in2, 6.0 * 4.5, places=6)
        self.assertEqual(filleted.face_curved_in2, 0.0)

    def test_a_bushing_keeps_the_tubes_bore_and_od(self):
        tube = ex.sized_profile("round_tube", a=2, t=0.25)
        pts, tris = prism(tube.outline_loops(), 1.5)
        s = place(tube, pts, tris)
        self.assertTrue(s.enough_material)
        self.assertEqual(s.face_planar_in2, 0.0)
        drawn = sum(sum(math.dist(p, q) for p, q in zip(lp, lp[1:] + lp[:1]))
                    for lp in tube.outline_loops())
        self.assertAlmostEqual(s.face_curved_in2, drawn * 1.5, places=4)

    def test_a_machined_part_keeps_none(self):
        sec = [(0.1, 0.1), (1.9, 0.1), (1.9, 0.2), (0.2, 0.2), (0.2, 1.9), (0.1, 1.9)]
        pts, tris = prism([sec], 6.0)
        b = SimpleNamespace(extents_mm=np.array([6.0, 2.0, 2.0]) * MM, axes=np.eye(3),
                            center_mm=np.array([0.0, 1.0, 1.0]) * MM)
        s = ex.extrusion_stock(ex.sized_profile("angle", a=2, b=2, t=0.25), b,
                               points_mm=ex.surface_samples(pts, tris), mesh=(pts, tris))
        self.assertTrue(s.enough_material)
        self.assertLess(s.face_planar_in2, 6.0 * 0.5)     # at most a face it happens to touch

    def test_the_estimate_does_not_finish_them(self):
        from .timing.support import prismatic_features
        from .timing.test_deep_tune import TABLE
        from partestimator.machining.geometry import shop

        pts, tris = prism([L_BRACKET], 6.0)
        s = place(ex.sized_profile("angle", a=2, b=2, t=0.25), pts, tris)
        left = sf.stock_surface({}, s)
        self.assertEqual(left.planar_in2, s.face_planar_in2)
        self.assertIn("profile", left.text())
        feats = prismatic_features(area_analytic_in2=60.0, area_planar_in2=60.0)

        def est(stock):
            return ct.estimate_cycle_time(feats, {"holes": [], "stock": stock}, TABLE,
                                          material="Aluminum 6061-T6", finish_uin=125.0,
                                          removal_type="mill", profile=shop.load_profile())

        kept, none = est(s), est(replace_faces(s, 0.0))
        self.assertAlmostEqual(kept.stock_surface_in2, 48.0, places=6)
        self.assertLess(kept.door_to_door_minutes, none.door_to_door_minutes)
        self.assertIsNone(sf.stock_surface({}, replace_faces(s, 0.0)))


def replace_faces(stock, planar):
    from dataclasses import replace

    return replace(stock, face_planar_in2=planar, face_curved_in2=0.0)


class TestMinimumSize(unittest.TestCase):
    def snap(self, shape, sec, length=6.0):
        pts, tris = prism(sec if isinstance(sec[0][0], (list, tuple)) else [sec], length)
        prof, hint = ex.minimum_profile(shape, box_of(pts), None, ex.surface_samples(pts, tris))
        return prof, hint, pts, tris

    def test_an_off_centre_tee_snaps_to_a_full_tee(self):
        prof, hint, pts, tris = self.snap("tee", OFF_CENTRE_TEE)
        self.assertEqual((prof.a, prof.b, prof.t, prof.t2), (2.4, 1.5, 0.25, 0.25))
        self.assertTrue(prof.sized)
        self.assertEqual(prof.fillet, 0.25)
        s = place(prof, pts, tris, hint=hint)
        self.assertTrue(s.fits and s.enough_material)
        self.assertAlmostEqual(s.min_length_in, 6.0)

    def test_every_leg_and_wall_as_the_part_needs(self):
        prof, *_ = self.snap("angle", L_BRACKET)
        self.assertEqual((prof.a, prof.b, prof.t), (2.0, 2.0, 0.25))
        chan = [(0, 0), (3, 0), (3, 1.5), (2.8, 1.5), (2.8, 0.25), (0.2, 0.25), (0.2, 1.5),
                (0, 1.5)]
        prof, *_ = self.snap("channel", chan)
        self.assertEqual((prof.a, prof.b, prof.t, prof.t2), (3.0, 1.5, 0.25, 0.2))
        zee = [(0, 0), (1, 0), (1, 0.1), (0.1, 0.1), (0.1, 2), (-0.8, 2), (-0.8, 1.9),
               (0, 1.9)]
        prof, *_ = self.snap("zee", zee)
        self.assertEqual((prof.a, prof.b, prof.c, prof.t), (2.0, 1.0, 0.9, 0.1))

    def test_tubes_and_bars(self):
        rect = ex.sized_profile("rect_tube", a=2, b=1, t=0.125)
        prof, *_ = self.snap("rect_tube", rect.outline_loops())
        self.assertEqual((prof.a, prof.b, prof.t), (2.0, 1.0, 0.125))
        hexbar = ex.sized_profile("hex_bar", a=1.0)
        prof, *_ = self.snap("hex_bar", hexbar.outline_loops())
        self.assertAlmostEqual(prof.a, 1.0, delta=1e-3)
        tube = ex.sized_profile("round_tube", a=2, t=0.25)
        prof, *_ = self.snap("round_tube", tube.outline_loops(), 1.5)
        self.assertAlmostEqual(prof.a, 2.0, delta=1e-3)
        self.assertAlmostEqual(prof.t, 0.25, delta=4e-3)        # the bore is a 48-gon

    def test_no_size_without_the_parts_surface(self):
        b = SimpleNamespace(extents_mm=[6 * MM, 2 * MM, 2 * MM], axes=np.eye(3),
                            center_mm=[0, 0, 0])
        self.assertEqual(ex.minimum_profile("angle", b), (None, None))
        self.assertEqual(ex.minimum_profile("pentagon", b, points_mm=np.zeros((4, 3))),
                         (None, None))


class TestSizedProfiles(unittest.TestCase):
    def test_written_and_read_back(self):
        p = ex.sized_profile("tee", a=3, b=1.5, t=0.25, t2=0.1875, fillet=0.125)
        self.assertEqual(p.spec_text(), "tee a=3 b=1.5 t=0.25 t2=0.1875 fillet=0.125")
        self.assertEqual(ex.parse_sized(p.spec_text()), p)
        self.assertIn("Custom tee", p.describe())
        self.assertIsNone(ex.parse_sized("AND10133-2004"))
        self.assertIsNone(ex.parse_sized("Angle 2 x 2 x 1/4"))
        with self.assertRaises(ValueError):
            ex.parse_sized("angle a=1 b=1 t=2")
        with self.assertRaises(ValueError):
            ex.sized_profile("angle", a=1, b=1, t=0.1, fillet=-1)

    def test_unknown_dimensions_are_ignored(self):
        p = ex.sized_profile("angle", a=2, b=2, t=0.25, t2=9.0, r=3.0)
        self.assertEqual((p.t2, p.r), (0.0, 0.0))


class TestSavingToTheLibrary(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="extr_lib_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        saved = ex.CUSTOM_PATH
        ex.CUSTOM_PATH = self.tmp / "custom_extrusions.csv"
        self.addCleanup(lambda: (setattr(ex, "CUSTOM_PATH", saved), ex.custom_library(True)))

    def test_a_size_is_kept_under_its_name(self):
        p = ex.sized_profile("tee", a=2.4, b=1.5, t=0.25, t2=0.25, fillet=0.125)
        got = ex.add_to_custom(p, "SHOP-TEE", notes="from the panel")
        self.assertTrue(got.custom)
        self.assertEqual((got.shape, got.a, got.t2, got.fillet), ("tee", 2.4, 0.25, 0.125))
        self.assertEqual(ex.find("tee", "SHOP-TEE"), got)
        with self.assertRaises(ValueError):
            ex.add_to_custom(p, "SHOP-TEE")
        with self.assertRaises(ValueError):
            ex.add_to_custom(p, "a, b")

    def test_an_older_file_gains_the_fillet_column(self):
        ex.CUSTOM_PATH.write_text("name,shape,a_in,b_in,c_in,t_in,t2_in,r_in,area_in2,notes\n"
                                  "OLD-1,angle,1,1,,0.1,,0.05,,an old row\n", encoding="utf-8")
        got = ex.add_to_custom(ex.sized_profile("angle", a=2, b=1, t=0.125, fillet=0.0625),
                               "NEW-1")
        self.assertEqual(got.fillet, 0.0625)
        lib = ex.read_custom(ex.CUSTOM_PATH)
        self.assertEqual(lib.errors, ())
        old = next(p for p in lib.profiles if p.name == "OLD-1")
        self.assertEqual(old.fillet, 0.05)            # r_in on an angle is its fillet
        self.assertTrue(ex.CUSTOM_PATH.read_text(encoding="utf-8").splitlines()[0]
                        .endswith(",fillet_in"))


class TestTheTuningLibrary(unittest.TestCase):
    """A size entered by hand is written into parts.csv as its dimensions,
    and the faces a part keeps as extruded travel with its captured record."""

    def setUp(self):
        from partestimator.machining import tuning

        self.tuning = tuning
        self.prof = ex.sized_profile("tee", a=2.4, b=1.5, t=0.25, t2=0.25, fillet=0.25)
        self.entry = tuning.Entry(part="tee", id="x", material="Aluminum 6061-T6",
                                  stock_type="extrusion", stock_size="7",
                                  stock_profile=tuning.profile_text(self.prof))

    def snap(self, faces):
        from .timing.support import prismatic_features

        return {"analysis": self.tuning.ANALYSIS_VERSION,
                "features": prismatic_features(area_analytic_in2=60.0, area_planar_in2=60.0),
                "holes": [], "turning": None, "extrusion_faces": faces}

    def test_a_custom_size_is_written_and_read_back(self):
        t = self.tuning
        self.assertEqual(self.entry.stock_profile, "tee a=2.4 b=1.5 t=0.25 t2=0.25 fillet=0.25")
        self.assertEqual(t.find_profile(self.entry.stock_profile), self.prof)
        stock = t.build_stock(self.entry)
        self.assertTrue(stock.profile.sized)
        self.assertAlmostEqual(stock.volume_in3, self.prof.area_in2 * 7.0)
        self.assertEqual(t.parse_stock_text(t.stock_text(self.entry))[2],
                         self.entry.stock_profile)
        with self.assertRaises(ValueError):
            t.build_stock(t.Entry(part="p", id="y", stock_type="extrusion", stock_size="7",
                                  stock_profile="tee a=1 b=1 t=2 t2=0.1"))

    def test_the_faces_measured_in_its_profile_are_used(self):
        t = self.tuning
        rec = {"profile": self.prof.key, "planar_in2": 12.5, "curved_in2": 1.0}
        got = t.prepare(self.entry, self.snap([rec])).results["stock"]
        self.assertEqual((got.face_planar_in2, got.face_curved_in2), (12.5, 1.0))
        other = dict(rec, profile=ex.find("tee", "2 x 2 x 1/4").key)
        got = t.prepare(self.entry, self.snap([other])).results["stock"]
        self.assertEqual(got.face_planar_in2, 0.0)

    def test_a_record_without_them_asks_to_be_refreshed(self):
        t = self.tuning
        rec = {"profile": self.prof.key, "planar_in2": 0.0, "curved_in2": 0.0}
        self.assertFalse(t.is_outdated(self.snap([rec]), self.entry))
        self.assertTrue(t.is_outdated(self.snap([]), self.entry))
        self.assertFalse(t.is_outdated(self.snap([])))
        plate = t.Entry(part="p", id="z", stock_type="plate", stock_size="1 x 3 x 7")
        self.assertFalse(t.is_outdated(self.snap([]), plate))


if __name__ == "__main__":
    unittest.main()
