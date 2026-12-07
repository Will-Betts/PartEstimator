"""Faces left as the stock's own surface (stock_faces.py): which stock
leaves which side, and what comes off the finishing.

Pure Python and numpy, so it runs in the light CI environment.
"""
from __future__ import annotations

import unittest

import numpy as np

from partestimator.machining.geometry import cycle_time as ct
from partestimator.machining.geometry import shop
from partestimator.machining.geometry import stock as st
from partestimator.machining.geometry import stock_faces as sf

from .support import prismatic_features
from .test_deep_tune import TABLE

AL = "Aluminum 6061-T6"
ENVELOPE = {"envelope_t_in": 0.5, "envelope_face_t_in2": 40.0,
            "envelope_w_in": 4.0, "envelope_face_w_in2": 6.0,
            "envelope_l_in": 6.0, "envelope_face_l_in2": 4.0,
            "envelope_od_in": 7.2, "envelope_face_od_in2": 0.0}


def estimate(stock, **feats):
    f = prismatic_features(area_analytic_in2=60.0, area_planar_in2=60.0, **ENVELOPE)
    f.update(feats)
    return ct.estimate_cycle_time(f, {"holes": [], "stock": stock}, TABLE, material=AL,
                                  finish_uin=125.0, removal_type="mill",
                                  profile=shop.load_profile())


def minutes(est, name):
    return sum(t.minutes for t in est.terms if t.name == name)


class TestWhichSides(unittest.TestCase):
    def test_recommended_plate_leaves_nothing(self):
        self.assertIsNone(sf.stock_surface(ENVELOPE, st.custom_rectilinear(0.75, 5.0, 7.0)))

    def test_plate_of_the_parts_thickness(self):
        got = sf.stock_surface(ENVELOPE, st.custom_rectilinear(0.5, 5.0, 7.0))
        self.assertEqual(got.planar_in2, 40.0)
        self.assertEqual(got.sides, ["thickness"])
        self.assertIn("40.00 in²", got.text())

    def test_within_the_tolerance_and_in_any_order(self):
        got = sf.stock_surface(ENVELOPE, st.custom_rectilinear(6.004, 0.503, 4.0))
        self.assertEqual(got.sides, ["thickness", "width", "length"])
        self.assertEqual(got.planar_in2, 50.0)
        self.assertIsNone(sf.stock_surface(ENVELOPE, st.custom_rectilinear(0.51, 5.0, 7.0)))

    def test_bar_of_the_parts_od(self):
        feats = {"envelope_od_in": 3.0, "envelope_face_od_in2": 4.7}
        got = sf.stock_surface(feats, st.custom_cylindrical(3.0, 1.5))
        self.assertEqual((got.curved_in2, got.sides), (4.7, ["OD"]))
        self.assertIsNone(sf.stock_surface(feats, st.custom_cylindrical(3.25, 1.5)))

    def test_nothing_to_go_on(self):
        self.assertIsNone(sf.stock_surface({}, st.custom_rectilinear(0.5, 4.0, 6.0)))
        self.assertIsNone(sf.stock_surface(ENVELOPE, None))
        self.assertIsNone(sf.stock_surface(ENVELOPE, st.StockSize(kind="extrusion")))

    def test_lathe_profile(self):
        r = np.array([1.5] * 6 + [1.0] * 4)            # in: 6 stations at the bar's radius
        got = sf.turned_od_left(r, length_in=1.0, r_stock_in=1.5)
        self.assertAlmostEqual(got, 2 * np.pi * 1.5 * 0.6)
        self.assertEqual(sf.turned_od_left(r, 1.0, 1.625), 0.0)
        self.assertEqual(sf.turned_od_left([], 1.0, 1.5), 0.0)


class TestFinishing(unittest.TestCase):
    def test_flat_faces_come_off_planar_finishing(self):
        full = estimate(st.custom_rectilinear(0.75, 5.0, 7.0))
        own = estimate(st.custom_rectilinear(0.5, 5.0, 7.0))
        planar = minutes(full, "Finishing, planar")
        self.assertAlmostEqual(minutes(own, "Finishing, planar"), planar * 20 / 60)
        self.assertEqual(own.stock_surface_in2, 40.0)
        self.assertEqual(full.stock_surface_in2, 0.0)
        self.assertLess(own.door_to_door_minutes, full.door_to_door_minutes)

    def test_with_tool_access_the_standard_area_goes_first(self):
        acc = {"access_checked": 1.0, "access_planar_std_in2": 30.0,
               "access_planar_long_in2": 30.0}
        own = estimate(st.custom_rectilinear(0.5, 5.0, 7.0), **acc)
        full = estimate(st.custom_rectilinear(0.75, 5.0, 7.0), **acc)
        self.assertEqual(minutes(own, "Finishing, planar"), 0.0)
        rate_long = full.terms[[t.name for t in full.terms].index("Finishing, long reach")].rate
        self.assertAlmostEqual(minutes(own, "Finishing, long reach"), 20.0 / rate_long)

    def test_the_bar_od_comes_off_the_walls_then_the_ball(self):
        feats = {"area_analytic_in2": 60.0, "area_planar_in2": 40.0,
                 "envelope_od_in": 3.0, "envelope_face_od_in2": 15.0,
                 "access_checked": 1.0, "access_planar_std_in2": 40.0,
                 "access_wall_std_in2": 10.0}
        bar = estimate(st.custom_cylindrical(3.25, 2.0), **feats)
        own = estimate(st.custom_cylindrical(3.0, 2.0), **feats)
        self.assertEqual(minutes(own, "Finishing, curved walls"), 0.0)
        self.assertGreater(minutes(bar, "Finishing, curved walls"), 0.0)
        ball = minutes(bar, "Finishing, curved")
        self.assertAlmostEqual(minutes(own, "Finishing, curved"), ball * 5.0 / 10.0)
        self.assertEqual(minutes(own, "Finishing, planar"), minutes(bar, "Finishing, planar"))


if __name__ == "__main__":
    unittest.main()
