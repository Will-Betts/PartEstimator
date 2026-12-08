"""Faces left as the stock's own surface: not finished.

A part the same thickness as the plate it is cut from keeps the plate's top
and bottom as they came; a ring with the bar's OD keeps the bar's OD. The
finishing terms price every face of the part, so those faces were charged a
pass that never happens -- and it was the stock chosen, not the part, that
decided whether they are cut.

So it is decided in two steps:

  1. At analysis (stock-independent, so it is captured in the library): the
     part's envelope -- its box dimensions and enclosing diameter -- and the
     area of the part lying ON each side of that envelope: the two box faces
     normal to each box axis (planar), and the enclosing cylinder (curved).
     Measured on the display mesh, so a mesh file gets it too.
  2. At every estimate, against the stock chosen then: a side where the
     stock leaves no more than STOCK_FACE_TOL_IN over the part is the stock
     surface, and its area is not finished.

The recommended stock adds cleanup allowance on every side, so nothing
changes there; sheet (bought to gauge, its faces not machined), a minimum
or custom size, and a bar the part's own diameter are where it applies. An
extrusion is measured when it is placed on the part, from the part's mesh
(extrusions.faces_on_profile): the faces the part shares with the profile.
Edges are untouched: a machined wall meets a stock face at an edge that
still has a burr.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MM_PER_IN = 25.4
MM2_PER_IN2 = MM_PER_IN ** 2

#: Stock no more than this over the part on a side leaves that side as it came.
STOCK_FACE_TOL_IN = 0.005
#: How close (mm) a mesh vertex must lie to the envelope to be on it.
ON_PLANE_MM = 0.02
#: For the enclosing cylinder, which is fitted rather than exact: absolute
#: and relative slack on the radius, and how radial a triangle's normal
#: must be.
ON_CYLINDER_MM = 0.05
ON_CYLINDER_REL = 1e-3
RADIAL_COS = 0.95
#: How far inside the cylinder a triangle's middle may sit (chord sag), as a
#: share of the radius.
CHORD_SAG_REL = 0.01

SIDES = ("t", "w", "l")                    # box axes, shortest first
SIDE_NAMES = {"t": "thickness", "w": "width", "l": "length"}


def _triangle_areas(points: np.ndarray, triangles: np.ndarray):
    a, b, c = (points[triangles[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    return 0.5 * np.linalg.norm(cross, axis=1), cross


def measure(points, triangles, rect=None, cyl=None, turning=None) -> dict:
    """The envelope and the area on it (step 1), as derived features."""
    out: dict = {}
    if points is None or triangles is None or len(triangles) == 0:
        return out
    pts = np.asarray(points, dtype=float)
    tris = np.asarray(triangles, dtype=np.int64)
    areas, cross = _triangle_areas(pts, tris)

    if rect is not None:
        axes = np.asarray(rect.axes, dtype=float)
        ext = np.asarray(rect.extents_mm, dtype=float)
        rel = pts - np.asarray(rect.center_mm, dtype=float)
        for side, i in zip(SIDES, np.argsort(ext)):
            proj = rel @ axes[i]
            half = ext[i] / 2.0
            hi = (proj >= half - ON_PLANE_MM)[tris].all(axis=1)
            lo = (proj <= -half + ON_PLANE_MM)[tris].all(axis=1)
            out[f"envelope_{side}_in"] = float(ext[i]) / MM_PER_IN
            out[f"envelope_face_{side}_in2"] = float(areas[hi | lo].sum()) / MM2_PER_IN2

    axis = _od_axis(cyl, turning)
    if axis is not None:
        p0, d, big = axis
        rel = pts - p0
        radial = rel - np.outer(rel @ d, d)
        r = np.linalg.norm(radial, axis=1)
        if big is None:                            # the fitted cylinder: its own reach
            big = float(r.max())
        tol = ON_CYLINDER_MM + ON_CYLINDER_REL * big
        on = (r >= big - tol)[tris].all(axis=1)
        if on.any():
            # The corners alone are not enough: a flat end of a rectangular
            # part has its corners on the enclosing cylinder too. The middle
            # of the triangle must be on it (less the chord's sag), and its
            # normal must point out from the axis.
            centre = radial[tris].mean(axis=1)
            norm_c = np.linalg.norm(centre, axis=1)
            on &= norm_c >= big * (1.0 - CHORD_SAG_REL) - tol
            norm_n = np.linalg.norm(cross, axis=1)
            ok = on & (norm_c > 0) & (norm_n > 0)
            cos = np.zeros(len(tris))
            cos[ok] = (np.einsum("ij,ij->i", centre[ok], cross[ok])
                       / (norm_c[ok] * norm_n[ok]))
            on &= cos >= RADIAL_COS
        out["envelope_od_in"] = 2.0 * big / MM_PER_IN
        out["envelope_face_od_in2"] = float(areas[on].sum()) / MM2_PER_IN2
    return out


def _od_axis(cyl, turning):
    """(point, unit direction, radius mm or None) of the part's OD: the
    turned profile's axis and diameter when there is one -- it is snapped to
    the part's own cylinders -- else the fitted enclosing cylinder's axis,
    whose radius is then taken from the mesh (the fit is approximate)."""
    if turning is not None and float(getattr(turning, "max_diameter_mm", 0) or 0) > 0:
        p0, d = turning.axis_point_mm, turning.axis_direction
        big = float(turning.max_diameter_mm) / 2.0
    elif cyl is not None and float(getattr(cyl, "radius_mm", 0) or 0) > 0:
        p0, d, big = cyl.axis_point_mm, cyl.axis_direction, None
    else:
        return None
    d = np.asarray(d, dtype=float)
    d = d / (np.linalg.norm(d) or 1.0)
    return np.asarray(p0, dtype=float), d, big


@dataclass
class StockSurface:
    """What of the part is the stock's own surface, for this stock."""
    planar_in2: float = 0.0
    curved_in2: float = 0.0
    sides: list = field(default_factory=list)     # e.g. ["thickness"], ["OD"]

    @property
    def total_in2(self) -> float:
        return self.planar_in2 + self.curved_in2

    def text(self) -> str:
        return (f"{self.total_in2:,.2f} in² left as the stock's own surface "
                f"({' and '.join(self.sides)}: the stock leaves no more than "
                f"{STOCK_FACE_TOL_IN:.3f}\" there), not finished")


def stock_surface(features: dict, stock) -> StockSurface | None:
    """Step 2: the area left as stock for `stock`, or None when there is
    none (or the part was captured before the envelope was measured)."""
    if stock is None:
        return None
    out = StockSurface()
    if getattr(stock, "is_extrusion", False):
        # Measured when the profile was placed on the part (extrusions.py).
        out.planar_in2 = float(getattr(stock, "face_planar_in2", 0.0) or 0.0)
        out.curved_in2 = float(getattr(stock, "face_curved_in2", 0.0) or 0.0)
        out.sides.append("the profile's own faces")
        return out if out.total_in2 > 0 else None
    if getattr(stock, "is_round", False):
        env = float(features.get("envelope_od_in") or 0.0)
        area = float(features.get("envelope_face_od_in2") or 0.0)
        if env > 0 and area > 0 and stock.thickness_or_diameter_in - env <= STOCK_FACE_TOL_IN:
            out.curved_in2 = area
            out.sides.append("OD")
    elif stock.width_in:
        dims = sorted((stock.thickness_or_diameter_in, stock.width_in, stock.length_in))
        for side, have in zip(SIDES, dims):
            env = float(features.get(f"envelope_{side}_in") or 0.0)
            area = float(features.get(f"envelope_face_{side}_in2") or 0.0)
            if env > 0 and area > 0 and have - env <= STOCK_FACE_TOL_IN:
                out.planar_in2 += area
                out.sides.append(SIDE_NAMES[side])
    return out if out.total_in2 > 0 else None


def turned_od_left(profile_r_in, length_in: float, r_stock_in: float) -> float:
    """Lathe: area (in²) of the turned profile at the bar's own radius --
    the stations the bar leaves no more than STOCK_FACE_TOL_IN over."""
    r = np.asarray(profile_r_in, dtype=float)
    if not len(r) or length_in <= 0:
        return 0.0
    dz = length_in / len(r)
    at = (r_stock_in - r) <= STOCK_FACE_TOL_IN / 2.0           # radial: half the diameter
    return float((2.0 * np.pi * r[at] * dz).sum())
