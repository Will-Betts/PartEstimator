"""Standard extrusion profiles as stock: pick one, cut it to length.

The profiles live in `machining/data/extrusions.csv`, one row per size,
defined by shape and nominal dimensions (inches):

  shape        a                b                t              t2
  -----------  ---------------  ---------------  -------------  -------------
  angle        leg 1            leg 2            thickness
  channel      depth (web)      flange width     web thickness  flange thick.
  i_beam       depth            flange width     web thickness  flange thick.
  tee          flange width     overall height   stem thick.    flange thick.
  rect_tube    width            height           wall
  round_tube   OD                                wall
  hex_bar      across flats

plus `fillet_in`, the root fillet in the inside corners (the inside corner
radius of a rectangular tube). Add rows freely; the loader rejects a row
whose dimensions are impossible.

STANDARD PROFILES. `machining/data/standard_extrusions.csv` holds the
aerospace extrusion standards, one row per die (dash number), picked by part
number such as AND10134-1205. The canceled AND101xx drawings and the SAE
AMS101xx standards that replaced them share the same dash numbers, so
AMS10134-1205 finds the same row. Columns `a_in` ... `r_in` map onto the
same fields as above, plus three shapes only the standards use:

  shape        a                b                c              t      t2      r
  -----------  ---------------  ---------------  -------------  -----  ------  -----------
  zee          web height       bottom flange    top flange     thick.
  bulb_angle   leg with bulb    plain leg                       thick.         bulb radius
  bulb_tee     flange width     overall height                  stem   flange  bulb radius

On the other shapes `r_in` is the root fillet. `area_in2` is the area the
standard lists (radii included); it is the area used for stock volume and
weight when given. Every row was checked against the drawings published by
everyspec.com; AND10141's table is not posted there and its rows come from
the aircraftextrusion.com catalog.

THE SECTION is drawn with its root fillets: a quarter circle in every inside
corner between two square faces (the corners a part cut from the profile
cannot reach without machining). Toe and outside-corner radii are not drawn;
they take off a few thousandths. Without a listed area, the area is the
drawn section's, fillets included.

FITTING. With the part's surface points (the app always has them), every
axis of the part's bounding box is tried as the extrusion direction (and,
for round profiles, the axis of the enclosing cylinder). Across each, the
profile is tried every way round -- either side up, either way along the
part's section and in the section's own tightest rectangle as well as the
box's -- and slid to where it holds the most of the part. Where to slide it
is found first by lining the profile's faces up with the part's flat faces
(an off-center tee lines its stem up with the part's stem), then, if that
does not hold the part, by a grid over every place the section can sit,
then refined. It holds the part when 98% of the points lie inside its
section; of the ways that do, the shortest cut wins (the area is fixed, so
that is the least material), then the one whose faces the part shares
most. `pose` picks the next way round when the programmer would rather.

Without points, the check is against the profile's ENVELOPE and a cruder
test: the part's mean section (its volume over its length) has to come out
of the profile material lying inside a window the size of the part's
section.

FACES LEFT AS STOCK. Given the part's mesh, the part's faces lying on the
profile's own faces (within stock_faces.STOCK_FACE_TOL_IN) are measured:
they come as extruded and are not finished.

CUSTOM SIZES. `minimum_profile` gives the smallest profile of a shape that
holds the part -- each leg as long as the part reaches, each wall as thin as
the part allows -- for the programmer to adjust from.

LENGTH, like the L column of ordinary stock:
  minimum      = the part's length along the chosen direction
  recommended  = minimum + 1.00 in for work-holding, up to the next 1/4 in
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from . import stock as stock_mod

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "extrusions.csv"
STANDARD_PATH = Path(__file__).resolve().parents[1] / "data" / "standard_extrusions.csv"
MM_PER_INCH = stock_mod.MM_PER_INCH
FIT_TOL_IN = 1e-3
#: A profile may hold this much less than the part's volume and still pass:
#: real sections carry radii the area may not count.
VOLUME_SLACK = 0.05
CYLINDER_FIT_SLACK = 0.01

#: Shape key -> label shown in the picker, in display order.
SHAPES = {
    "angle": "Angle",
    "channel": "Channel",
    "i_beam": "I-beam",
    "tee": "Tee",
    "rect_tube": "Rectangular / square tube",
    "round_tube": "Round tube",
    "hex_bar": "Hex bar",
    "zee": "Zee",
    "bulb_angle": "Bulb angle",
    "bulb_tee": "Bulb tee",
}
ROUND_SHAPES = ("round_tube",)
BULB_SHAPES = ("bulb_angle", "bulb_tee")
CIRCLE_SEGMENTS = 48
BULB_SEGMENTS = 64     # per full circle: the drawn bulb is within 0.2% of a true one
FILLET_SEGMENTS = 6    # per quarter circle

#: The dimensions a size is entered by, per shape: (field, label).
DIMENSIONS = {
    "angle": (("a", "Leg A"), ("b", "Leg B"), ("t", "Thickness"), ("fillet", "Root fillet")),
    "channel": (("a", "Depth"), ("b", "Flange width"), ("t", "Web"), ("t2", "Flange"),
                ("fillet", "Root fillet")),
    "i_beam": (("a", "Depth"), ("b", "Flange width"), ("t", "Web"), ("t2", "Flange"),
               ("fillet", "Root fillet")),
    "tee": (("a", "Flange width"), ("b", "Height"), ("t", "Stem"), ("t2", "Flange"),
            ("fillet", "Root fillet")),
    "rect_tube": (("a", "Width"), ("b", "Height"), ("t", "Wall"),
                  ("fillet", "Inside corner R")),
    "round_tube": (("a", "OD"), ("t", "Wall")),
    "hex_bar": (("a", "Across flats"),),
    "zee": (("a", "Web height"), ("b", "Bottom flange"), ("c", "Top flange"),
            ("t", "Thickness"), ("fillet", "Root fillet")),
    "bulb_angle": (("a", "Leg with bulb"), ("b", "Plain leg"), ("t", "Thickness"),
                   ("r", "Bulb radius"), ("fillet", "Root fillet")),
    "bulb_tee": (("a", "Flange width"), ("b", "Height"), ("t", "Stem"), ("t2", "Flange"),
                 ("r", "Bulb radius"), ("fillet", "Root fillet")),
}
FILLET_SHAPES = tuple(s for s, dims in DIMENSIONS.items() if any(f == "fillet" for f, _ in dims))

#: Standard -> what it covers. AMS101xx (SAE) replaced AND101xx with the
#: same dash numbers.
STANDARDS = {
    "AND10133": "Angle, equal leg",
    "AND10134": "Angle, unequal leg",
    "AND10135": "Angle, bulb section",
    "AND10136": "Tee",
    "AND10137": "Channel",
    "AND10138": "Zee, equal leg",
    "AND10139": "Zee, unequal leg",
    "AND10140": "I-section",
    "AND10141": "Tee, bulb section",
}


def ams_name(spec: str) -> str:
    """AND10134 -> AMS10134, the SAE standard that superseded it."""
    return "AMS" + spec[3:] if spec.upper().startswith("AND") else spec


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def _g(x: float) -> str:
    """A dimension as short as it reads exactly: 2, 1.5, 0.125."""
    return f"{x:.4f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class ExtrusionProfile:
    name: str
    shape: str
    a: float
    b: float = 0.0
    t: float = 0.0
    t2: float = 0.0
    notes: str = ""
    c: float = 0.0                 # zee: top flange
    r: float = 0.0                 # bulb shapes: bulb radius
    spec: str = ""                 # "AND10134" for a standard profile, else ""
    listed_area_in2: float = 0.0   # the standard's own area, radii included
    custom: bool = False           # from the user's own custom_extrusions.csv
    fillet: float = 0.0            # root fillet (rect tube: inside corner radius)
    sized: bool = False            # a size entered in the stock panel

    @property
    def shape_label(self) -> str:
        return SHAPES.get(self.shape, self.shape)

    @property
    def is_standard(self) -> bool:
        return bool(self.spec)

    @property
    def alias(self) -> str:
        """The same die under the SAE number: AND10134-1205 -> AMS10134-1205."""
        return ams_name(self.name) if self.is_standard else ""

    @property
    def size_text(self) -> str:
        """Nominal size in the standard's own terms, inches."""
        s, f = self.shape, _fmt
        if s in ("zee",):
            return f"{f(self.a)} x {f(self.b)} x {f(self.c)} x {f(self.t)}"
        if s == "bulb_angle":
            return f"{f(self.a)} x {f(self.b)} x {f(self.t)}, R{f(self.r)} bulb"
        if s == "bulb_tee":
            return (f"{f(self.a)} x {f(self.b)}, flange {f(self.t2)}, stem {f(self.t)}, "
                    f"{f(2 * self.r)} bulb")
        if s in ("channel", "i_beam", "tee"):
            if self.sized or abs(self.t - self.t2) > 1e-9:
                return f"{f(self.a)} x {f(self.b)}, web {f(self.t)}, flange {f(self.t2)}"
        if s in ("round_tube",):
            return f"{f(self.a)} OD x {f(self.t)} wall"
        if s in ("hex_bar",):
            return f"{f(self.a)} A/F"
        return f"{f(self.a)} x {f(self.b)} x {f(self.t)}"

    @property
    def fillet_text(self) -> str:
        if self.fillet <= 0:
            return ""
        what = "inside corners" if self.shape == "rect_tube" else "root fillet"
        return f", R{_fmt(self.fillet)} {what}"

    @property
    def key(self) -> str:
        """Identity of the section itself, for matching a saved record."""
        dims = "|".join(_g(getattr(self, f)) for f in ("a", "b", "c", "t", "t2", "r", "fillet"))
        return f"{self.shape}|{self.name}|{dims}"

    def spec_text(self) -> str:
        """A size entered by hand, written so `parse_sized` reads it back:
        'tee a=3 b=1.5 t=0.25 t2=0.25 fillet=0.25'."""
        parts = [self.shape] + [f"{f}={_g(getattr(self, f))}"
                                for f, _label in DIMENSIONS[self.shape] if getattr(self, f)]
        return " ".join(parts)

    @property
    def area_in2(self) -> float:
        """Section area for stock volume: the standard's listed area when
        there is one, else the area of the drawn section."""
        return self.listed_area_in2 or self.section_area_in2

    @property
    def section_area_in2(self) -> float:
        """Area of the section exactly as `outline_loops()` draws it (the
        true circle for round tube)."""
        s = self.shape
        if s == "round_tube":
            return math.pi / 4.0 * (self.a ** 2 - (self.a - 2.0 * self.t) ** 2)
        if s == "hex_bar":
            return math.sqrt(3.0) / 2.0 * self.a ** 2
        loops = self.outline_loops()
        return _shoelace(loops[0]) - sum(_shoelace(lp) for lp in loops[1:])

    @property
    def envelope_in(self) -> tuple[float, float]:
        """Outer size along the profile's x and y (inches)."""
        if self.shape == "round_tube":
            return (self.a, self.a)
        if self.shape == "hex_bar":
            return (2.0 * self.a / math.sqrt(3.0), self.a)   # corners on x
        if self.shape == "zee":
            return (self.b + self.c - self.t, self.a)
        if self.shape == "bulb_angle":
            return (self.a, max(self.b, 2.0 * self.r))
        return (self.a, self.b)

    def describe(self) -> str:
        if self.sized:
            return f"Custom {self.shape_label.lower()} {self.size_text}{self.fillet_text}"
        if self.custom:
            return f"{self.name} (custom) {self.shape_label} {self.size_text}"
        if self.is_standard:
            title = STANDARDS.get(self.spec, self.shape_label)
            return f"{self.name} ({self.alias}) {title} {self.size_text}"
        return f"{self.shape_label} {self.name}"

    # -- fitting -------------------------------------------------------

    def fits_rect(self, c1: float, c2: float, loose: bool = False) -> bool:
        """Does a c1 x c2 rectangle (inches, centered) fit inside the profile's
        envelope, in either orientation?

        `loose` asks only whether the section box could fit at all, for when
        the part's surface points will decide: a round part's box corners
        stick out of a round tube that the part itself fits perfectly.
        """
        tol = FIT_TOL_IN
        if loose and self.shape in ("round_tube", "hex_bar"):
            ex_, ey_ = self.envelope_in
            return max(c1, c2) <= max(ex_, ey_) + tol and min(c1, c2) <= min(ex_, ey_) + tol
        if self.shape == "round_tube":
            return math.hypot(c1, c2) <= self.a + tol
        if self.shape == "hex_bar":
            r = self.a / math.sqrt(3.0)
            for w, h in ((c1, c2), (c2, c1)):
                if h <= self.a + tol and w <= 2.0 * r - h / math.sqrt(3.0) + tol:
                    return True
            return False
        big, small = max(self.envelope_in), min(self.envelope_in)
        return max(c1, c2) <= big + tol and min(c1, c2) <= small + tol

    def section_capacity(self, c1: float, c2: float) -> float:
        """Most profile area (in^2) inside a c1 x c2 window over the section."""
        loops = self.outline_loops()
        ex_, ey_ = (max(abs(x) for x, _ in loops[0]), max(abs(y) for _, y in loops[0]))
        best = 0.0
        for w, h in ((c1, c2), (c2, c1)):
            for x0 in (-ex_, -w / 2.0, ex_ - w):
                for y0 in (-ey_, -h / 2.0, ey_ - h):
                    rect = (x0, y0, x0 + w, y0 + h)
                    area = _clipped_area(loops[0], rect)
                    area -= sum(_clipped_area(lp, rect) for lp in loops[1:])
                    best = max(best, area)
        return best

    def fits_circle(self, d: float) -> bool:
        # The enclosing-cylinder fit can run a little large on a true cylinder.
        tol = max(FIT_TOL_IN, CYLINDER_FIT_SLACK * d)
        if self.shape == "round_tube":
            return d <= self.a + tol
        return d <= min(self.envelope_in) + tol

    # -- drawing -------------------------------------------------------

    def outline_loops(self) -> list[list[tuple[float, float]]]:
        """Closed outline(s) in inches, centered on the envelope: the outer
        loop, then a tube's bore."""
        return self._outline[0]

    @cached_property
    def _outline(self):
        """(loops, flags): flags[k][i] is True where the edge from point i
        to the next is a chord of an arc."""
        loops, flags = self._sharp_outline()
        if self.fillet > 0 and self.shape in FILLET_SHAPES:
            done = [_filleted(lp, fl, self.fillet, hole=k > 0)
                    for k, (lp, fl) in enumerate(zip(loops, flags))]
            loops, flags = [d[0] for d in done], [d[1] for d in done]
        return loops, flags

    def _sharp_outline(self):
        a, b, t, t2 = self.a, self.b, self.t, self.t2
        ha, hb = a / 2.0, b / 2.0
        s = self.shape

        def plain(*loops):
            return list(loops), [[False] * len(lp) for lp in loops]

        if s == "angle":
            return plain([(-ha, -hb), (ha, -hb), (ha, -hb + t), (-ha + t, -hb + t),
                          (-ha + t, hb), (-ha, hb)])
        if s == "channel":
            return plain([(-ha, -hb), (ha, -hb), (ha, hb), (ha - t2, hb), (ha - t2, -hb + t),
                          (-ha + t2, -hb + t), (-ha + t2, hb), (-ha, hb)])
        if s == "i_beam":
            ht = t / 2.0
            return plain([(-ha, -hb), (-ha + t2, -hb), (-ha + t2, -ht), (ha - t2, -ht),
                          (ha - t2, -hb), (ha, -hb), (ha, hb), (ha - t2, hb), (ha - t2, ht),
                          (-ha + t2, ht), (-ha + t2, hb), (-ha, hb)])
        if s == "tee":
            ht = t / 2.0
            return plain([(-ht, -hb), (ht, -hb), (ht, hb - t2), (ha, hb - t2), (ha, hb),
                          (-ha, hb), (-ha, hb - t2), (-ht, hb - t2)])
        if s == "rect_tube":
            return plain(_rect(ha, hb), _rect(ha - t, hb - t))
        if s == "round_tube":
            outer, inner = _circle(ha), _circle(ha - t)
            return [outer, inner], [[True] * len(outer), [True] * len(inner)]
        if s == "hex_bar":
            r = a / math.sqrt(3.0)
            return plain([(r * math.cos(k * math.pi / 3.0), r * math.sin(k * math.pi / 3.0))
                          for k in range(6)])
        if s == "zee":
            # Web up the middle, bottom flange to +x, top flange to -x.
            c = self.c
            pts = [(0.0, 0.0), (b, 0.0), (b, t), (t, t), (t, a), (t - c, a),
                   (t - c, a - t), (0.0, a - t)]
            return plain(_centered(pts))
        if s == "bulb_angle":
            pts, fl = _bulb_angle(a, b, t, self.r)
            return [_centered(pts)], [fl]
        if s == "bulb_tee":
            pts, fl = _bulb_tee(a, b, t, t2, self.r)
            return [_centered(pts)], [fl]
        raise ValueError(f"unknown extrusion shape {s!r}")

    @cached_property
    def segments(self):
        """Every edge of the drawn section as arrays: start (S, 2), end
        (S, 2), the unit normal pointing away from the metal (S, 2) and
        whether the edge is part of an arc (S,)."""
        loops, flags = self._outline
        starts, ends, normals, curved = [], [], [], []
        for k, (loop, fl) in enumerate(zip(loops, flags)):
            pts = np.asarray(loop, dtype=float)
            nxt = np.roll(pts, -1, axis=0)
            ccw = _signed_area(loop) > 0
            outer = k == 0
            for i in range(len(pts)):
                d = nxt[i] - pts[i]
                n = float(np.hypot(*d))
                if n < 1e-12:
                    continue
                right = np.array([d[1], -d[0]]) / n
                # Away from the metal: right of an anticlockwise outer loop,
                # left of an anticlockwise bore.
                normals.append(right if ccw == outer else -right)
                starts.append(pts[i])
                ends.append(nxt[i])
                curved.append(bool(fl[i]))
        return (np.asarray(starts), np.asarray(ends), np.asarray(normals),
                np.asarray(curved, dtype=bool))


def _signed_area(poly) -> float:
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1])) / 2.0


def _shoelace(poly) -> float:
    return abs(_signed_area(list(poly)))


def _filleted(loop, flags, r: float, hole: bool):
    """Round every inside corner of the metal between two square faces with a
    radius-`r` quarter circle (less where an edge is too short for it)."""
    n = len(loop)
    sign = 1.0 if _signed_area(loop) > 0 else -1.0
    out, out_fl = [], []
    for k in range(n):
        p, c, q = (np.asarray(loop[i], dtype=float) for i in (k - 1, k, (k + 1) % n))
        e1, e2 = c - p, q - c
        l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
        cross = float(e1[0] * e2[1] - e1[1] * e2[0])
        square = (l1 > 1e-12 and l2 > 1e-12 and abs(float(e1 @ e2)) < 1e-12 * l1 * l2 + 1e-15
                  and min(abs(e1[0]), abs(e1[1])) < 1e-12 and min(abs(e2[0]), abs(e2[1])) < 1e-12)
        # A corner inside the metal: a right turn going round an outer loop
        # anticlockwise, a left turn round a bore.
        inside = (cross * sign < 0) != hole
        rr = min(r, l1 / 2.0, l2 / 2.0)
        if not (square and inside and rr > 1e-9):
            out.append(tuple(c))
            out_fl.append(flags[k])
            continue
        a, b = -e1 / l1, e2 / l2
        o = c + rr * (a + b)
        for i in range(FILLET_SEGMENTS + 1):
            phi = 0.5 * math.pi * i / FILLET_SEGMENTS
            pt = o - rr * (b * math.cos(phi) + a * math.sin(phi))
            # The edge leaving it: a chord of the arc, then the corner's own.
            flag = True if i < FILLET_SEGMENTS else flags[k]
            if out and math.hypot(pt[0] - out[-1][0], pt[1] - out[-1][1]) < 1e-12:
                out_fl[-1] = flag           # two fillets meeting: one point
                continue
            out.append((float(pt[0]), float(pt[1])))
            out_fl.append(flag)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < 1e-12:
        out.pop()
        out_fl.pop()
    return out, out_fl


def _clipped_area(poly, rect) -> float:
    """Area of `poly` inside an axis-aligned rectangle (Sutherland-Hodgman;
    correct in area for a concave polygon against a convex window)."""
    x0, y0, x1, y1 = rect
    edges = ((lambda p: p[0] >= x0, lambda a, b: _cut_x(a, b, x0)),
             (lambda p: p[0] <= x1, lambda a, b: _cut_x(a, b, x1)),
             (lambda p: p[1] >= y0, lambda a, b: _cut_y(a, b, y0)),
             (lambda p: p[1] <= y1, lambda a, b: _cut_y(a, b, y1)))
    out = list(poly)
    for inside, cut in edges:
        if not out:
            return 0.0
        src, out = out, []
        for k, cur in enumerate(src):
            prev = src[k - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(cut(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cut(prev, cur))
    return _shoelace(out) if len(out) >= 3 else 0.0


def _cut_x(a, b, x):
    t = (x - a[0]) / (b[0] - a[0])
    return (x, a[1] + t * (b[1] - a[1]))


def _cut_y(a, b, y):
    t = (y - a[1]) / (b[1] - a[1])
    return (a[0] + t * (b[0] - a[0]), y)


def _rect(hx: float, hy: float) -> list[tuple[float, float]]:
    return [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]


def _circle(r: float) -> list[tuple[float, float]]:
    return [(r * math.cos(2 * math.pi * k / CIRCLE_SEGMENTS),
             r * math.sin(2 * math.pi * k / CIRCLE_SEGMENTS)) for k in range(CIRCLE_SEGMENTS)]


def _centered(pts) -> list[tuple[float, float]]:
    """Shift an outline so its bounding box is centered on the origin."""
    xs, ys = [x for x, _ in pts], [y for _, y in pts]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    return [(x - cx, y - cy) for x, y in pts]


def _arc(cx, cy, r, start, end, segments: int = BULB_SEGMENTS):
    """Points along a circle from angle `start` to `end` (radians, CCW,
    end > start), both ends included, and every quarter point between so
    the drawn bulb reaches the envelope exactly."""
    n = max(2, int(math.ceil(segments * (end - start) / (2.0 * math.pi))))
    angles = {start + (end - start) * k / n for k in range(n + 1)}
    q = math.ceil(start / (math.pi / 2.0))
    while q * math.pi / 2.0 < end:
        angles.add(q * math.pi / 2.0)
        q += 1
    return [(cx + r * math.cos(th), cy + r * math.sin(th)) for th in sorted(angles)]


def _bulb_angle(a, b, t, r):
    """AND10135: the A leg along +x with a round bulb of radius r on its
    inner face at the toe, tangent to the toe and the leg's outer face.
    Heel at the origin, B leg up +y."""
    cx, cy = a - r, r
    # The leg runs square to the toe; the bulb rises off its inner face
    # (y = t), crossing it on the toe side and again on the heel side.
    half = math.asin((r - t) / r)
    arc = _arc(cx, cy, r, -half, math.pi + half)
    pts = [(0.0, 0.0), (a, 0.0), (a, t)] + arc + [(t, t), (t, b), (0.0, b)]
    return pts, [False] * 3 + [True] * (len(arc) - 1) + [False] * 4


def _bulb_tee(a, b, t, t2, r):
    """AND10141: flange across the top, stem down the middle, and a round
    bulb of radius r on the stem's tip, flush with the stem's +x face."""
    ht = t / 2.0
    cx, cy = ht - r, r
    # The stem's -x face meets the bulb on its upper side.
    start = math.acos((r - t) / r)
    arc = _arc(cx, cy, r, start, 2.0 * math.pi)[:-1]
    pts = [(ht, r), (ht, b - t2), (a / 2.0, b - t2), (a / 2.0, b), (-a / 2.0, b),
           (-a / 2.0, b - t2), (-ht, b - t2)] + arc
    return pts, [False] * 7 + [True] * len(arc)


def validate(p: ExtrusionProfile) -> None:
    """Raise ValueError if the dimensions cannot describe a real section."""
    if p.shape not in SHAPES:
        raise ValueError(f"{p.name}: unknown shape {p.shape!r}")
    if p.a <= 0:
        raise ValueError(f"{p.name}: a must be positive")
    needs_b = p.shape not in ("round_tube", "hex_bar")
    if needs_b and p.b <= 0:
        raise ValueError(f"{p.name}: b must be positive")
    if p.shape in ("angle", "channel", "i_beam", "tee", "rect_tube", "round_tube",
                   "zee", "bulb_angle", "bulb_tee") and p.t <= 0:
        raise ValueError(f"{p.name}: t must be positive")
    if p.shape in ("channel", "i_beam", "tee", "bulb_tee") and p.t2 <= 0:
        raise ValueError(f"{p.name}: t2 must be positive")
    if p.shape == "zee" and p.c <= 0:
        raise ValueError(f"{p.name}: c must be positive")
    if p.shape in BULB_SHAPES and p.r <= 0:
        raise ValueError(f"{p.name}: r (bulb radius) must be positive")
    if p.fillet < 0:
        raise ValueError(f"{p.name}: the fillet cannot be negative")
    checks = {
        "angle": p.t < min(p.a, p.b),
        "channel": p.t < p.b and 2 * p.t2 < p.a,
        "i_beam": p.t < p.b and 2 * p.t2 < p.a,
        "tee": p.t < p.a and p.t2 < p.b,
        "rect_tube": 2 * p.t < min(p.a, p.b),
        "round_tube": 2 * p.t < p.a,
        "zee": p.t < min(p.b, p.c) and 2 * p.t < p.a,
        # The bulb is thicker than the leg and clear of the other leg.
        "bulb_angle": p.t < 2 * p.r and p.t < p.b and p.t + 2 * p.r < p.a,
        "bulb_tee": (p.t < 2 * p.r and p.t2 + 2 * p.r < p.b
                     and 2 * p.r - p.t / 2 <= p.a / 2),
    }
    if not checks.get(p.shape, True):
        raise ValueError(f"{p.name}: wall or flange is too thick for the section")


def _num(v) -> float:
    v = (v or "").strip()
    return float(v) if v else 0.0


def _fillet_and_bulb(shape: str, row) -> tuple[float, float]:
    """(fillet, bulb radius) from a row: `r_in` is the bulb on a bulb shape
    and the root fillet on any other; `fillet_in` wins when given."""
    r = _num(row.get("r_in"))
    fillet = _num(row.get("fillet_in"))
    if shape in BULB_SHAPES:
        return fillet, r
    return (fillet or r), 0.0


@lru_cache(maxsize=4)
def load_catalog(path: str | None = None) -> tuple[ExtrusionProfile, ...]:
    """The general catalog: nominal commercial sizes, by shape."""
    p = Path(path) if path else DATA_PATH
    out = []
    with p.open("r", newline="", encoding="utf-8") as fh:
        rows = (r for r in csv.DictReader(fh) if (r.get("name") or "").strip()
                and not r["name"].lstrip().startswith("#"))
        for row in rows:
            shape = row["shape"].strip()
            fillet, _r = _fillet_and_bulb(shape, row)
            prof = ExtrusionProfile(
                name=row["name"].strip(), shape=shape,
                a=_num(row.get("a_in")), b=_num(row.get("b_in")),
                t=_num(row.get("t_in")), t2=_num(row.get("t2_in")), fillet=fillet,
                notes=(row.get("notes") or "").strip())
            validate(prof)
            out.append(prof)
    keys = [(q.shape, q.name) for q in out]
    if len(set(keys)) != len(keys):
        raise ValueError("extrusions.csv has a duplicate shape + name")
    return tuple(out)


@lru_cache(maxsize=4)
def load_standard(path: str | None = None) -> tuple[ExtrusionProfile, ...]:
    """The AND / AMS standard profiles, named by part number (AND10134-1205)."""
    p = Path(path) if path else STANDARD_PATH
    out = []
    with p.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            spec = (row.get("spec") or "").strip().upper()
            if not spec or spec.startswith("#"):
                continue
            source = (row.get("source") or "").strip()
            shape = row["shape"].strip()
            fillet, bulb = _fillet_and_bulb(shape, row)
            prof = ExtrusionProfile(
                name=f"{spec}-{row['dash'].strip()}", shape=shape,
                a=_num(row.get("a_in")), b=_num(row.get("b_in")), c=_num(row.get("c_in")),
                t=_num(row.get("t_in")), t2=_num(row.get("t2_in")), r=bulb, fillet=fillet,
                listed_area_in2=_num(row.get("area_in2")), spec=spec,
                notes=f"{source}. Verify against the current SAE AMS revision.")
            validate(prof)
            out.append(prof)
    names = [q.name for q in out]
    if len(set(names)) != len(names):
        raise ValueError("standard_extrusions.csv has a duplicate part number")
    return tuple(out)


# ---------------------------------------------------------------------------
# sizes entered by hand
# ---------------------------------------------------------------------------


def sized_profile(shape: str, **dims) -> ExtrusionProfile:
    """A profile of `shape` at the given dimensions (inches), as entered in
    the stock panel. Raises ValueError for an impossible one."""
    if shape not in DIMENSIONS:
        raise ValueError(f"unknown extrusion shape {shape!r}")
    allowed = {f for f, _label in DIMENSIONS[shape]}
    vals = {f: float(v) for f, v in dims.items() if f in allowed and v is not None}
    prof = ExtrusionProfile(name="", shape=shape, sized=True, **vals)
    prof = replace(prof, name=f"Custom {prof.size_text}{prof.fillet_text}")
    validate(prof)
    return prof


_SIZED = re.compile(r"^\s*([a-z_]+)((?:\s+[a-z0-9]+\s*=\s*[0-9.]+)+)\s*$", re.IGNORECASE)


def parse_sized(text: str) -> ExtrusionProfile | None:
    """The profile `spec_text` wrote ('angle a=2 b=1.5 t=0.125 fillet=0.125'),
    or None when the text is not of that form. Raises ValueError for one
    that is, but cannot be a section."""
    m = _SIZED.match(text or "")
    if not m or m.group(1).lower() not in DIMENSIONS:
        return None
    dims = {k.lower(): float(v) for k, v in re.findall(r"([a-z0-9]+)\s*=\s*([0-9.]+)",
                                                       m.group(2), re.IGNORECASE)}
    return sized_profile(m.group(1).lower(), **dims)


# ---------------------------------------------------------------------------
# the user's own library
# ---------------------------------------------------------------------------

#: The user's own profiles: in the shop folder with settings.json and the
#: tuning library, so copying that one folder carries them over.
def _custom_default() -> Path:
    from partestimator.shopdir import shop_path

    return shop_path("custom_extrusions.csv")


CUSTOM_PATH = _custom_default()
CUSTOM_COLUMNS = ("name", "shape", "a_in", "b_in", "c_in", "t_in", "t2_in", "r_in",
                  "area_in2", "notes", "fillet_in")

CUSTOM_TEMPLATE = """\
# Custom extrusion library: your own dies and supplier sizes, offered beside
# the built-in catalog and the AND / AMS standards. One row per profile,
# dimensions in inches. Lines starting with # are ignored. A size entered in
# the stock panel ("Custom size", then "Save to library") is added here.
#
#   shape        a              b               c            t      t2      r
#   angle        leg 1          leg 2                        thick.
#   channel      depth (web)    flange width                 web    flange
#   i_beam       depth          flange width                 web    flange
#   tee          flange width   overall height               stem   flange
#   rect_tube    width          height                       wall
#   round_tube   OD                                          wall
#   hex_bar      across flats
#   zee          web height     bottom flange   top flange   thick.
#   bulb_angle   leg with bulb  plain leg                    thick.         bulb radius
#   bulb_tee     flange width   overall height               stem   flange  bulb radius
#
# fillet_in is the root fillet in the inside corners (a rectangular tube's
# inside corner radius); on shapes without a bulb, r_in is read as the fillet
# too. area_in2 is optional: give the drawing's area (radii included) and
# stock weight uses it; leave it blank and the drawn section is used.
# A row the tool cannot read is skipped and reported under the stock panel.
# Keep the header line below; add your rows after it.
name,shape,a_in,b_in,c_in,t_in,t2_in,r_in,area_in2,notes,fillet_in
# Examples (remove the # to use):
# ACME-2210,angle,2.000,1.500,,0.125,,,,ACME 2 x 1-1/2 x 1/8 angle,0.125
# DIE-0457,bulb_tee,1.750,1.125,,0.060,0.070,0.109,0.205,Supplier drawing D-0457,
"""


@dataclass(frozen=True)
class CustomLibrary:
    path: Path
    profiles: tuple[ExtrusionProfile, ...] = ()
    errors: tuple[str, ...] = ()      # "line 7: ...", one per row skipped

    @property
    def exists(self) -> bool:
        return self.path.is_file()


_custom: CustomLibrary | None = None


def custom_library(reload: bool = False) -> CustomLibrary:
    """The user's library, read once and kept until `reload`."""
    global _custom
    if reload or _custom is None or _custom.path != CUSTOM_PATH:
        _custom = read_custom(CUSTOM_PATH)
    return _custom


def _data_lines(text: str):
    return [(n, ln) for n, ln in enumerate(text.splitlines(), 1)
            if ln.strip() and not ln.lstrip().startswith("#")]


def read_custom(path: Path) -> CustomLibrary:
    """Read a custom library file. Never raises for what is in it: a row
    that cannot be used is skipped and described in `errors`, because a
    typo in a file the user edits by hand must not stop the tool."""
    path = Path(path)
    if not path.is_file():
        return CustomLibrary(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        return CustomLibrary(path, errors=(f"cannot read the file: {exc}",))
    # Keep line numbers while dropping comments and blank lines.
    lines = _data_lines(text)
    if not lines:
        return CustomLibrary(path)
    header = next(csv.reader([lines[0][1]]))
    header = [h.strip().lower() for h in header]
    missing = [c for c in ("name", "shape", "a_in") if c not in header]
    if missing:
        return CustomLibrary(path, errors=(
            f"line {lines[0][0]}: the header needs the columns {', '.join(missing)}",))
    builtin = {(p.shape, p.name) for p in load_catalog() + load_standard()}
    seen: set[tuple[str, str]] = set()
    out, errors = [], []
    for n, ln in lines[1:]:
        row = dict(zip(header, (v.strip() for v in next(csv.reader([ln])))))
        try:
            name, shape = row.get("name", ""), row.get("shape", "").lower()
            if not name:
                raise ValueError("no name")
            fillet, bulb = _fillet_and_bulb(shape, row)
            prof = ExtrusionProfile(
                name=name, shape=shape,
                a=_num(row.get("a_in")), b=_num(row.get("b_in")), c=_num(row.get("c_in")),
                t=_num(row.get("t_in")), t2=_num(row.get("t2_in")), r=bulb, fillet=fillet,
                listed_area_in2=_num(row.get("area_in2")),
                notes=row.get("notes", ""), custom=True)
            validate(prof)
            if (shape, name) in builtin:
                raise ValueError(f"{name}: already a built-in {SHAPES[shape].lower()}; "
                                 f"give it another name")
            if (shape, name) in seen:
                raise ValueError(f"{name}: listed twice")
            if prof.listed_area_in2 < 0:
                raise ValueError(f"{name}: area_in2 cannot be negative")
        except ValueError as exc:
            errors.append(f"line {n}: {exc}")
            continue
        seen.add((shape, name))
        out.append(prof)
    return CustomLibrary(path, tuple(out), tuple(errors))


def ensure_custom_file(path: Path | None = None) -> Path:
    """Create the custom library from the template if there is none yet."""
    path = Path(path) if path else CUSTOM_PATH
    if not path.exists():
        path.write_text(CUSTOM_TEMPLATE, encoding="utf-8")
    return path


def add_to_custom(profile: ExtrusionProfile, name: str, notes: str = "",
                  path: Path | None = None) -> ExtrusionProfile:
    """Write a size entered by hand into the custom library under `name`
    and return it as the library now holds it. Raises ValueError when the
    name is empty or taken, OSError when the file cannot be written."""
    name = (name or "").strip()
    if not name or "," in name or '"' in name:
        raise ValueError("give the profile a name without commas or quotes")
    path = ensure_custom_file(path)
    lib = read_custom(path)
    taken = {(p.shape, p.name) for p in lib.profiles + load_catalog() + load_standard()}
    if (profile.shape, name) in taken:
        raise ValueError(f"there is already a {profile.shape_label.lower()} called {name}")
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    data = _data_lines(text)
    if data:
        hdr_no = data[0][0] - 1
        header = [h.strip().lower() for h in next(csv.reader([lines[hdr_no]]))]
        if "fillet_in" not in header:
            # An older file: give it the column.
            lines[hdr_no] = lines[hdr_no].rstrip() + ",fillet_in"
            header.append("fillet_in")
    else:
        lines.append(",".join(CUSTOM_COLUMNS))
        header = list(CUSTOM_COLUMNS)
    values = {"name": name, "shape": profile.shape, "notes": notes.replace(",", ";"),
              "a_in": _g(profile.a), "b_in": _g(profile.b) if profile.b else "",
              "c_in": _g(profile.c) if profile.c else "",
              "t_in": _g(profile.t) if profile.t else "",
              "t2_in": _g(profile.t2) if profile.t2 else "",
              "r_in": _g(profile.r) if profile.r else "",
              "fillet_in": _g(profile.fillet) if profile.fillet else "",
              "area_in2": _g(profile.listed_area_in2) if profile.listed_area_in2 else ""}
    lines.append(",".join(values.get(h, "") for h in header))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    custom_library(reload=True)
    found = next((p for p in read_custom(path).profiles
                  if p.shape == profile.shape and p.name == name), None)
    if found is None:
        raise ValueError(f"{name} could not be read back from {path.name}")
    return found


def load_profiles() -> tuple[ExtrusionProfile, ...]:
    """Every profile the tool offers: the catalog, the standards, then the
    user's own library."""
    return load_catalog() + load_standard() + custom_library().profiles


def find(shape: str, name: str) -> ExtrusionProfile | None:
    return next((p for p in load_profiles() if p.shape == shape and p.name == name), None)


_PART_NUMBER = re.compile(r"^\s*(AND|AMS)\s*-?\s*(\d{5})\s*-?\s*(\d{4})\s*$", re.IGNORECASE)


def find_part_number(text: str) -> ExtrusionProfile | None:
    """A standard profile by part number, written either way and loosely:
    "AND10134-1205", "AMS10134-1205", "and 10134 1205"."""
    m = _PART_NUMBER.match(text or "")
    if not m:
        return None
    name = f"AND{m.group(2)}-{m.group(3)}"
    return next((p for p in load_standard() if p.name == name), None)


# ---------------------------------------------------------------------------
# fitting a profile to a part
# ---------------------------------------------------------------------------

#: With the part's surface points to hand, a profile holds the part when at
#: least this share of them lies inside its section (within INSIDE_TOL_IN of
#: the outline counts: the part's own faces sit exactly on it).
INSIDE_FRACTION = 0.98
INSIDE_TOL_IN = 0.01
#: A point this close to the outline is on the profile's own face.
ON_FACE_TOL_IN = 0.005
MAX_POINTS = 1500
COARSE_POINTS = 128
#: The coarse screen looks points up in a picture of the section this many
#: cells across.
RASTER_CELLS = 80
#: Where to try sliding the section: at most this many places along each
#: way from lining faces up, and a grid this many across when they fail.
MAX_OFFSETS = 24
GRID_STEPS = 25
#: How many ways round "next fit" steps through when none holds the part.
MAX_POSES = 8

#: An extrusion is only picked for a part on its own when the part reaches
#: across the profile's whole outline: within this much of the envelope in
#: both directions (whichever allowance is larger). A flat part fits inside
#: one leg of an angle, but nobody buys an angle to make a flat part.
FILL_SHORT_IN = 0.125
FILL_SHORT_FRACTION = 0.10
#: Solid bars have no legs to leave empty: the least-material one that
#: holds the part is already the right buy, so they skip the fill check.
SOLID_SHAPES = ("hex_bar",)
#: Never picked on their own: a part is only opened on one, or offered one
#: when Extrusion is chosen, by hand. A nearly square part fits a hex bar
#: with less material than plate (a plate carries a side allowance, the bar
#: is just big enough), yet nobody turns a square block from hex; and there is
#: no reliable sign in the shape that hex is what the part is drawn round.
NOT_AUTO_SHAPES = ("hex_bar",)


def auto_profiles(profiles):
    """`profiles` without the shapes never picked on their own."""
    return tuple(p for p in profiles if p.shape not in NOT_AUTO_SHAPES)


@dataclass
class _Candidate:
    fits: bool                    # section box inside the profile's envelope
    length_in: float
    center_mm: np.ndarray
    d: np.ndarray                 # extrusion direction
    u: np.ndarray                 # profile x
    v: np.ndarray                 # profile y
    section_in: tuple[float, float]   # part's section box along u, v
    inside: float | None = None   # share of the part's points inside the section
    on_face: float = 0.0          # share of them on the profile's own faces

    @property
    def placement(self):
        return (tuple(float(x) for x in self.center_mm), tuple(float(x) for x in self.d),
                tuple(float(x) for x in self.u), tuple(float(x) for x in self.v))


def _unit(v) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(a))
    return a / n if n else a


def _any_perpendicular(d: np.ndarray) -> np.ndarray:
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return _unit(ref - float(ref @ d) * d)


def _point_stats(loops, xy: np.ndarray, tol: float = INSIDE_TOL_IN,
                 on_tol: float = ON_FACE_TOL_IN):
    """(inside, on) boolean arrays: points inside the section (even-odd over
    all loops, so a tube's bore is outside) or within `tol` of its outline;
    points within `on_tol` of the outline."""
    n = len(xy)
    inside = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    if n == 0:
        return inside, inside.copy()
    x, y = xy[:, :1], xy[:, 1:2]
    for loop in loops:
        a = np.asarray(loop, dtype=float)
        b = np.roll(a, -1, axis=0)
        ax, ay, bx, by = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
        crosses = ((ay > y) != (by > y)) & (
            x < (bx - ax) * (y - ay) / np.where(by == ay, 1e-300, by - ay) + ax)
        inside ^= (np.count_nonzero(crosses, axis=1) % 2).astype(bool)
        ex, ey = bx - ax, by - ay
        L2 = np.where(ex * ex + ey * ey == 0, 1e-300, ex * ex + ey * ey)
        t = np.clip(((x - ax) * ex + (y - ay) * ey) / L2, 0.0, 1.0)
        dist2 = (x - (ax + t * ex)) ** 2 + (y - (ay + t * ey)) ** 2
        best = np.minimum(best, dist2.min(axis=1))
    return inside | (best <= tol * tol), best <= on_tol * on_tol


def _inside_fraction(loops, xy: np.ndarray, tol: float = INSIDE_TOL_IN) -> float:
    """Share of 2D points inside the section, counting points within `tol`
    of the outline."""
    if len(xy) == 0:
        return 1.0
    return float(np.count_nonzero(_point_stats(loops, xy, tol)[0])) / len(xy)


@lru_cache(maxsize=256)
def _raster(profile: ExtrusionProfile):
    """A picture of the section for the coarse screen: (x0, y0, cell, grid),
    grid[iy, ix] True where the cell's center is in the metal, the outline
    widened by the inside tolerance and most of a cell."""
    loops = profile.outline_loops()
    allp = np.vstack([np.asarray(lp, dtype=float) for lp in loops])
    span = float((allp.max(axis=0) - allp.min(axis=0)).max())
    cell = span / RASTER_CELLS
    margin = INSIDE_TOL_IN + 2.0 * cell
    x0, y0 = allp.min(axis=0) - margin
    x1, y1 = allp.max(axis=0) + margin
    nx, ny = int(math.ceil((x1 - x0) / cell)), int(math.ceil((y1 - y0) / cell))
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * cell, y0 + (np.arange(ny) + 0.5) * cell)
    pts = np.column_stack((gx.ravel(), gy.ravel()))
    grid = np.zeros(len(pts), dtype=bool)
    for k in range(0, len(pts), 8192):
        grid[k:k + 8192] = _point_stats(loops, pts[k:k + 8192],
                                        tol=INSIDE_TOL_IN + 0.75 * cell)[0]
    return float(x0), float(y0), float(cell), grid.reshape(ny, nx)


def _raster_hits(ras, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    x0, y0, cell, grid = ras
    ix = np.floor((X - x0) / cell).astype(np.int64)
    iy = np.floor((Y - y0) / cell).astype(np.int64)
    ok = (ix >= 0) & (ix < grid.shape[1]) & (iy >= 0) & (iy < grid.shape[0])
    out = np.zeros(X.shape, dtype=bool)
    out[ok] = grid[iy[ok], ix[ok]]
    return out


@lru_cache(maxsize=256)
def _edge_positions(profile: ExtrusionProfile):
    """(xs, ys): where the section's square faces lie across x and along y."""
    starts, ends, _n, curved = profile.segments
    xs, ys = [], []
    for (ax, ay), (bx, by), c in zip(starts, ends, curved):
        if c:
            continue
        if abs(ax - bx) < 1e-9:
            xs.append(float(ax))
        elif abs(ay - by) < 1e-9:
            ys.append(float(ay))
    return tuple(_dedupe(xs)), tuple(_dedupe(ys))


def _dedupe(vals, tol: float = 5e-4) -> list[float]:
    out: list[float] = []
    for v in vals:
        if all(abs(v - w) > tol for w in out):
            out.append(float(v))
    return out


def _face_positions(vals: np.ndarray, top: int = 8) -> list[float]:
    """Where the part has flat faces square to this direction: coordinates
    many of its points share."""
    if len(vals) == 0:
        return []
    q = np.round(vals / 1e-3).astype(np.int64)
    uniq, inv, counts = np.unique(q, return_inverse=True, return_counts=True)
    floor = max(3, int(0.01 * len(vals)))
    picks = [k for k in np.argsort(-counts, kind="stable")[:top] if counts[k] >= floor]
    return [float(vals[inv == k].mean()) for k in picks]


def _axis_offsets(vals: np.ndarray, lo: float, hi: float, half: float, edges) -> list[float]:
    """Where to try the profile's center along one way: centered, flush with
    either side, and every place that lines a face of the profile up with a
    flat face of the part."""
    first, last = hi - half - FIT_TOL_IN, lo + half + FIT_TOL_IN
    if first > last:
        return [(lo + hi) / 2.0]
    out = [(lo + hi) / 2.0, hi - half, lo + half]
    for f in _face_positions(vals):
        out.extend(f - e for e in edges)
    out = [min(max(o, first), last) for o in out]
    return _dedupe(out)[:MAX_OFFSETS]


def _hull(xy: np.ndarray) -> np.ndarray:
    """Convex hull (Andrew's monotone chain), anticlockwise."""
    pts = np.unique(np.round(xy, 9), axis=0)
    if len(pts) < 3:
        return pts

    def half(points):
        out = []
        for p in points:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(pts[::-1])
    return np.asarray(lower[:-1] + upper[:-1])


def _tightest_turn(xy: np.ndarray) -> float:
    """Angle (radians) to turn the section's axes by to get its smallest
    enclosing rectangle."""
    h = _hull(xy)
    if len(h) < 3:
        return 0.0
    edges = np.roll(h, -1, axis=0) - h
    best, best_area = 0.0, None
    for th in np.unique(np.round(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2), 9)):
        c, s = math.cos(th), math.sin(th)
        x, y = h @ np.array([c, s]), h @ np.array([-s, c])
        area = float((x.max() - x.min()) * (y.max() - y.min()))
        if best_area is None or area < best_area - 1e-12:
            best, best_area = float(th), area
    return best


_turns: dict = {}


def _frames(rel: np.ndarray, fu: np.ndarray, fv: np.ndarray):
    """The section's axes as given, and its tightest rectangle's when that
    is turned from them."""
    out = [(fu, fv)]
    key = (hash(rel.tobytes()), tuple(np.round(fu, 12)), tuple(np.round(fv, 12)))
    th = _turns.get(key)
    if th is None:
        # The same part is tried against many profiles: work it out once.
        if len(_turns) > 64:
            _turns.clear()
        th = _turns[key] = _tightest_turn(np.column_stack((rel @ fu, rel @ fv)))
    turn = min(th, math.pi / 2 - th)
    if turn > math.radians(0.5):
        c, s = math.cos(th), math.sin(th)
        out.append((c * fu + s * fv, -s * fu + c * fv))
    return out


def _refine(loops, xy: np.ndarray, ox: float, oy: float, frac: float, bounds, step: float):
    """Slide the section about (ox, oy) while it holds more of the points."""
    (x0, x1), (y0, y1) = bounds
    moves = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
    evals = 0
    while step >= 2.5e-4 and evals < 240 and frac < 1.0:
        for dx, dy in moves:
            nx = min(max(ox + dx * step, x0), x1)
            ny = min(max(oy + dy * step, y0), y1)
            f = _inside_fraction(loops, xy - (nx, ny))
            evals += 1
            if f > frac + 1e-12:
                ox, oy, frac = nx, ny, f
                break
        else:
            step /= 2.0
    return ox, oy, frac


def _poses(profile: ExtrusionProfile, pts_mm: np.ndarray, center_mm: np.ndarray,
           d: np.ndarray, fu: np.ndarray, fv: np.ndarray, length_in: float):
    """The profile every way round across the part, each slid to where it
    holds the most of it (see the module notes)."""
    rel = (pts_mm - center_mm) / MM_PER_INCH
    loops = profile.outline_loops()
    ex_, ey_ = profile.envelope_in
    hx, hy = ex_ / 2.0, ey_ / 2.0
    ras = _raster(profile)
    edges_x, edges_y = _edge_positions(profile)
    stride = max(1, len(rel) // COARSE_POINTS)
    screened = []
    for a0, b0 in _frames(rel, fu, fv):
        for a, b in ((a0, b0), (b0, a0)):
            for su in (1.0, -1.0):
                for sv in (1.0, -1.0):
                    u, v = su * a, sv * b
                    x, y = rel @ u, rel @ v
                    lx, hxp, ly, hyp = x.min(), x.max(), y.min(), y.max()
                    if hxp - lx > ex_ + FIT_TOL_IN or hyp - ly > ey_ + FIT_TOL_IN:
                        continue
                    xc, yc = x[::stride], y[::stride]
                    ox = np.asarray(_axis_offsets(x, lx, hxp, hx, edges_x))
                    oy = np.asarray(_axis_offsets(y, ly, hyp, hy, edges_y))
                    OX, OY = (g.ravel() for g in np.meshgrid(ox, oy))
                    score = _raster_hits(ras, xc[None, :] - OX[:, None],
                                         yc[None, :] - OY[:, None]).mean(axis=1)
                    k = int(np.argmax(score))
                    best = (float(score[k]), float(OX[k]), float(OY[k]))
                    bounds = ((hxp - hx - FIT_TOL_IN, lx + hx + FIT_TOL_IN),
                              (hyp - hy - FIT_TOL_IN, ly + hy + FIT_TOL_IN))
                    if best[0] < 0.999:
                        # A grid over every place the section can sit, on
                        # half the screening points.
                        xc, yc = xc[::2], yc[::2]
                        gx = np.linspace(*bounds[0], GRID_STEPS) if bounds[0][0] < bounds[0][1] \
                            else np.array([(lx + hxp) / 2.0])
                        gy = np.linspace(*bounds[1], GRID_STEPS) if bounds[1][0] < bounds[1][1] \
                            else np.array([(ly + hyp) / 2.0])
                        GX, GY = (g.ravel() for g in np.meshgrid(gx, gy))
                        gs = _raster_hits(ras, xc[None, :] - GX[:, None],
                                          yc[None, :] - GY[:, None]).mean(axis=1)
                        g = int(np.argmax(gs))
                        if gs[g] > best[0] + 1e-9:
                            step = max(float(gx[1] - gx[0]) if len(gx) > 1 else 0.0,
                                       float(gy[1] - gy[0]) if len(gy) > 1 else 0.0)
                            best = (float(gs[g]), float(GX[g]), float(GY[g]), step)
                    screened.append((best, u, v, x, y, bounds, (hxp - lx, hyp - ly),
                                     (lx + hxp) / 2.0, (ly + hyp) / 2.0))
    if not screened:
        return []
    top = max(s[0][0] for s in screened)
    out = []
    for best, u, v, x, y, bounds, section, mx, my in screened:
        ox, oy = best[1], best[2]
        xy = np.column_stack((x, y))
        frac, on_face = best[0], 0.0           # the screen's figure, unless bettered
        exact = best[0] >= min(0.9, top - 0.05)
        if exact:
            # A few hundred points first: most poses that fail, fail there.
            sub = xy[::max(1, len(xy) // 400)]
            frac = min(_inside_fraction(loops, sub - (ox, oy)), frac)
            exact = frac >= 0.85
        if exact:
            inside, on = _point_stats(loops, xy - (ox, oy))
            frac = float(inside.mean())
            if 0.85 <= frac < 0.999:
                sub = xy[::max(1, len(xy) // 600)]
                step = best[3] if len(best) > 3 else 0.02
                ox, oy, _f = _refine(loops, sub, ox, oy, _inside_fraction(loops, sub - (ox, oy)),
                                     bounds, max(step, 0.005))
                inside, on = _point_stats(loops, xy - (ox, oy))
                frac = float(inside.mean())
            on_face = float(on.mean())
        out.append(_Candidate(True, length_in, center_mm + (ox * u + oy * v) * MM_PER_INCH,
                              d, u, v, section, frac, on_face))
    return out


def _centered_candidate(profile, fits, length_in, center, d, a, b, ca, cb) -> _Candidate:
    """Without points: centered, the profile's longer way along the longer."""
    ex_, ey_ = profile.envelope_in
    u, v, sec = (a, b, (ca, cb)) if ex_ >= ey_ else (b, a, (cb, ca))
    return _Candidate(fits, length_in, np.asarray(center, dtype=float).copy(), d, u, v, sec)


def _candidates(profile: ExtrusionProfile, rect_box, cylinder,
                pts_mm: np.ndarray | None, hint=None) -> list[_Candidate]:
    """Every way the profile could run along the part."""
    out = []
    if rect_box is not None:
        ext = [float(e) / MM_PER_INCH for e in rect_box.extents_mm]
        axes = [_unit(row) for row in rect_box.axes]
        center = np.asarray(rect_box.center_mm, dtype=float)
        for k in range(3):
            i, j = [m for m in range(3) if m != k]
            if ext[i] < ext[j]:
                i, j = j, i
            fits = profile.fits_rect(ext[i], ext[j], loose=pts_mm is not None)
            poses = (_poses(profile, pts_mm, center, axes[k], axes[i], axes[j], ext[k])
                     if fits and pts_mm is not None else [])
            out.extend(poses or [_centered_candidate(
                profile, fits and pts_mm is None, ext[k], center, axes[k],
                axes[i], axes[j], ext[i], ext[j])])
    if cylinder is not None and profile.shape in ROUND_SHAPES:
        d = _unit(cylinder.axis_direction)
        u = _any_perpendicular(d)
        v = np.cross(d, u)
        dia = 2.0 * cylinder.radius_mm / MM_PER_INCH
        height = cylinder.height_mm / MM_PER_INCH
        p0 = np.asarray(cylinder.axis_point_mm, dtype=float)
        fits = profile.fits_circle(dia)
        poses = (_poses(profile, pts_mm, p0, d, u, v, height)
                 if fits and pts_mm is not None else [])
        out.extend(poses or [_Candidate(fits and pts_mm is None, height, p0.copy(), d, u, v,
                                        (dia, dia))])
    if hint is not None and pts_mm is not None:
        out.extend(_hinted(profile, pts_mm, hint))
    return out


def _hinted(profile, pts_mm, hint) -> list[_Candidate]:
    """The placement given (a custom size's own), and the ways round it."""
    center, d, u, v = (np.asarray(a, dtype=float) for a in hint)
    d, u, v = _unit(d), _unit(u), _unit(v)
    along = pts_mm @ d
    center = center + ((along.min() + along.max()) / 2.0 - float(center @ d)) * d
    length = float(along.max() - along.min()) / MM_PER_INCH
    rel = (pts_mm - center) / MM_PER_INCH
    x, y = rel @ u, rel @ v
    inside, on = _point_stats(profile.outline_loops(), np.column_stack((x, y)))
    fixed = _Candidate(True, length, center, d, u, v,
                       (float(x.max() - x.min()), float(y.max() - y.min())),
                       float(inside.mean()), float(on.mean()))
    return [fixed] + _poses(profile, pts_mm, center, d, u, v, length)


def surface_samples(points_mm, triangles, n: int = MAX_POINTS, seed: int = 0):
    """Points spread over the part's surface, weighted by triangle area, plus
    every vertex.

    Vertices alone are not enough: a prism's vertices all sit on its two end
    faces, so seen across its length they cluster on two lines and can pass
    for a channel's flanges. Sampling the side faces too closes that hole.
    Seeded, so the same part always gives the same answer.
    """
    if points_mm is None:
        return None
    pts = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    if triangles is None or len(pts) == 0:
        return pts
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(tri) == 0:
        return pts
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        return pts
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tri), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1.0
    r1[flip], r2[flip] = 1.0 - r1[flip], 1.0 - r2[flip]
    samples = a[pick] + r1[:, None] * (b[pick] - a[pick]) + r2[:, None] * (c[pick] - a[pick])
    return np.vstack((pts, samples))


def _sample(points_mm, limit: int = 2 * MAX_POINTS) -> np.ndarray | None:
    if points_mm is None:
        return None
    pts = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return None
    if len(pts) > limit:
        pts = pts[np.linspace(0, len(pts) - 1, limit).astype(int)]
    return pts


def fills_outline(profile: ExtrusionProfile, section_in) -> bool:
    """Whether a part whose section box is `section_in` (along the profile's
    x, y) reaches across the profile's whole envelope."""
    if profile.shape in SOLID_SHAPES:
        return True
    if section_in is None:
        return False
    for span, env in zip(section_in, profile.envelope_in):
        if float(span) < env - max(FILL_SHORT_IN, FILL_SHORT_FRACTION * env) - 1e-9:
            return False
    return True


def _shortest_fitting_length(profile: ExtrusionProfile, rect_box, cylinder,
                             loose: bool) -> float | None:
    """The shortest way the profile's envelope could run along the part, by
    the cheap envelope checks alone; None when no way fits."""
    lengths = []
    if rect_box is not None:
        ext = [float(e) / MM_PER_INCH for e in rect_box.extents_mm]
        for k in range(3):
            i, j = [m for m in range(3) if m != k]
            if profile.fits_rect(ext[i], ext[j], loose=loose):
                lengths.append(ext[k])
    if cylinder is not None and profile.shape in ROUND_SHAPES:
        if profile.fits_circle(2.0 * cylinder.radius_mm / MM_PER_INCH):
            lengths.append(cylinder.height_mm / MM_PER_INCH)
    return min(lengths) if lengths else None


def _could_fill(profile: ExtrusionProfile, rect_box, cylinder) -> bool:
    """Could the part reach across the profile any way round, by its box?"""
    if profile.shape in SOLID_SHAPES or rect_box is None:
        return True
    if cylinder is not None and profile.shape in ROUND_SHAPES:
        return True
    ext = [float(e) / MM_PER_INCH for e in rect_box.extents_mm]
    for k in range(3):
        i, j = [m for m in range(3) if m != k]
        for sec in ((ext[i], ext[j]), (ext[j], ext[i])):
            if fills_outline(profile, sec) and profile.fits_rect(*sec, loose=True):
                return True
    return False


def best_profile(profiles, rect_box, cylinder=None, part_volume_in3: float | None = None,
                 points_mm=None, require_fill: bool = True) -> ExtrusionProfile | None:
    """The profile that holds the part with the least material (at the
    recommended length), or None.

    With `require_fill` (the default) only a profile the part reaches across
    is considered -- see fills_outline -- so a flat part is never put in an
    angle just because it fits in one leg.

    Hundreds of standard profiles make the full fit test too slow to run on
    every one, so each is first bounded below by its area times the shortest
    length its envelope could run; smallest first, a profile that cannot
    beat the best so far is never fitted.
    """
    pts = _sample(points_mm)
    bounded = []
    for prof in profiles:
        if require_fill and not _could_fill(prof, rect_box, cylinder):
            continue
        shortest = _shortest_fitting_length(prof, rect_box, cylinder, loose=pts is not None)
        if shortest is not None:
            floor = prof.area_in2 * stock_mod.ceil_to_increment(
                shortest + stock_mod.length_allowance_in())
            bounded.append((floor, prof))
    bounded.sort(key=lambda fp: fp[0])
    best, best_vol = None, None
    for floor, prof in bounded:
        if best_vol is not None and floor >= best_vol - 1e-12:
            break
        s, cand = _fit(prof, rect_box, cylinder, None, part_volume_in3, pts)
        if (s is not None and s.fits and s.enough_material
                and (not require_fill or fills_outline(prof, cand.section_in))
                and (best_vol is None or s.volume_in3 < best_vol)):
            best, best_vol = prof, s.volume_in3
    return best


def extrusion_stock(profile: ExtrusionProfile, rect_box, cylinder=None,
                    length_in: float | None = None,
                    part_volume_in3: float | None = None,
                    points_mm=None, mesh=None, pose: int = 0,
                    hint=None) -> stock_mod.StockSize | None:
    """`profile` cut to length for this part.

    `length_in` None means the recommended length; the minimum and
    recommended are always reported. Whether the profile can hold the part
    is judged from the part's surface points when `points_mm` is given (also
    used to turn the profile the right way round), else from
    `part_volume_in3` against the section's capacity. `mesh`, the part's
    (points_mm, triangles), measures the faces it leaves as extruded.
    `pose` steps to the next-best way round (StockSize.pose_count of them);
    `hint` is a placement to try too, as minimum_profile gives.
    """
    s, best = _fit(profile, rect_box, cylinder, length_in, part_volume_in3,
                   _sample(points_mm), pose=pose, hint=hint)
    if s is None or mesh is None or not (s.fits and s.enough_material):
        return s
    planar, curved = faces_on_profile(profile, s.placement, *mesh)
    return replace(s, face_planar_in2=planar, face_curved_in2=curved)


def _same_pose(profile, a: _Candidate, b: _Candidate) -> bool:
    """Do two candidates put the profile in the same place?"""
    if abs(float(a.d @ b.d)) < 0.999:
        return False
    loop = np.asarray(profile.outline_loops()[0], dtype=float)
    loop = loop[::max(1, len(loop) // 24)]

    def placed(c):
        return c.center_mm + (loop[:, :1] * c.u + loop[:, 1:2] * c.v) * MM_PER_INCH

    pa, pb = placed(a), placed(b)
    gap = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2).min(axis=1).max()
    return float(gap) < 0.002 * MM_PER_INCH


def _fit(profile, rect_box, cylinder, length_in, part_volume_in3, pts, pose: int = 0,
         hint=None):
    """(stock, the placement chosen) for extrusion_stock; (None, None) when
    the profile cannot run along the part at all."""
    cands = _candidates(profile, rect_box, cylinder, pts, hint)
    if not cands:
        return None, None

    def holds_part(c: _Candidate) -> bool:
        if c.inside is not None:
            return c.inside >= INSIDE_FRACTION
        if part_volume_in3 is None or c.length_in <= 0:
            return True
        need = (1.0 - VOLUME_SLACK) * part_volume_in3 / c.length_in   # mean section, in^2
        return profile.section_capacity(*c.section_in) >= need

    def rank(c: _Candidate):
        if c.fits and holds_part(c):
            return (0, round(c.length_in, 4), -round(c.inside or 1.0, 3), -c.on_face)
        if c.fits:
            # Nothing holds the part: the way round that comes nearest.
            return (1, -(c.inside or 0.0), c.length_in, -c.on_face)
        return (2, -c.length_in)     # nothing fits: along the part's longest way

    ranked = sorted(cands, key=rank)
    usable = [c for c in ranked if rank(c)[0] == 0]
    pool = usable or [c for c in ranked if c.fits][:MAX_POSES * 3] or ranked[:1]
    distinct: list[_Candidate] = []
    for c in pool:
        if len(distinct) >= (len(pool) if usable else MAX_POSES):
            break
        if not any(_same_pose(profile, c, k) for k in distinct):
            distinct.append(c)
    index = pose % len(distinct)
    best = distinct[index]
    min_len = best.length_in
    recommended = stock_mod.ceil_to_increment(min_len + stock_mod.length_allowance_in())
    length = recommended if length_in is None else float(length_in)
    ex_, ey_ = profile.envelope_in
    return stock_mod.StockSize(
        kind="extrusion",
        thickness_or_diameter_in=ex_,
        width_in=None if profile.shape in ROUND_SHAPES else ey_,
        length_in=length,
        volume_in3=profile.area_in2 * length,
        basis=stock_mod.EXTRUSION,
        profile=profile,
        placement=best.placement,
        min_length_in=min_len,
        recommended_length_in=recommended,
        fits=best.fits,
        enough_material=best.fits and holds_part(best),
        section_inside=best.inside,
        pose_index=index,
        pose_count=len(distinct),
    ), best


# ---------------------------------------------------------------------------
# faces the part keeps as extruded
# ---------------------------------------------------------------------------

#: A face runs along the extrusion when its normal is this square to it.
ALONG_COS = 0.1
#: and lies on a face of the profile when its normal is within this of the
#: profile face's own.
FACE_COS = 0.95


def faces_on_profile(profile: ExtrusionProfile, placement, points_mm, triangles,
                     tol_in: float = ON_FACE_TOL_IN) -> tuple[float, float]:
    """(planar, curved) area, in^2, of the part's surface lying on the
    profile's own faces where it is placed: left as extruded, not finished.
    The cut ends are not counted."""
    if points_mm is None or triangles is None or placement is None:
        return 0.0, 0.0
    pts = np.asarray(points_mm, dtype=float).reshape(-1, 3)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(tri) == 0 or len(pts) == 0:
        return 0.0, 0.0
    center, d, u, v = (np.asarray(a, dtype=float) for a in placement)
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    cross = np.cross(b - a, c - a)
    norm = np.linalg.norm(cross, axis=1)
    keep = norm > 0
    keep[keep] &= np.abs(cross[keep] @ d) <= ALONG_COS * norm[keep]
    if not keep.any():
        return 0.0, 0.0
    tri, cross, norm = tri[keep], cross[keep], norm[keep]
    rel = (pts - center) / MM_PER_INCH
    X, Y = rel @ u, rel @ v
    used = np.unique(tri)
    starts, ends, normals, curved = profile.segments
    near = np.full(len(pts), np.inf)
    for (ax, ay), (bx, by) in zip(starts, ends):
        ex_, ey_ = bx - ax, by - ay
        L2 = ex_ * ex_ + ey_ * ey_
        px, py = X[used] - ax, Y[used] - ay
        t = np.clip((px * ex_ + py * ey_) / L2, 0.0, 1.0)
        near[used] = np.minimum(near[used], (px - t * ex_) ** 2 + (py - t * ey_) ** 2)
    on = (near <= tol_in * tol_in)[tri].all(axis=1)
    if not on.any():
        return 0.0, 0.0
    tri, cross, norm = tri[on], cross[on], norm[on]
    cx, cy = X[tri].mean(axis=1), Y[tri].mean(axis=1)
    best = np.full(len(tri), np.inf)
    which = np.zeros(len(tri), dtype=np.int64)
    for k, ((ax, ay), (bx, by)) in enumerate(zip(starts, ends)):
        ex_, ey_ = bx - ax, by - ay
        L2 = ex_ * ex_ + ey_ * ey_
        t = np.clip(((cx - ax) * ex_ + (cy - ay) * ey_) / L2, 0.0, 1.0)
        dist = (cx - ax - t * ex_) ** 2 + (cy - ay - t * ey_) ** 2
        closer = dist < best
        best[closer], which[closer] = dist[closer], k
    n2 = np.column_stack((cross @ u, cross @ v))
    n2 /= np.maximum(np.linalg.norm(n2, axis=1), 1e-300)[:, None]
    # Either way round: a mesh need not wind its triangles consistently, and
    # a part inside the profile cannot face the other way on its face.
    facing = np.abs(np.einsum("ij,ij->i", n2, normals[which])) >= FACE_COS
    area = 0.5 * norm / MM_PER_INCH ** 2
    arc = curved[which]
    return float(area[facing & ~arc].sum()), float(area[facing & arc].sum())


# ---------------------------------------------------------------------------
# the smallest size of a shape that holds the part
# ---------------------------------------------------------------------------

#: The thinnest wall a size is snapped to.
MIN_WALL_IN = 1.0 / 32.0
DEFAULT_FILLET_MAX_IN = 0.25


def _solve_angle(x, y, W, H):
    t = max(float(np.minimum(x, y).max()), MIN_WALL_IN)
    return dict(a=W, b=H, t=t), (W / 2.0, H / 2.0)


def _solve_channel(x, y, W, H):
    """Web along the bottom, flanges up both ends."""
    m = np.minimum(x, W - x)
    order = np.argsort(y, kind="stable")
    ys, ms = y[order], m[order]
    tail = np.maximum.accumulate(ms[::-1])[::-1]          # max of ms[k:]
    after = np.append(tail[1:], 0.0)                      # points above ys[k]
    t = np.maximum(ys, MIN_WALL_IN)
    t2 = np.maximum(after, MIN_WALL_IN)
    area = W * t + 2.0 * (H - t) * t2
    area[(t >= H) | (2.0 * t2 >= W)] = np.inf
    k = int(np.argmin(area))
    if not np.isfinite(area[k]):
        return None
    return dict(a=W, b=H, t=float(t[k]), t2=float(t2[k])), (W / 2.0, H / 2.0)


def _stem_ranges(depth, x):
    """Sorted by depth, the x range of the points deeper than each."""
    order = np.argsort(depth, kind="stable")
    ds, xs = depth[order], x[order]
    lo = np.append(np.minimum.accumulate(xs[::-1])[::-1][1:], np.nan)
    hi = np.append(np.maximum.accumulate(xs[::-1])[::-1][1:], np.nan)
    return ds, lo, hi


def _solve_tee(x, y, W, H):
    """Flange across the top, stem down from its middle."""
    ds, lo, hi = _stem_ranges(H - y, x)
    t2 = np.maximum(ds, MIN_WALL_IN)
    has = ~np.isnan(lo)
    xs = np.where(has, (lo + hi) / 2.0, W / 2.0)
    t = np.maximum(np.where(has, hi - lo, 0.0), MIN_WALL_IN)
    a = 2.0 * np.maximum(xs, W - xs)
    area = a * t2 + (H - t2) * t
    area[(t2 >= H) | (t >= a)] = np.inf
    k = int(np.argmin(area))
    if not np.isfinite(area[k]):
        return None
    return dict(a=float(a[k]), b=H, t=float(t[k]), t2=float(t2[k])), (float(xs[k]), H / 2.0)


def _solve_i_beam(x, y, W, H):
    """Flanges at both ends of the depth (x), web across their middle."""
    ds, lo, hi = _stem_ranges(np.minimum(x, W - x), y)
    t2 = np.maximum(ds, MIN_WALL_IN)
    has = ~np.isnan(lo)
    yw = np.where(has, (lo + hi) / 2.0, H / 2.0)
    t = np.maximum(np.where(has, hi - lo, 0.0), MIN_WALL_IN)
    b = 2.0 * np.maximum(yw, H - yw)
    area = 2.0 * b * t2 + (W - 2.0 * t2) * t
    area[(2.0 * t2 >= W) | (t >= b)] = np.inf
    k = int(np.argmin(area))
    if not np.isfinite(area[k]):
        return None
    return dict(a=W, b=float(b[k]), t=float(t[k]), t2=float(t2[k])), (W / 2.0, float(yw[k]))


def _solve_zee(x, y, W, H):
    """Web up from the bottom flange (to +x) to the top flange (to -x)."""
    def window(t):
        hi_pts, lo_pts = y > t, y < H - t
        low = max(float(x[hi_pts].max()) - t if hi_pts.any() else -np.inf, 0.0)
        high = min(float(x[lo_pts].min()) if lo_pts.any() else np.inf, W - t)
        return low, high

    t_lo, t_hi = MIN_WALL_IN, min(H / 2.0, W)
    if t_hi <= t_lo or window(t_hi)[0] > window(t_hi)[1] + 1e-9:
        return None
    if window(t_lo)[0] > window(t_lo)[1] + 1e-9:
        for _ in range(40):
            mid = (t_lo + t_hi) / 2.0
            low, high = window(mid)
            if low <= high + 1e-9:
                t_hi = mid
            else:
                t_lo = mid
        t = t_hi
    else:
        t = t_lo
    low, high = window(t)
    xw = min(max((W - t) / 2.0, low), high)      # flanges as even as the part allows
    return dict(a=H, b=W - xw, c=xw + t, t=t), (W / 2.0, H / 2.0)


def _solve_rect_tube(x, y, W, H):
    t = float(np.minimum(np.minimum(x, W - x), np.minimum(y, H - y)).max())
    return dict(a=W, b=H, t=max(t, MIN_WALL_IN)), (W / 2.0, H / 2.0)


def _min_circle(xy: np.ndarray):
    """Smallest circle round the points (Welzl, iterative): (cx, cy, r)."""
    pts = np.random.default_rng(0).permutation(np.unique(np.round(xy, 9), axis=0))
    eps = 1e-9

    def circ2(p, q):
        c = (p + q) / 2.0
        return c, float(np.linalg.norm(p - c))

    def circ3(p, q, s):
        ax, ay = p
        bx, by = q
        cx, cy = s
        dd = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(dd) < 1e-15:
            pairs = [circ2(p, q), circ2(p, s), circ2(q, s)]
            return max(pairs, key=lambda cr: cr[1])
        ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay)
              + (cx * cx + cy * cy) * (ay - by)) / dd
        uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx)
              + (cx * cx + cy * cy) * (bx - ax)) / dd
        c = np.array([ux, uy])
        return c, float(np.linalg.norm(p - c))

    def outside(c, r, upto):
        return np.nonzero(np.linalg.norm(pts[:upto] - c, axis=1) > r + eps)[0]

    c, r = pts[0].astype(float), 0.0
    for i in outside(c, r, len(pts)):
        if np.linalg.norm(pts[i] - c) <= r + eps:
            continue
        c, r = pts[i].astype(float), 0.0
        for j in range(i):
            if np.linalg.norm(pts[j] - c) <= r + eps:
                continue
            c, r = circ2(pts[i], pts[j])
            for k in range(j):
                if np.linalg.norm(pts[k] - c) > r + eps:
                    c, r = circ3(pts[i], pts[j], pts[k])
    return float(c[0]), float(c[1]), float(r)


def _solve_round_tube(x, y, W, H):
    cx, cy, r = _min_circle(np.column_stack((x, y)))
    inner = float(np.hypot(x - cx, y - cy).min())
    wall = max(r - inner, MIN_WALL_IN)
    return dict(a=2.0 * r, t=wall), (cx, cy)


def _solve_hex(x, y, W, H):
    """Smallest hexagon (corners on x) round the points, in closed form."""
    angles = (math.radians(30), math.radians(150), math.radians(90))
    proj = [x * math.cos(a) + y * math.sin(a) for a in angles]
    w = [float(p.max() - p.min()) for p in proj]
    m = [float(p.max() + p.min()) / 2.0 for p in proj]
    gap = m[0] + m[1] - m[2]
    s = max(max(w), (2.0 * abs(gap) + sum(w)) / 3.0)
    e = [(s - wk) / 2.0 for wk in w]
    total = min(max(m[0] + m[1], m[2] - e[2]), m[2] + e[2])
    share = e[0] / (e[0] + e[1]) if e[0] + e[1] > 0 else 0.5
    x1 = min(max(m[0] + (total - m[0] - m[1]) * share, m[0] - e[0]), m[0] + e[0])
    x2 = total - x1
    n1 = np.array([math.cos(angles[0]), math.sin(angles[0])])
    n2 = np.array([math.cos(angles[1]), math.sin(angles[1])])
    cx, cy = np.linalg.solve(np.vstack((n1, n2)), np.array([x1, x2]))
    return dict(a=s), (float(cx), float(cy))


def _solve_bulb_angle(x, y, W, H):
    dims, _c = _solve_angle(x, y, W, H)
    t = dims["t"]
    r = t
    if t + 2.0 * r >= W:
        r = (W - t) / 2.0 * 0.95
    dims["r"] = r
    return dims, (W / 2.0, max(H, 2.0 * r) / 2.0)


def _solve_bulb_tee(x, y, W, H):
    got = _solve_tee(x, y, W, H)
    if got is None:
        return None
    dims, center = got
    r = dims["t"]
    if dims["t2"] + 2.0 * r >= H:
        r = (H - dims["t2"]) / 2.0 * 0.95
    dims["r"] = r
    return dims, center


_SOLVERS = {
    "angle": _solve_angle, "channel": _solve_channel, "tee": _solve_tee,
    "i_beam": _solve_i_beam, "zee": _solve_zee, "rect_tube": _solve_rect_tube,
    "round_tube": _solve_round_tube, "hex_bar": _solve_hex,
    "bulb_angle": _solve_bulb_angle, "bulb_tee": _solve_bulb_tee,
}


def default_fillet(shape: str, dims: dict) -> float:
    """The root fillet a size starts with: the wall's own thickness, as most
    structural sections have it, up to DEFAULT_FILLET_MAX_IN; none in a
    tube's corners."""
    if shape not in FILLET_SHAPES or shape == "rect_tube":
        return 0.0
    return min(float(dims.get("t", 0.0)), DEFAULT_FILLET_MAX_IN)


def minimum_profile(shape: str, rect_box, cylinder=None, points_mm=None,
                    fillet: float | None = None):
    """(profile, placement): the smallest `shape` that holds the part, each
    leg as long as the part reaches and each wall as thin as it allows (at
    least MIN_WALL_IN), and where it sits; (None, None) when no size of the
    shape can, or without the part's points. Tried along every axis of the
    part's box, every way round; the least material wins."""
    if shape not in _SOLVERS or rect_box is None:
        return None, None
    pts = _sample(points_mm)
    if pts is None:
        return None, None
    axes = [_unit(row) for row in rect_box.axes]
    center = np.asarray(rect_box.center_mm, dtype=float)
    rel = (pts - center) / MM_PER_INCH
    ways = [(axes[k], [a for m, a in enumerate(axes) if m != k]) for k in range(3)]
    if cylinder is not None and shape in ROUND_SHAPES:
        d = _unit(cylinder.axis_direction)
        u = _any_perpendicular(d)
        ways.append((d, [u, np.cross(d, u)]))
    best = None
    for d, (fu, fv) in ways:
        along = rel @ d
        length = float(along.max() - along.min())
        mid = (along.max() + along.min()) / 2.0
        symmetric = shape in ("round_tube", "rect_tube")
        for a0, b0 in _frames(rel, fu, fv):
            for a, b in (((a0, b0),) if shape == "round_tube" else ((a0, b0), (b0, a0))):
                for su, sv in (((1, 1),) if symmetric else ((1, 1), (1, -1), (-1, 1), (-1, -1))):
                    u, v = su * a, sv * b
                    x, y = rel @ u, rel @ v
                    lx, ly = float(x.min()), float(y.min())
                    W, H = float(x.max()) - lx, float(y.max()) - ly
                    if W <= 0 or H <= 0:
                        continue
                    got = _SOLVERS[shape](x - lx, y - ly, W, H)
                    if got is None:
                        continue
                    dims, (cx, cy) = got
                    # Up to the next thousandth: as a size is written, and
                    # still holding the part.
                    dims = {k: math.ceil(val * 1000.0 - 1e-6) / 1000.0
                            for k, val in dims.items()}
                    f = default_fillet(shape, dims) if fillet is None else fillet
                    try:
                        prof = sized_profile(shape, **dims, fillet=f)
                    except ValueError:
                        continue
                    vol = prof.area_in2 * length
                    if best is None or vol < best[0] - 1e-9:
                        c3 = center + ((lx + cx) * u + (ly + cy) * v + mid * d) * MM_PER_INCH
                        best = (vol, prof, (tuple(c3), tuple(d), tuple(u), tuple(v)))
    if best is None:
        return None, None
    return best[1], best[2]
