"""How far each bend springs back, and how far to overbend to make up for it.

WHAT SETS IT
------------
When the punch lifts, the bend relaxes: its elastic share unloads, so the
angle opens and the radius grows. How much depends on

    material      the flow stress over the stiffness: high-strength alloys and
                  aluminum (a third of steel's stiffness) spring back most
    radius / t    a gentle radius stays more elastic, so it springs back far
                  more than a sharp one -- the biggest single factor
    bend angle    springback grows with the angle bent
    method        air bending springs back fully; bottoming much less;
                  coining sets the metal and hardly springs back at all
    grain         a little more with the grain than across it

THE ESTIMATE
------------
Two parts, both in proportion to the bend angle theta:

    the bend zone   the classic pure-bending result (Gardiner):
                        Ri / Rf = 4x^3 - 3x + 1,   x = Ri * S / (E * t)
                    with the neutral-line length kept, so
                        theta_f = theta * (Ri + t/2) / (Rf + t/2)
    the flanges     air bending is not pure bending: the sheet either side
                    of the punch is loaded elastically too, and lets go as
                    well. Taken as   AIR_FLANGE * (S / E) * theta

S is the flow stress, halfway between yield and tensile strength, since the
bend zone work-hardens past yield. AIR_FLANGE was set so the total lands in
the ranges shops publish for a 90° air bend at R about t: mild steel 1-2°,
5052 2-3°, 304 2-3°, 6061-T6 3-5°, titanium 6-8°. Bottoming takes
BOTTOMING_FACTOR of that; coining none.

IT IS AN ESTIMATE
-----------------
Coil-to-coil yield strength alone moves real springback a degree either
way. Where the shop has measured it, Settings > Measured springback by
material wins: the value entered is for a 90° bend, and is scaled by the
bend angle for others.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: The flange share of air-bend springback, per (S / E) per radian bent.
AIR_FLANGE = 8.0
#: Bottoming forms the bend against the die faces; most springback is gone.
BOTTOMING_FACTOR = 0.35
#: How much more a bend springs back when its line runs with the grain.
WITH_GRAIN = 0.06
#: A bend that opens its radius by more than this fraction is flagged, or by
#: more than the radius match tolerance.
RADIUS_OPENS = 0.10


@dataclass(frozen=True)
class Springback:
    angle_deg: float          # how far the bend opens when released
    r_loaded: float           # inside radius under the punch, mm
    r_released: float         # inside radius after it springs back, mm
    measured: bool = False    # from the shop's measured value, not the estimate
    takes_no_set: bool = False  # so gentle the bend stays elastic

    @property
    def opens(self) -> float:
        return self.r_released - self.r_loaded


def _flow_and_modulus(material) -> tuple[float, float] | None:
    y = getattr(material, "yield_mpa", None)
    e = getattr(material, "modulus_mpa", None)
    if not y or not e:
        return None
    uts = getattr(material, "uts", None) or y
    return 0.5 * (y + max(uts, y)), e


def estimate(material, thickness: float, radius: float, bend_deg: float,
             method: str = "air", grain_cos: float | None = None,
             measured_deg: float | None = None) -> Springback | None:
    """The springback of one bend. `bend_deg` is how far it is bent (90 for
    a square bend), `radius` the inside radius under load, `grain_cos` the
    cosine between the bend line and the rolling direction (None: not
    known). None when the material has no strength or stiffness to go on
    and nothing was measured."""
    theta = math.radians(max(float(bend_deg), 0.0))
    t = max(float(thickness), 1e-9)
    ri = max(float(radius), 0.0)
    if measured_deg is not None:
        return Springback(float(measured_deg) * bend_deg / 90.0, ri, ri, measured=True)
    props = _flow_and_modulus(material)
    if props is None:
        return None
    s, e = props
    ratio = s / e

    x = ri * ratio / t
    shape = 4.0 * x ** 3 - 3.0 * x + 1.0
    no_set = shape <= 1e-6 or x >= 0.5
    if no_set:
        return Springback(bend_deg, ri, math.inf, takes_no_set=True)
    rf = ri / shape
    theta_f = theta * (ri + t / 2.0) / (rf + t / 2.0)
    zone = theta - theta_f
    flanges = AIR_FLANGE * ratio * theta
    total = zone + flanges
    if method == "bottoming":
        total *= BOTTOMING_FACTOR
        rf = ri + (rf - ri) * BOTTOMING_FACTOR
    elif method == "coining":
        total, rf = 0.0, ri
    if grain_cos is not None:
        total *= 1.0 + WITH_GRAIN * grain_cos ** 2
    return Springback(math.degrees(total), ri, rf)


def grain_cos(flat, bend, opts) -> float | None:
    """|cos| between the bend line on the flat as shown (model2d.Flat2D, or
    the part's FlatPattern) and the rolling direction, or None when the
    grain is unconstrained or the line is not known."""
    g = getattr(opts, "grain_deg", None)
    if g is None or flat is None:
        return None
    a = math.radians(g)
    for line in getattr(flat, "bend_lines", ()):
        p, q, bid = line[0], line[1], line[2]
        if bid != bend.id:
            continue
        dx, dy = float(q[0] - p[0]), float(q[1] - p[1])
        n = math.hypot(dx, dy)
        if n <= 0:
            return None
        return abs(dx * math.cos(a) + dy * math.sin(a)) / n
    return None


def measured_for(material, measured: dict | None) -> float | None:
    """The shop's measured springback (degrees at 90°) for `material`."""
    if not measured:
        return None
    from partestimator import materials_db as db

    name = getattr(material, "name", "") or ""
    key = db.canonical(name) or name
    for k, v in measured.items():
        if (db.canonical(k) or k) == key:
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def for_bend(bend, material, method: str, radius: float | None = None,
             opts=None, flat=None, measured: dict | None = None) -> Springback | None:
    """`estimate` for a model bend: its angle and thickness, the radius it
    is formed at (or `radius`), the grain from `opts` against the bend line
    on `flat`, and the shop's measured value for the material when there is
    one (`measured`, or else `opts.springback_measured`)."""
    r = bend.r_actual_or_cad if radius is None else radius
    if measured is None:
        measured = getattr(opts, "springback_measured", None)
    gc = grain_cos(flat, bend, opts) if opts is not None else None
    return estimate(material, bend.thickness, r, math.degrees(bend.angle), method,
                    gc, measured_for(material, measured))
