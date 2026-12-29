"""Tooling to buy or make, when the library has no pair that forms a bend.

WHAT IS RECOMMENDED
-------------------
Only for a bend with no suitable library pair within the match tolerance of
its CAD radius. In this order of preference:

    1. the MATE for a tool you already have:
         a die for one of your punches   (standard V-opening and angle)
         a punch for one of your dies    (standard tip radius and angle)
    2. a whole new pair, when no tool you have can be part of one

Every recommendation passes the same rules as a library pair
(`tooling.pair_problems`: V 6t..12t, die angle with springback, ratings,
flange on the shoulders) and forms a radius within the match tolerance. Among
those: the closest radius, then a tool other bends already use (no extra
setup), then the V nearest the preferred multiple of t.

Sizes are picked from common catalogue series (`V_SERIES`, `TIP_SERIES`,
`ANGLES`) in the existing tool's units, or the part's for a new pair, so the
recommendation is something that can be bought. It is a specification, not a
catalogue part number. A recommended tool carries `recommended=True` and a
name starting "NEW"; chosen on the Bends tab it forms the bend like any other
and is flagged as not in the library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .tooling import (ACUTE_BELOW, MM_PER_IN, Die, Library, Punch, Rules, ToolPair,
                      needs_acute, pair_cautions, pair_problems)

#: Common die V-openings and punch tip radii, per unit system (that unit).
V_SERIES = {
    "in": (0.25, 0.3125, 0.375, 0.4375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5,
           2.0, 2.5, 3.0, 4.0, 5.0, 6.0),
    "mm": (4, 5, 6, 8, 10, 12, 16, 20, 22, 25, 30, 35, 40, 45, 50, 60, 70, 80,
           100, 120, 160),
}
TIP_SERIES = {
    "in": (0.008, 0.016, 0.031, 0.047, 0.062, 0.094, 0.125, 0.188, 0.25, 0.312,
           0.375, 0.5, 0.75, 1.0),
    "mm": (0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0,
           12.0, 15.0, 20.0, 25.0),
}
#: Common punch and die angles (degrees).
ANGLES = (30.0, 45.0, 60.0, 78.0, 85.0, 88.0, 90.0)


@dataclass(frozen=True)
class Recommendation:
    kind: str               # "die" (for your punch), "punch" (for your die), "pair"
    pair: ToolPair
    radius: float           # mm, what it forms
    diff: float             # |radius - CAD radius|

    @property
    def new_tools(self) -> list:
        return [t for t in (self.pair.punch, self.pair.die) if t.recommended]

    def text(self, unit) -> str:
        """One line, e.g. 'die V0.500 in 85° for your punch P-30 (R0.078)'."""
        r = f"forms R{unit.length(self.radius, False)}"
        if self.kind == "die":
            return f"{describe(self.pair.die)} for your punch {self.pair.punch.name} ({r})"
        if self.kind == "punch":
            return f"{describe(self.pair.punch)} for your die {self.pair.die.name} ({r})"
        return f"{describe(self.pair.punch)} with {describe(self.pair.die)} ({r})"


def _fmt(v_mm: float, units: str) -> str:
    if units == "in":
        return f"{v_mm / MM_PER_IN:.3f} in"
    return f"{v_mm:g} mm"


def describe(tool) -> str:
    """A new tool as a specification: 'die V0.500 in 85°', 'punch R0.031 in 88°'."""
    if isinstance(tool, Die):
        return f"die V{_fmt(tool.v_opening, tool.units)} {tool.angle:g}°"
    return f"punch R{_fmt(tool.tip_radius, tool.units)} {tool.angle:g}°"


def _series(table: dict, units: str) -> list[float]:
    k = MM_PER_IN if units == "in" else 1.0
    return [v * k for v in table[units]]


def _new_die(v_mm: float, angle: float, units: str) -> Die:
    return Die(f"NEW V{_fmt(v_mm, units).replace(' ', '')} {angle:g}°", v_mm, angle,
               units=units, notes="recommended -- not in the library",
               recommended=True)


def _new_punch(tip_mm: float, angle: float, units: str) -> Punch:
    return Punch(f"NEW R{_fmt(tip_mm, units).replace(' ', '')} {angle:g}°", tip_mm,
                 angle, units=units, notes="recommended -- not in the library",
                 recommended=True)


def _die_angle(bend, rules: Rules, at_least: float) -> float | None:
    """The widest common die angle that still reaches the bend with the
    springback margin, and takes a punch of `at_least` degrees. Acute only
    when the bend needs it."""
    reach = 180.0 - math.degrees(bend.angle) - rules.springback_deg
    ok = [a for a in ANGLES if a <= reach + 1e-6 and a >= at_least - 1e-6]
    if not needs_acute(bend, rules):
        ok = [a for a in ok if a >= ACUTE_BELOW]
    return max(ok) if ok else None


def _punch_angle(die_angle: float) -> float | None:
    ok = [a for a in ANGLES if a <= die_angle + 1e-6]
    return max(ok) if ok else None


def recommend(bend, lib: Library | None, part, material, method: str, rules: Rules,
              units: str = "in", limit: int = 3) -> list[Recommendation]:
    """Up to `limit` recommendations for `bend`, best first (see the module
    docstring). Empty when nothing standard forms it within the tolerance."""
    lib = lib or Library()
    used: dict[str, int] = {}
    if part is not None:
        for b in part.bends.values():
            if b.tool is not None and b.id != bend.id:
                for t in (b.tool.punch, b.tool.die):
                    used[t.name] = used.get(t.name, 0) + 1
    t = bend.thickness or 1.0

    def rank(rec: Recommendation):
        # The tool you already have: the punch for a recommended die, and so on.
        have = rec.pair.punch if rec.kind == "die" else rec.pair.die
        return (round(rec.diff, 3), -used.get(have.name, 0),
                abs(rec.pair.v_opening / t - rules.vt_pref), rec.pair.name)

    def good(pair):
        r = pair.radius(material, method)
        diff = abs(r - bend.r_inner)
        if diff > rules.tol_mm + 1e-9:
            return None
        if pair_problems(bend, pair, part, material, rules):
            return None
        if pair_cautions(bend, pair, rules, method):
            return None                    # no sharp tips, no needless acute tools
        return r, diff

    mates: list[Recommendation] = []

    # A die for each punch you have.
    for p in lib.punches:
        ang = _die_angle(bend, rules, p.angle)
        if ang is None:
            continue
        best = None
        for v in _series(V_SERIES, p.units):
            pair = ToolPair(p, _new_die(v, ang, p.units))
            g = good(pair)
            if g is not None:
                rec = Recommendation("die", pair, *g)
                if best is None or rank(rec) < rank(best):
                    best = rec
        if best is not None:
            mates.append(best)

    # A punch for each die you have.
    for d in lib.dies:
        ang = _punch_angle(d.angle)
        if ang is None:
            continue
        best = None
        for tip in _series(TIP_SERIES, d.units):
            pair = ToolPair(_new_punch(tip, ang, d.units), d)
            g = good(pair)
            if g is not None:
                rec = Recommendation("punch", pair, *g)
                # Same radius: the tip nearest the CAD radius (a sharper tip
                # than needed marks the inside).
                key = (rank(rec), abs(tip - bend.r_inner))
                if best is None or key < best[0]:
                    best = (key, rec)
        if best is not None:
            mates.append(best[1])

    mates.sort(key=rank)
    if mates:
        return mates[:limit]

    # Nothing you have can be half of it: a whole pair.
    die_ang = _die_angle(bend, rules, 0.0)
    if die_ang is None:
        return []
    p_ang = _punch_angle(die_ang)
    pairs = []
    for tip in _series(TIP_SERIES, units):
        punch = _new_punch(tip, p_ang, units)
        for v in _series(V_SERIES, units):
            pair = ToolPair(punch, _new_die(v, die_ang, units))
            g = good(pair)
            if g is not None:
                pairs.append((round(g[1], 3), abs(v / t - rules.vt_pref),
                              abs(tip - bend.r_inner), Recommendation("pair", pair, *g)))
    pairs.sort(key=lambda x: x[:3])
    return [x[3] for x in pairs[:limit]]
