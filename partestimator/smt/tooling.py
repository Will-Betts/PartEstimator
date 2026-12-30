"""The in-house press brake punches and dies, and which pair forms each bend.

PUNCHES AND DIES ARE SEPARATE
-----------------------------
A punch is not tied to one die. The shop keeps a rack of each and pairs them
per job -- mostly by choosing the DIE for the material and thickness, since in
air bending the die opening sets the radius, the force and the shortest
flange. So the library is two lists, and the program builds the pairs:

    shop\\punches.csv   name, tip_radius, angle, max_tons_per_ft, units, notes,
                       height, style, relief, sections, horn
    shop\\dies.csv      name, v_opening,  angle, max_tons_per_ft, units, notes,
                       width, height, sections

`units` (in or mm) applies to that row's lengths and to its rating: tons per
foot on an inch row, metric tons per meter on a millimeter row -- the way American
and European catalogs quote them. `angle` blank means 88 degrees, standard
tooling; `max_tons_per_ft` blank means no rating, so no check. Edit them in
Excel or with Tooling... on the Bends tab.

The last columns are the tools' SHAPE, for the bend sequence's collision
check (sequence.py), and are optional: punch `height` (tip to the holder),
`style` (straight or gooseneck) and `relief` (how far a gooseneck's neck is
set back from the tip line, which is what lets a return flange clear it);
die `width` and `height`. Blank cells take standard shapes (`STANDARD`).

SECTIONS: THE LENGTHS ON THE RACK
---------------------------------
`sections` lists the pieces of that tool the shop owns, in the row's units,
separated by spaces: a length, `xN` for N of them, and `L` / `R` for a horn
(ear) piece, which goes at the operator's left or right end of the punch:

    25x2 30 35 40 45 50 100 100L 100R 200 300 500

A solid tool is one piece ("48"). Blank means it can be made up to any
length, as before. A punch's `horn` is how far a horn piece's nose reaches
past its body (blank: 40 mm). The bend sequence builds each setup from these
pieces (stations.py).

THE RADIUS A PAIR FORMS
-----------------------
Worked out, never stored, because it depends on the material:

    air                  R = max(punch tip radius, air_radius_coeff * V)
    bottoming / coining  R = punch tip radius

WHEN A PAIR SUITS A BEND (`pair_problems`, errors)
--------------------------------------------------
    punch angle <= die angle                   the punch has to fit the die
    vt_min * t <= V <= vt_max * t              6t..12t by default
    die angle <= included angle - springback   it can reach the bend's angle
                                               (springback estimated per bend,
                                               springback.py)
    required load <= punch and die ratings     where ratings are given
    each flange >= 0.65 V x sin 45° / sin(included / 2)
                                               it still sits on the die
                                               shoulders at the bottom of the
                                               stroke (0.65 V square, 1.3 V
                                               at 30° included)

WHEN A PAIR WORKS BUT SHOULD NOT BE THE CHOICE (`pair_cautions`)
----------------------------------------------------------------
    air bending, punch tip < sharp_tip_t * t   a "sharp bend": the tip creases
                                               the inside instead of letting
                                               the radius float (0.63t)
    acute tooling (punch or die under 75°)     on a bend standard 75-90°
                                               tooling can reach

Never auto-picked; a caution on the Notes tab when chosen by hand.

THE AUTO-PICK (`auto_assign`)
-----------------------------
Only suitable pairs with no cautions, whose radius is within the match
tolerance of the CAD radius, and that form it the way Settings > Radius from
asks (below). In order:

    1. closest radius
    2. risk: a bend needing over 80% of the press's capacity in this V, or a
       flange within 25% of the shortest this V takes -- the pair with fewer
       of these wins (a wider V for the load, a narrower one for the flange)
    3. tip fit: the punch tip closest to the die's natural radius, either way
       -- a tip much sharper forms the same radius on paper but less
       consistently; a tip much bigger makes the sheet wrap it, in a narrow V
       that needs more force
    4. angle fit: the punch angle closest to what the bend needs (an 88°
       punch for a 90° bend, not a 30° one)
    5. the pair other bends already use (one setup fewer)
    6. the V nearest the preferred multiple of t

RADIUS FROM (air bending)
-------------------------
    either   whichever sets it (the default); tip fit prefers the two close
    die      the die: the tip no bigger than the V's natural radius -- wider
             V, less force, longer flanges, the radius moves with the material
    punch    the punch: the tip at least the natural radius -- the sheet wraps
             it; narrower V, more force, shorter flanges, a steadier radius

A bend with nothing in range stays at its CAD radius and is flagged. Any pair
can still be chosen by hand, suitable or not -- the problems are then
reported.

WHAT A BEND CARRIES
-------------------
`Bend.tool` (a `ToolPair`, or None) and `Bend.r_manual` (mm, or None) are the
choice; the allowance pass turns them into `Bend.r_actual`. With neither the
bend is formed at its CAD radius.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

MM_PER_IN = 25.4
N_PER_US_TON = 8896.44
N_PER_TONNE = 9806.65
MM_PER_FT = 304.8
MM_PER_M = 1000.0

PUNCH_FILE = "punches.csv"
DIE_FILE = "dies.csv"
PUNCH_HEADER = ("name", "tip_radius", "angle", "max_tons_per_ft", "units", "notes",
                "height", "style", "relief", "sections", "horn")
DIE_HEADER = ("name", "v_opening", "angle", "max_tons_per_ft", "units", "notes",
              "width", "height", "sections")
PUNCH_STYLES = ("straight", "gooseneck")

#: Shapes used where the library leaves them blank (mm).
STANDARD = {
    "punch_height": 101.6,          # 4 in, a common American-style punch
    "gooseneck_relief": 50.0,       # a typical neck set-back
    "die_height": 63.5,             # 2.5 in
    "horn": 40.0,                   # a horn piece's nose past its body
}


@dataclass(frozen=True)
class Piece:
    """One length of sectioned tooling on the rack (mm)."""

    length: float
    count: int = 1
    side: str = ""                  # "L" / "R": a horn piece for that end

    def label(self, units: str) -> str:
        v = _from_mm(self.length, units)
        return f"{v:.6g}{self.side}" + (f"x{self.count}" if self.count > 1 else "")


def parse_sections(text: str, units: str, where: str = "sections") -> tuple | None:
    """'25x2 30 100L 100R 500' (row units) -> Pieces in mm; blank -> None."""
    import re

    text = (text or "").strip()
    if not text:
        return None
    out: dict = {}
    for tok in re.split(r"[\s,;]+", text):
        if not tok:
            continue
        m = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)([LRlr]?)(?:[xX*](\d+))?", tok)
        if m is None:
            raise ToolingError(f"{where}: cannot read section {tok!r} -- write a "
                               f"length, L or R for a horn piece, xN for N of them")
        length = _to_mm(float(m.group(1)), units)
        if length <= 0:
            raise ToolingError(f"{where}: a section must be longer than 0")
        side = m.group(2).upper()
        n = int(m.group(3) or 1)
        if n < 1:
            raise ToolingError(f"{where}: a count must be 1 or more")
        key = (round(length, 6), side)
        out[key] = out.get(key, 0) + n
    return tuple(Piece(k[0], n, k[1]) for k, n in sorted(out.items(), key=lambda kv:
                                                         (kv[0][1], kv[0][0])))


def format_sections(pieces, units: str) -> str:
    if not pieces:
        return ""
    return " ".join(p.label(units) for p in pieces)


def standard_die_width(v_opening: float) -> float:
    """A die block's width when the library does not give it (mm)."""
    return max(v_opening + 25.0, 1.6 * v_opening)

DEFAULT_ANGLE = 88.0
#: Tooling with a punch or die angle below this is acute (30°, 45°, 60°).
ACUTE_BELOW = 75.0
#: Default sharp-bend limit on the punch tip, in thicknesses.
DEFAULT_SHARP_TIP_T = 0.63
#: Default auto-pick window: 0.030 in, held in mm.
DEFAULT_MATCH_TOL_MM = 0.030 * MM_PER_IN


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------


def _load_per_mm(rating: float | None, units: str) -> float | None:
    """A catalog rating (tons/ft or metric tons/m) as newtons per mm of bend."""
    if rating is None:
        return None
    if units == "in":
        return rating * N_PER_US_TON / MM_PER_FT
    return rating * N_PER_TONNE / MM_PER_M


def _rating_from(load: float | None, units: str) -> float | None:
    if load is None:
        return None
    if units == "in":
        return load * MM_PER_FT / N_PER_US_TON
    return load * MM_PER_M / N_PER_TONNE


@dataclass(frozen=True)
class Punch:
    name: str
    tip_radius: float               # mm
    angle: float = DEFAULT_ANGLE    # degrees
    max_load: float | None = None   # N per mm of bend; None = no rating
    units: str = "in"
    notes: str = ""
    height: float | None = None     # mm, tip to holder; None = standard
    style: str = "straight"         # or "gooseneck"
    relief: float | None = None     # mm, gooseneck set-back; None = standard
    recommended: bool = False       # a tool to buy or make (recommend.py)
    sections: tuple | None = None   # Pieces on the rack; None = any length
    horn: float | None = None       # mm, a horn piece's nose; None = standard

    @property
    def height_or_standard(self) -> float:
        return self.height or STANDARD["punch_height"]

    @property
    def horn_or_standard(self) -> float:
        return self.horn or STANDARD["horn"]

    @property
    def has_horns(self) -> bool:
        return bool(self.sections) and any(p.side for p in self.sections)

    @property
    def relief_or_standard(self) -> float:
        if self.style != "gooseneck":
            return 0.0
        return self.relief or STANDARD["gooseneck_relief"]


@dataclass(frozen=True)
class Die:
    name: str
    v_opening: float                # mm
    angle: float = DEFAULT_ANGLE
    max_load: float | None = None
    units: str = "in"
    notes: str = ""
    width: float | None = None      # mm; None = standard for its V
    height: float | None = None     # mm; None = standard
    recommended: bool = False       # a tool to buy or make (recommend.py)
    sections: tuple | None = None   # Pieces on the rack; None = any length

    @property
    def width_or_standard(self) -> float:
        return self.width or standard_die_width(self.v_opening)

    @property
    def height_or_standard(self) -> float:
        return self.height or STANDARD["die_height"]


@dataclass(frozen=True)
class ToolPair:
    """One punch in one die: what forms a bend."""

    punch: Punch
    die: Die

    @property
    def name(self) -> str:
        return f"{self.punch.name} / {self.die.name}"

    @property
    def v_opening(self) -> float:
        return self.die.v_opening

    def radius(self, material, method: str = "air") -> float:
        """The inside radius this pair forms, in mm. See the module docstring."""
        if method in ("bottoming", "coining"):
            return self.punch.tip_radius
        coeff = getattr(material, "air_radius_coeff", 0.0) or 0.0
        return max(self.punch.tip_radius, coeff * self.die.v_opening)


@dataclass
class Library:
    punches: list[Punch] = field(default_factory=list)
    dies: list[Die] = field(default_factory=list)

    def pairs(self) -> list[ToolPair]:
        return [ToolPair(p, d) for p in self.punches for d in self.dies]

    def punch(self, name: str) -> Punch | None:
        return next((p for p in self.punches if p.name == name), None)

    def die(self, name: str) -> Die | None:
        return next((d for d in self.dies if d.name == name), None)

    def __bool__(self) -> bool:
        return bool(self.punches and self.dies)


# ---------------------------------------------------------------------------
# the files
# ---------------------------------------------------------------------------


class ToolingError(ValueError):
    """A punches.csv / dies.csv row that cannot be read."""


def _number(rec: dict, key: str, where: str, required: bool) -> float | None:
    raw = (rec.get(key) or "").strip()
    if not raw:
        if required:
            raise ToolingError(f"{where}: {key} is required")
        return None
    try:
        v = float(raw)
    except ValueError:
        raise ToolingError(f"{where}: {key} must be a number, not {raw!r}") from None
    if not math.isfinite(v):
        raise ToolingError(f"{where}: {key} must be a number")
    return v


def _common(rec: dict, line: int, kind: str):
    name = (rec.get("name") or "").strip()
    if not name:
        raise ToolingError(f"{kind} line {line}: no name")
    where = f"{kind} line {line} ({name})"
    units = (rec.get("units") or "in").strip().lower()
    if units not in ("in", "mm"):
        raise ToolingError(f"{where}: units must be 'in' or 'mm', not {units!r}")
    angle = _number(rec, "angle", where, False)
    if angle is None:
        angle = DEFAULT_ANGLE
    if not 0 < angle <= 180:
        raise ToolingError(f"{where}: angle must be between 0 and 180 degrees")
    rating = _number(rec, "max_tons_per_ft", where, False)
    if rating is not None and rating <= 0:
        raise ToolingError(f"{where}: max_tons_per_ft must be positive, or blank")
    return name, where, units, angle, _load_per_mm(rating, units), \
        (rec.get("notes") or "").strip()


def _to_mm(v: float, units: str) -> float:
    return v * MM_PER_IN if units == "in" else v


def _from_mm(v: float, units: str) -> float:
    return v / MM_PER_IN if units == "in" else v


def _length(rec, key, where, units) -> float | None:
    v = _number(rec, key, where, False)
    if v is None:
        return None
    if v <= 0:
        raise ToolingError(f"{where}: {key} must be positive, or blank")
    return _to_mm(v, units)


def parse_punch(rec: dict, line: int = 0) -> Punch:
    name, where, units, angle, load, notes = _common(rec, line, "punch")
    r = _number(rec, "tip_radius", where, True)
    if r < 0:
        raise ToolingError(f"{where}: tip_radius must be >= 0")
    style = (rec.get("style") or "straight").strip().lower() or "straight"
    if style not in PUNCH_STYLES:
        raise ToolingError(f"{where}: style must be straight or gooseneck, not {style!r}")
    return Punch(name, _to_mm(r, units), angle, load, units, notes,
                 _length(rec, "height", where, units), style,
                 _length(rec, "relief", where, units),
                 sections=parse_sections(rec.get("sections") or "", units, where),
                 horn=_length(rec, "horn", where, units))


def parse_die(rec: dict, line: int = 0) -> Die:
    name, where, units, angle, load, notes = _common(rec, line, "die")
    v = _number(rec, "v_opening", where, True)
    if v <= 0:
        raise ToolingError(f"{where}: v_opening must be positive")
    return Die(name, _to_mm(v, units), angle, load, units, notes,
               _length(rec, "width", where, units), _length(rec, "height", where, units),
               sections=parse_sections(rec.get("sections") or "", units, where))


def _read(path: Path, parse) -> tuple[list, list[str]]:
    if not path.exists():
        return [], []
    items, problems, seen = [], [], set()
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for line, rec in enumerate(csv.DictReader(fh), start=2):
            if not any((v or "").strip() for v in rec.values() if isinstance(v, str)):
                continue                       # a blank line Excel left behind
            try:
                item = parse(rec, line)
            except ToolingError as exc:
                problems.append(f"{path.name}: {exc}")
                continue
            if item.name in seen:
                problems.append(f"{path.name}: line {line}: duplicate name "
                                f"{item.name!r}, skipped")
                continue
            seen.add(item.name)
            items.append(item)
    return items, problems


def library_dir() -> Path:
    from partestimator.shopdir import shop_dir

    return shop_dir()


def load_library(folder: str | Path | None = None) -> tuple[Library, list[str]]:
    """Both files from the shop folder. Missing files are an empty list."""
    folder = Path(folder) if folder is not None else library_dir()
    punches, p1 = _read(folder / PUNCH_FILE, parse_punch)
    dies, p2 = _read(folder / DIE_FILE, parse_die)
    return Library(punches, dies), p1 + p2


def ensure_files(folder: str | Path | None = None) -> None:
    """Write header-only files where there are none, so they can be found."""
    folder = Path(folder) if folder is not None else library_dir()
    for name, header in ((PUNCH_FILE, PUNCH_HEADER), (DIE_FILE, DIE_HEADER)):
        p = folder / name
        if not p.exists():
            folder.mkdir(parents=True, exist_ok=True)
            p.write_text(",".join(header) + "\n", encoding="utf-8")


def _fmt(v: float | None) -> str:
    return "" if v is None else f"{v:.6g}"


def _len_out(v: float | None, units: str) -> str:
    return "" if v is None else _fmt(_from_mm(v, units))


def save_library(lib: Library, folder: str | Path | None = None) -> None:
    folder = Path(folder) if folder is not None else library_dir()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / PUNCH_FILE).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(PUNCH_HEADER)
        for p in lib.punches:
            w.writerow((p.name, _fmt(_from_mm(p.tip_radius, p.units)), _fmt(p.angle),
                        _fmt(_rating_from(p.max_load, p.units)), p.units, p.notes,
                        _len_out(p.height, p.units), p.style,
                        _len_out(p.relief, p.units),
                        format_sections(p.sections, p.units),
                        _len_out(p.horn, p.units)))
    with (folder / DIE_FILE).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(DIE_HEADER)
        for d in lib.dies:
            w.writerow((d.name, _fmt(_from_mm(d.v_opening, d.units)), _fmt(d.angle),
                        _fmt(_rating_from(d.max_load, d.units)), d.units, d.notes,
                        _len_out(d.width, d.units), _len_out(d.height, d.units),
                        format_sections(d.sections, d.units)))


# ---------------------------------------------------------------------------
# which pairs suit a bend
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rules:
    """The shop's rules for pairing tools with a bend (Settings)."""

    tol_mm: float = DEFAULT_MATCH_TOL_MM
    vt_min: float = 6.0
    vt_max: float = 12.0
    vt_pref: float = 8.0
    springback_deg: float = 2.0
    sharp_tip_t: float = DEFAULT_SHARP_TIP_T
    radius_from: str = "either"            # "either" | "die" | "punch"
    capacity_n: float | None = None        # the press, newtons (None: unknown)
    # Springback (springback.py): estimated per bend from the material when
    # `springback_auto` and a material is given, the shop's measured value
    # for the material when there is one ((name, degrees at 90°) pairs), and
    # `springback_deg` otherwise.
    springback_auto: bool = True
    springback_measured: tuple = ()
    material: object = None
    method: str = "air"

    def margin(self, bend, radius: float | None = None) -> float:
        """Degrees the die must be tighter than `bend`'s included angle: its
        springback when formed at `radius` (default: the bend's own)."""
        if self.material is None or not (self.springback_auto or self.springback_measured):
            return self.springback_deg
        from .springback import estimate, measured_for

        measured = measured_for(self.material, dict(self.springback_measured))
        if measured is None and not self.springback_auto:
            return self.springback_deg
        r = bend.r_inner if radius is None else radius
        sb = estimate(self.material, bend.thickness, r, math.degrees(bend.angle),
                      self.method, None, measured)
        if sb is None:
            return self.springback_deg
        if sb.takes_no_set:
            return 180.0
        return sb.angle_deg

    @classmethod
    def from_opts(cls, opts, part=None) -> "Rules":
        cap = getattr(opts, "press_capacity_t", None)
        cap_n = None
        if cap:
            from .units import choose_display_unit

            unit = choose_display_unit(getattr(opts, "display_units", "auto"),
                                       getattr(part, "file_units", None))
            cap_n = float(cap) * unit.newtons_per_force_unit
        material = getattr(opts, "material", None)
        if isinstance(material, str):
            from .materials import get_material

            try:
                material = get_material(material)
            except KeyError:
                material = None
        return cls(
            tol_mm=opts.radius_match_tol,
            vt_min=opts.vt_min, vt_max=opts.vt_max, vt_pref=opts.vt_pref,
            springback_deg=opts.springback_deg,
            sharp_tip_t=getattr(opts, "sharp_tip_t", DEFAULT_SHARP_TIP_T),
            radius_from=getattr(opts, "radius_from", "either") or "either",
            capacity_n=cap_n,
            springback_auto=bool(getattr(opts, "springback_auto", True)),
            springback_measured=tuple(sorted(
                (getattr(opts, "springback_measured", None) or {}).items())),
            material=material,
            method=getattr(opts, "method", "air") or "air",
        )


#: Steering thresholds: a bend this close to the press's capacity, or a
#: flange this close to the shortest the V takes, is a risk (see above).
LOAD_RISK = 0.8
FLANGE_RISK = 1.25


def natural_radius(pair: ToolPair, material) -> float:
    return (getattr(material, "air_radius_coeff", 0.0) or 0.0) * pair.die.v_opening


def radius_from_ok(pair: ToolPair, material, method: str, mode: str) -> bool:
    """Does `pair` form the radius the way `mode` asks?"""
    if method != "air" or mode not in ("die", "punch"):
        return True
    nat = natural_radius(pair, material)
    tip = pair.punch.tip_radius
    return tip <= nat * 1.05 + 1e-9 if mode == "die" else tip >= nat * 0.95 - 1e-9


def shortest_flange(bend, part) -> float | None:
    """The narrower of the bend's two flanges, roughly (area / bend length)."""
    if part is None or bend.length_envelope <= 0:
        return None
    widths = [part.flanges[f].area / bend.length_envelope
              for f in (bend.flange_a, bend.flange_b) if f in part.flanges]
    return min(widths) if widths else None


def pair_risk(bend, pair: ToolPair, part, material, rules: Rules) -> int:
    """How many of the steering risks (see above) `pair` runs on `bend`."""
    from .materials import air_bend_tonnage, min_flange_length

    n = 0
    v = pair.die.v_opening
    if rules.capacity_n and bend.length_material > 0:
        need = air_bend_tonnage(bend.length_material, bend.thickness, v, material,
                                newtons_per_unit=1.0)
        if need > LOAD_RISK * rules.capacity_n:
            n += 1
    short = shortest_flange(bend, part)
    if short is not None:
        if short < FLANGE_RISK * min_flange_length(v, 180.0 - math.degrees(bend.angle)):
            n += 1
    return n


def needs_acute(bend, rules: Rules) -> bool:
    """Standard (75-90°) tooling cannot reach this bend with springback."""
    included = 180.0 - math.degrees(bend.angle)
    return included - rules.margin(bend) < ACUTE_BELOW - 1e-6


def pair_cautions(bend, pair: ToolPair, rules: Rules, method: str = "air") -> list[str]:
    """Why `pair` should not be the choice for `bend` though it can form it
    (see the module docstring) -- an empty list when nothing."""
    out: list[str] = []
    t = bend.thickness
    p, d = pair.punch, pair.die
    if method == "air" and t > 0 and p.tip_radius < rules.sharp_tip_t * t - 1e-9:
        out.append(f"punch tip R{p.tip_radius:.2f} mm is under {rules.sharp_tip_t:g}t "
                   f"({rules.sharp_tip_t * t:.2f} mm): a sharp bend, which creases the "
                   f"inside instead of forming the radius")
    if not needs_acute(bend, rules):
        acute = [f"{kind} {tool.angle:g}°" for kind, tool in (("punch", p), ("die", d))
                 if tool.angle < ACUTE_BELOW - 1e-6]
        if acute:
            out.append(" and ".join(acute) + " is acute tooling, and standard "
                       "tooling can form this bend")
    return out


def tip_fit(pair: ToolPair, radius: float, material=None, method: str = "air") -> float:
    """How far the punch tip is from the die's natural radius, as a fraction
    of the bigger: 0 when they match, toward 1 for a knife edge in a wide V
    or a big round tip in a narrow one. Bottoming and coining form the tip's
    radius, so any tip fits. Without a material: how much sharper the tip is
    than the radius formed."""
    tip = pair.punch.tip_radius
    if method in ("bottoming", "coining"):
        return 0.0
    if material is None:
        return max(0.0, (radius - tip) / radius) if radius > 0 else 0.0
    nat = natural_radius(pair, material)
    big = max(tip, nat)
    return abs(tip - nat) / big if big > 0 else 0.0


def angle_fit(bend, pair: ToolPair, rules: Rules) -> float:
    """Degrees between the punch angle and the widest the bend allows: 0 for
    an 88° punch on a 90° bend with 2° springback, 58 for a 30° one."""
    reach = 180.0 - math.degrees(bend.angle) - rules.margin(bend)
    return abs(min(reach, pair.die.angle) - pair.punch.angle) + \
        max(0.0, reach - pair.die.angle)


def pair_problems(bend, pair: ToolPair, part, material, rules: Rules) -> list[str]:
    """Why `pair` cannot form `bend` -- an empty list when it can."""
    from .materials import air_bend_tonnage, min_flange_length

    out: list[str] = []
    p, d = pair.punch, pair.die
    t = bend.thickness
    v = d.v_opening

    if p.angle > d.angle + 1e-6:
        out.append(f"punch angle {p.angle:g}° > die angle {d.angle:g}°")
    if t > 0:
        if v < rules.vt_min * t - 1e-9:
            out.append(f"V {v / t:.1f}t is too narrow (under {rules.vt_min:g}t)")
        elif v > rules.vt_max * t + 1e-9:
            out.append(f"V {v / t:.1f}t is too wide (over {rules.vt_max:g}t)")

    included = 180.0 - math.degrees(bend.angle)
    sb = rules.margin(bend, pair.radius(material, rules.method)
                      if material is not None else None)
    if d.angle > included - sb + 1e-6:
        out.append(f"die {d.angle:g}° cannot reach {included:.0f}° included with "
                   f"{sb:.1f}° springback (needs {included - sb:.1f}° or tighter)")

    if p.max_load is not None or d.max_load is not None:
        need = air_bend_tonnage(1.0, t, v, material, newtons_per_unit=1.0)  # N per mm
        for tool, kind in ((p, "punch"), (d, "die")):
            if tool.max_load is not None and need > tool.max_load:
                out.append(f"{kind} rated {_rating_from(tool.max_load, tool.units):.1f} "
                           f"{'tons/ft' if tool.units == 'in' else 't/m'}, bend needs "
                           f"{_rating_from(need, tool.units):.1f}")

    if part is not None and bend.length_envelope > 0:
        shortest = min_flange_length(v, 180.0 - math.degrees(bend.angle))
        for fid in (bend.flange_a, bend.flange_b):
            fl = part.flanges.get(fid)
            if fl is None:
                continue
            width = fl.area / bend.length_envelope
            if width < shortest:
                out.append(f"flange {fid} ~{width:.1f} mm is under the "
                           f"{shortest:.1f} mm a {v:.1f} mm V needs")
                break
    return out


@dataclass(frozen=True)
class Candidate:
    pair: ToolPair
    radius: float          # mm
    diff: float            # |radius - CAD radius|
    in_range: bool         # within the match tolerance
    problems: tuple[str, ...]
    cautions: tuple[str, ...] = ()
    tip: float = 0.0       # tip_fit
    angle: float = 0.0     # angle_fit
    risk: int = 0          # pair_risk
    mode_ok: bool = True   # forms the radius the way Radius from asks

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def pickable(self) -> bool:
        """Suits the bend, with nothing that rules it out of the auto-pick."""
        return not self.problems and not self.cautions and self.mode_ok

    def quality(self) -> tuple:
        """The auto-pick's order before setups: radius, risk, tip, angle."""
        return (round(self.diff, 3), self.risk, round(self.tip, 2), round(self.angle, 1))


def candidates(bend, lib: Library, part, material, method: str,
               rules: Rules) -> list[Candidate]:
    """Every pair for this bend, suitable ones first, then by closeness."""
    out = []
    t = bend.thickness or 1.0
    for pair in lib.pairs():
        r = pair.radius(material, method)
        diff = abs(r - bend.r_inner)
        out.append(Candidate(
            pair, r, diff, diff <= rules.tol_mm + 1e-9,
            tuple(pair_problems(bend, pair, part, material, rules)),
            tuple(pair_cautions(bend, pair, rules, method)),
            tip_fit(pair, r, material, method), angle_fit(bend, pair, rules),
            pair_risk(bend, pair, part, material, rules),
            radius_from_ok(pair, material, method, rules.radius_from),
        ))
    out.sort(key=lambda c: (not c.ok, bool(c.cautions), not c.mode_ok, not c.in_range,
                            *c.quality(),
                            abs(c.pair.v_opening / t - rules.vt_pref), c.pair.name))
    return out


def needs_rec(bend, lib: Library, part, material, method: str, rules: Rules) -> bool:
    """No library pair suits `bend` within the match tolerance, so tooling
    to buy or make is worth recommending (recommend.py)."""
    return not any(c.pickable and c.in_range
                   for c in candidates(bend, lib, part, material, method, rules))


def auto_assign(part, lib: Library, material, method: str, rules: Rules) -> None:
    """Put every bend on its best suitable, in-range pair, or leave it at the
    CAD radius. See the module docstring for the order of preference."""
    from .materials import get_material

    mat = get_material(material) if isinstance(material, str) else material
    bends = list(part.bends.values())
    for b in bends:
        b.r_manual = None
        b.tool = None
        b.radius_matched = None if not lib else False

    if not lib:
        return

    usable = {
        b.id: [c for c in candidates(b, lib, part, mat, method, rules)
               if c.pickable and c.in_range]
        for b in bends
    }
    # First pass: each bend's own best. Its choices are the "already used"
    # count that breaks ties in the second.
    first = {bid: (cs[0] if cs else None) for bid, cs in usable.items()}
    used: dict[str, int] = {}
    for c in first.values():
        if c is not None:
            used[c.pair.name] = used.get(c.pair.name, 0) + 1

    for b in bends:
        cs = usable[b.id]
        if not cs:
            continue
        best = cs[0].quality()
        tied = [c for c in cs if c.quality() == best]
        own = first[b.id].pair.name

        def by_others(c, own=own):
            # Its own first choice does not count: what matters is whether
            # ANOTHER bend already needs this pair.
            return used.get(c.pair.name, 0) - (1 if c.pair.name == own else 0)

        pick = max(tied, key=by_others)          # stable: the first best wins
        b.tool = pick.pair
        b.radius_matched = True


# ---------------------------------------------------------------------------
# per-bend choices and labels
# ---------------------------------------------------------------------------


def set_tool(bend, pair: ToolPair | None) -> None:
    """Form this bend with `pair` (None: back to the CAD radius)."""
    bend.tool = pair
    bend.r_manual = None


def set_manual(bend, r_mm: float) -> None:
    """Form this bend at a radius typed in by hand, with no library tooling."""
    if r_mm <= 0:
        raise ValueError("radius must be positive")
    bend.tool = None
    bend.r_manual = float(r_mm)


def resolve_radius(bend, material, method: str) -> tuple[float, str]:
    """(radius_mm, source) for this bend: 'tool', 'manual' or 'cad'."""
    if bend.tool is not None:
        return bend.tool.radius(material, method), "tool"
    if bend.r_manual is not None:
        return bend.r_manual, "manual"
    return bend.r_inner, "cad"


def tool_label(bend) -> str:
    """What the bend is formed with, for tables, reports and DXF notes."""
    if bend.tool is not None:
        return bend.tool.name
    if bend.r_manual is not None:
        return "MANUAL"
    return "CAD"


def setup_count(part) -> int:
    """Distinct brake setups: one per punch/die pair. A bend without tooling
    (manual or CAD radius) still needs some, and bends sharing a radius can
    share it, so each distinct radius among those counts once."""
    keys = set()
    for b in part.bends.values():
        if b.tool is not None:
            keys.add(("pair", b.tool.name))
        else:
            keys.add(("r", round(b.r_actual or b.r_inner, 3)))
    return len(keys)
