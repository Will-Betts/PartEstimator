"""Approximate door-to-door cycle time from the extracted geometry.

This is a BOTTOM-UP estimate built from published cutting data. It is not
a fitted model and it does not know anything about your shop. Treat it as
a physically-grounded starting point and a sanity check on the regression
you will eventually fit against real job records -- which is why the
export carries both `estimated_cycle_time_min` (this) and the blank
`cycle_time_min` (measured). The gap between them is the interesting
quantity.

TIME BASIS: door-to-door per part.

    machine cycle = cut time + rapids + tool changes
    door-to-door  = machine cycle + load/unload

THE FIVE CUTTING TERMS

  1. Outside roughing   (stock_volume - hull_volume) / MRR_open
     Clearing down to the part's convex envelope. Big tool, full width,
     open air, so this runs at the full rate.

  2. Pocket roughing    (hull_volume - part_volume) / MRR_pocket
     Everything enclosed by the envelope: pockets, bores, slots. The
     tool is radially buried and chip evacuation is poor, so the rate is
     derated hard against open milling.

  3. Planar finishing    area_planar / (stepover x feed)
     Flat faces only: floors and walls. Finished with the 0.500" flat
     end mill at a wide stepover, so it is fast per square inch.
     Calibrated by calibrate_finishing.

  4. Curved and freeform finishing   area / (scallop stepover x feed)
     Every non-planar face -- cylinders, cones, spheres, tori and
     freeform -- with the ball nose, stepover set by the SCALLOP HEIGHT
     the Ra target allows. This is the term that explodes on a tight
     finish: halving the allowed scallop doubles the pass count. Hole
     walls are left to the hole term. Calibrated by calibrate_finishing.

  5. Hole time           sum over holes of depth / (ipr x rpm)
     Plus a peck penalty past 4x diameter, where the drill has to
     retract to clear chips.

MRR IS BOUNDED TWO WAYS and the estimator takes the lower:

    power bound = (spindle_hp x drive_efficiency) / unit_power
    tool bound  = ae x ap x feed_rate

On a 25 hp 40-taper in aluminium the power bound lands near 70 in^3/min
and the tool bound near 20, so the tool is the constraint and quoting
horsepower would overstate the rate three-fold. In titanium the two
converge and power starts to matter. Reporting which bound won, per
term, is part of the output.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import access as access_mod
from . import stock_faces
from . import shop

MM_PER_IN = 25.4

# --------------------------------------------------------------- machine
# A 40-taper VMC, the configuration the estimates were scoped to.
DEFAULT_SPINDLE_HP = 22.0
# Belt/gear losses between motor plate rating and the cut. 0.85 is the
# usual assumption for a direct-drive or belted 40-taper.
DRIVE_EFFICIENCY = 0.85

# Turn-mill: the main spindle turns, live tooling does the milled
# features at a fraction of the main spindle's power.
DEFAULT_LATHE_HP = 25.0
LIVE_TOOL_HP = 8.0

# ------------------------------------------------------------- tooling
# The assumed tool set. These are what the published sfm/ipt figures in
# machining_rates.csv were quoted against, so they belong together.
ROUGH_TOOL_DIA_IN = 0.625
ROUGH_TOOL_FLUTES = 4
# Radial and axial engagement as fractions of tool diameter. A 30%
# stepover at full flute depth is a conventional roughing cut; it is not
# high-efficiency/trochoidal, which would take a much smaller ae at a
# much higher feed.
ROUGH_RADIAL_FRACTION = 0.30
ROUGH_AXIAL_FRACTION = 1.00

# Pocketing derate: buried tool, worse chip evacuation, more corner
# slowdown. Sits in the middle of the 40-60% band quoted for enclosed
# milling against open-face milling.
POCKET_MRR_FRACTION = 0.50

FINISH_TOOL_DIA_IN = 0.500
FINISH_TOOL_FLUTES = 4
# Flat-tool finishing stepover on analytic faces.
FINISH_ANALYTIC_STEPOVER_FRACTION = 0.65
BALL_TOOL_RADIUS_IN = 0.250

# Finishing runs lighter than roughing, so the per-tooth load drops.
FINISH_IPT_FRACTION = 0.60
# ... and the surface speed rises, since there is almost no radial load.
FINISH_SFM_FRACTION = 1.25

# --------------------------------------------------------------- holes
# Past this depth-to-diameter ratio a drill must peck, which costs
# retract and re-approach time on every peck.
PECK_DEPTH_RATIO = 4.0
PECK_TIME_PENALTY = 0.35      # fraction added to drill time once pecking

# ------------------------------------------------------- non-cutting
TOOL_CHANGE_S = 6.0           # chip-to-chip on a typical 40-taper carousel
RAPID_FRACTION = 0.15         # rapids/approach/retract as a share of cut time
MIN_LOAD_UNLOAD_MIN = 0.50    # a small part in a vise
LOAD_UNLOAD_PER_LB_MIN = 0.08 # heavier parts take longer to handle

# Surface finish tiers, micro-inches Ra. The scallop height a finish
# allows is what sets the ball-nose stepover.
FINISH_TIERS_UIN = (250.0, 125.0, 63.0, 32.0, 16.0)


#: Terms done by hand at the open door: in door-to-door, not in the
#: machine cycle, and never charged the rapid allowance.
HAND_TERMS = ("Deburring", "Tab break-off")

# --------------------------------------------------------- shop factors
# Three things a shop knows about itself that the published cutting data
# cannot: how it really cuts each material, what a tight tolerance costs it,
# and the fixed minutes every part takes at the machine. All are neutral
# (1.0, 1.0, 0) as shipped; shop tuning fits them to measured parts.

#: Material families (data/materials.csv `family`) -> the shop-profile key
#: of their machinability factor.
MACHINABILITY_FAMILIES = ("Aluminum", "Steel", "Stainless", "Titanium",
                          "Superalloy", "Copper", "Plastic")

#: Tolerance tiers, tightest first: (at or below this many inches, key).
#: Looser than the last tier is the reference, 1.0.
TOLERANCE_TIERS = ((0.0005, "tolerance_factor_0005in"),
                   (0.0010, "tolerance_factor_001in"),
                   (0.0020, "tolerance_factor_002in"))

#: Terms a tight tolerance slows: the passes that hold the size.
TOLERANCE_TERMS = ("Spring pass", "Holes", "ID boring", "Finish turning",
                   "Live-tool finishing")


def _slug(text: str) -> str:
    out, last = [], "_"
    for ch in text.lower():
        ch = ch if ch.isalnum() else "_"
        if ch == "_" and last == "_":
            continue
        out.append(ch)
        last = ch
    return "".join(out).strip("_")


def machinability_family_key(family: str) -> str:
    return f"machinability_{_slug(family)}"


def machinability_material_key(material: str) -> str:
    """Per-material refinement of the family's factor, e.g.
    machinability_material_stainless_17_4ph_h900. Not in the shipped
    profile (1.0 when absent); shop tuning writes it when the library
    has enough of that material."""
    from partestimator.materials_db import canonical

    return f"machinability_material_{_slug(canonical(material) or material)}"


def material_family(material: str) -> str:
    from partestimator.materials_db import get

    rec = get(material) if material else None
    return rec.family if rec is not None else ""


def machinability_factor(profile, material: str) -> tuple[float, str]:
    """(cutting-time multiplier, description) for this material: the
    family's factor times the material's own. 1.0 when neither is set."""
    if profile is None or not material:
        return 1.0, ""
    family = material_family(material)
    fam = profile.get(machinability_family_key(family), 1.0) if family else 1.0
    own = profile.get(machinability_material_key(material), 1.0)
    fam = fam if fam > 0 else 1.0
    own = own if own > 0 else 1.0
    bits = []
    if abs(fam - 1.0) > 1e-9:
        bits.append(f"{family} x{fam:.2f}")
    if abs(own - 1.0) > 1e-9:
        bits.append(f"{material} x{own:.2f}")
    return fam * own, ", ".join(bits)


def tolerance_factor(profile, tolerance_in: float | None) -> tuple[float, str]:
    """(finishing multiplier, tier key) for the tightest tolerance."""
    if profile is None or tolerance_in is None or tolerance_in <= 0:
        return 1.0, ""
    for limit, key in TOLERANCE_TIERS:
        if tolerance_in <= limit * (1.0 + 1e-6):
            v = profile.get(key, 1.0)
            return (v if v > 0 else 1.0), key
    return 1.0, ""


def is_tolerance_term(name: str) -> bool:
    return name.startswith("Finishing") or name in TOLERANCE_TERMS


def apply_shop_factors(est, profile, material: str, tolerance_in: float | None) -> None:
    """Scale the cutting terms already in `est` by the shop's machinability
    for the material, and the size-holding passes by the tolerance tier.
    Hand work and indexing are not cutting, so are left alone. Called once,
    before the totals are added up."""
    mach, mach_note = machinability_factor(profile, material)
    tol, tol_key = tolerance_factor(profile, tolerance_in)
    est.machinability = mach
    est.tolerance_factor = tol
    if mach == 1.0 and tol == 1.0:
        return
    for t in est.terms:
        if t.name in HAND_TERMS:
            continue
        f, notes = 1.0, []
        if mach != 1.0:
            f *= mach
            notes.append(f"machinability {mach_note}")
        if tol != 1.0 and is_tolerance_term(t.name):
            f *= tol
            notes.append(f"tolerance {tolerance_in:g} in x{tol:.2f}")
        if f != 1.0:
            t.minutes *= f
            t.detail = (t.detail + "; " if t.detail else "") + "shop: " + ", ".join(notes)


#: The finishing term charged on small detail (estimate_cycle_time, 4c).
DETAIL_TERM = "Finishing, detail"
#: Fillets and edge rounds, one pass along the edge (see estimate step 4).
BLEND_TERM = "Finishing, fillets and rounds"


def detail_minutes(features: dict, profile):
    """(minutes, edge length in, regions, s per in, s per region) of the
    detail term, or None when it charges nothing: its rates are 0, or the
    part was captured before the detail was measured."""
    if not profile or "detail_region_count" not in features:
        return None
    s_in = max(profile.get("detail_edge_s_per_in", 0.0), 0.0)
    s_face = max(profile.get("detail_face_s", 0.0), 0.0)
    length = float(features.get("detail_edge_length_in") or 0.0)
    regions = int(features.get("detail_region_count") or 0)
    minutes = (length * s_in + regions * s_face) / 60.0
    if minutes <= 0:
        return None
    return minutes, length, regions, s_in, s_face


def part_overhead_minutes(profile) -> float:
    """Fixed minutes per part at the machine beyond load/unload: in-process
    inspection, marking, paperwork. 0 as shipped."""
    return max(profile.get("part_overhead_min", 0.0), 0.0) if profile else 0.0


def between_operations_minutes(profile, operations: int) -> float:
    """A milled part's time at the machine between one operation and the
    next, beyond load/unload: turning it over, blowing out the chips,
    re-clamping and re-indicating. Once per operation after the first; 0 as
    shipped (between_operations_min)."""
    per = max(profile.get("between_operations_min", 0.0), 0.0) if profile else 0.0
    return per * max(int(operations) - 1, 0)


def thin_part_minutes(profile, features: dict, operations: int):
    """(minutes, thinness) for a thin milled part: the setup care a part
    with thin walls or floors takes in each operation -- soft jaws or a
    vacuum plate, light step-downs, chatter, checking it has not moved.
    thinness is the thin-wall scan's thin_area_fraction: the share of the
    measured surface below the scan threshold (1/16"), the same figure the
    part diagnostic shows. It is 0 below MIN_THIN_AREA_FRACTION, where the
    part is not flagged thin-walled; minutes = thin_part_op_min x thinness
    x operations. 0 as shipped."""
    per = max(profile.get("thin_part_op_min", 0.0), 0.0) if profile else 0.0
    frac = features.get("thin_area_fraction")
    if frac is None:
        return 0.0, 0.0
    thinness = min(max(float(frac), 0.0), 1.0)
    if thinness < MIN_THIN_AREA_FRACTION:
        return 0.0, 0.0
    return per * thinness * max(int(operations), 1), thinness


#: Below this thin area fraction the part is not thin-walled (matches
#: features.MIN_THIN_AREA_FRACTION and the has_thin_walls flag).
MIN_THIN_AREA_FRACTION = 0.01


def fixture_plan(results: dict | None):
    """The tabbed-fixturing plan in `results` (geometry/fixture.py), as a
    FixturePlan, or None when the part is not tabbed."""
    fx = (results or {}).get("fixture")
    if fx is None:
        return None
    if isinstance(fx, dict):
        from .fixture import FixturePlan

        fx = FixturePlan.from_dict(fx)
    return fx


def auto_removal_type(results: dict, profile=None) -> tuple[str, str]:
    """("mill" or "lathe", why). Round stock with most of its surface turned
    is lathe work; everything else is milled."""
    derived_feats = results.get("derived") or {}
    frac = float(derived_feats.get("turned_area_fraction") or 0.0)
    stock = results.get("stock")
    round_stock = (stock.is_round if stock is not None
                   else results.get("primary") == "cylindrical")
    threshold = profile.get("turn_auto_fraction", 0.5) if profile else 0.5
    if round_stock and frac >= threshold:
        return "lathe", f"Auto: Lathe — round stock, {frac:.0%} of the surface is turned."
    if round_stock:
        return "mill", (f"Auto: Mill — round stock, but only {frac:.0%} of the surface is "
                        f"turned (needs {threshold:.0%}).")
    return "mill", "Auto: Mill — not round stock."


def rpm_from_sfm(sfm: float, diameter_in: float) -> float:
    """RPM = 3.82 x sfm / diameter."""
    if diameter_in <= 0:
        return 0.0
    return 3.82 * sfm / diameter_in


def scallop_stepover_in(ra_uin: float, ball_radius_in: float = BALL_TOOL_RADIUS_IN) -> float:
    """Ball-nose stepover that leaves a scallop consistent with an Ra target.

    Geometry: for stepover ae and ball radius R, the cusp left between
    passes is h = R - sqrt(R^2 - (ae/2)^2), which inverts to

        ae = 2 x sqrt(2 R h - h^2)

    The link from Ra to peak cusp height h is the approximation
    h ~= 4 x Ra -- a cusp is a near-triangular profile, whose average
    roughness is roughly a quarter of its peak height. That is a rule of
    thumb, not a standard, and it is the single loosest assumption in
    this module: it is the reason a tight-finish estimate should be
    trusted less than a roughing estimate.
    """
    ra_in = max(float(ra_uin), 1.0) * 1e-6
    h = 4.0 * ra_in
    R = max(float(ball_radius_in), 1e-6)
    h = min(h, R * 0.5)                      # cusp cannot approach the radius
    inner = 2.0 * R * h - h * h
    if inner <= 0:
        return 1e-4
    return max(2.0 * math.sqrt(inner), 1e-4)


@dataclass
class TimeTerm:
    """One line of the estimate, with the arithmetic kept visible."""
    name: str
    minutes: float = 0.0
    quantity: float = 0.0        # in^3, in^2 or in, depending on the term
    quantity_units: str = ""
    rate: float = 0.0            # in^3/min or in^2/min or in/min
    rate_units: str = ""
    limited_by: str = ""         # "power", "tool", or "" where not applicable
    detail: str = ""


@dataclass
class CycleEstimate:
    terms: list[TimeTerm] = field(default_factory=list)
    cut_minutes: float = 0.0
    rapid_minutes: float = 0.0
    tool_change_minutes: float = 0.0
    load_unload_minutes: float = 0.0
    machine_cycle_minutes: float = 0.0
    door_to_door_minutes: float = 0.0
    material: str = ""
    removal_type: str = ""
    finish_uin: float = 0.0
    operations: int = 1
    calibration: float = 1.0
    index_minutes: float = 0.0
    deburr_minutes: float = 0.0
    part_overhead_minutes: float = 0.0
    between_ops_minutes: float = 0.0  # milled parts: per operation after the first
    thin_part_minutes: float = 0.0    # milled parts with thin walls (thin_part_minutes)
    thinness: float = 0.0
    machinability: float = 1.0       # shop factor applied to the cutting terms
    tolerance_factor: float = 1.0    # shop factor applied to the size-holding passes
    tool_count: int = 0
    rapid_fraction: float = RAPID_FRACTION
    warnings: list[str] = field(default_factory=list)
    # Area the stock leaves as it came, so not finished (stock_faces.py).
    stock_surface_in2: float = 0.0
    stock_surface_note: str = ""

    def as_rows(self) -> list[tuple[str, str, str]]:
        """(label, value, note) triples for display."""
        rows = [(t.name, f"{t.minutes:,.2f} min", t.detail)
                for t in self.terms if t.name not in HAND_TERMS]
        if self.stock_surface_in2 > 0:
            rows.append(("Left as stock", f"{self.stock_surface_in2:,.2f} in²",
                         self.stock_surface_note))
        rows.append(("Cut subtotal", f"{self.cut_minutes:,.2f} min", ""))
        rows.append(("Rapids / approach", f"{self.rapid_minutes:,.2f} min",
                     f"{self.rapid_fraction:.0%} of cut time"))
        rows.append(("Tool changes", f"{self.tool_change_minutes:,.2f} min",
                     f"{self.tool_count} tool(s)"
                     + (f" x {self.operations} ops" if self.operations > 1 else "")))
        rows.append(("Machine cycle", f"{self.machine_cycle_minutes:,.2f} min",
                     f"{self.operations} operation(s)" if self.operations > 1 else ""))
        rows.append(("Load / unload", f"{self.load_unload_minutes:,.2f} min",
                     f"x{self.operations} setups" if self.operations > 1 else ""))
        for t in self.terms:
            if t.name in HAND_TERMS and t.minutes > 0:
                rows.append((t.name, f"{t.minutes:,.2f} min",
                             "hand work at the open door — outside the machine cycle"
                             + (f"; {t.detail}" if t.name != "Deburring" else "")))
        if self.between_ops_minutes > 0:
            rows.append(("Between operations", f"{self.between_ops_minutes:,.2f} min",
                         f"{self.operations - 1} x between_operations_min: flip, clear "
                         f"chips, re-clamp"))
        if self.thin_part_minutes > 0:
            rows.append(("Thin part", f"{self.thin_part_minutes:,.2f} min",
                         f"{self.thinness:.0%} of area thin x thin_part_op_min x "
                         f"{self.operations} op(s): workholding, light cuts"))
        if self.part_overhead_minutes > 0:
            rows.append(("Per-part overhead", f"{self.part_overhead_minutes:,.2f} min",
                         "inspection and handling per part (part_overhead_min)"))
        if self.machinability != 1.0:
            rows.append(("Shop machinability", f"x{self.machinability:,.2f}",
                         "applied to the cutting terms above (shop tuning)"))
        if self.tolerance_factor != 1.0:
            rows.append(("Tolerance factor", f"x{self.tolerance_factor:,.2f}",
                         "applied to finishing and holes above (shop tuning)"))
        if self.calibration != 1.0:
            rows.append(("Shop calibration", f"x{self.calibration:,.2f}",
                         "calibrate_overall (shop profile or shop tuning)"))
        rows.append(("DOOR TO DOOR", f"{self.door_to_door_minutes:,.2f} min", ""))
        return rows


def clamp_rpm(rpm: float, profile=None) -> tuple[float, bool]:
    """Spindle speed the machine can actually deliver.

    Without this, a small tool at a high published surface speed is
    modelled spinning faster than the spindle turns -- a 0.190 in drill
    at 680 sfm asks for 13,672 rpm on a 12,000 rpm machine, and the
    resulting feed is one the machine will never command.
    """
    ceiling = profile.get("spindle_max_rpm", 0.0) if profile else 0.0
    if ceiling > 0 and rpm > ceiling:
        return ceiling, True
    return rpm, False


def clamp_feed(feed_ipm: float, profile=None) -> float:
    cap = profile.get("max_cutting_feed_ipm", 0.0) if profile else 0.0
    return min(feed_ipm, cap) if cap > 0 else feed_ipm


def _mrr_open(table, material: str, removal_type: str, spindle_hp: float,
               profile=None):
    """Open-face roughing MRR in in^3/min, and which bound set it.

    Returns the AVERAGE rate over a real toolpath, not the peak. The
    difference is the duty factor, and it is the largest correction in
    this module -- see geometry/shop.py for why a published rate is a
    peak rate.
    """
    unit_power = table.value(material, removal_type, "unit_power")
    sfm = table.value(material, removal_type, "rough_open_sfm")
    ipt = table.value(material, removal_type, "rough_open_ipt")
    if not (unit_power and sfm and ipt):
        return None, "", ""

    efficiency = profile.get("drive_efficiency", DRIVE_EFFICIENCY) if profile else DRIVE_EFFICIENCY
    power_bound = (spindle_hp * efficiency) / unit_power

    rpm, clamped = clamp_rpm(rpm_from_sfm(sfm, ROUGH_TOOL_DIA_IN), profile)
    feed_ipm = clamp_feed(rpm * ROUGH_TOOL_FLUTES * ipt, profile)
    ae = ROUGH_TOOL_DIA_IN * ROUGH_RADIAL_FRACTION
    ap = ROUGH_TOOL_DIA_IN * ROUGH_AXIAL_FRACTION
    tool_bound = ae * ap * feed_ipm

    if tool_bound <= power_bound:
        peak, bound = tool_bound, "tool"
        detail = (f"{ROUGH_TOOL_DIA_IN:.3f}\" {ROUGH_TOOL_FLUTES}FL at {sfm:,.0f} sfm"
                  f"{' (rpm clamped)' if clamped else ''}, "
                  f"{ipt:.4f} ipt -> {feed_ipm:,.0f} ipm, "
                  f"ae {ae:.3f}\" x ap {ap:.3f}\"")
    else:
        peak, bound = power_bound, "power"
        detail = (f"{spindle_hp:.0f} hp x {efficiency:.2f} / {unit_power:.2f} "
                  f"hp per in3/min")

    duty = profile.get("rough_open_duty", 1.0) if profile else 1.0
    return peak * duty, bound, detail + f", duty {duty:.0%}"


def finish_ra_factor(finish_uin: float, profile=None) -> float:
    """How much more a tight finish costs on an ANALYTIC surface.

    This one is empirical and says so. The geometry says analytic
    finishing should be insensitive to the Ra target: a flat tool leaves
    a flat floor, so the stepover creates no cusp at all, and the
    feed-direction marks work out near 1 uin Ra -- far below any target
    anyone asks for. By cusp theory alone, a 16 uin wall and a 125 uin
    wall cost the same.

    They do not, in a real shop. A tight finish means a lighter radial
    depth to keep the tool from deflecting, a slower feed to stay out of
    chatter, sharper tooling changed more often, and often a spring pass
    (charged separately). None of that is geometry, so it is a lookup
    rather than a formula, interpolated between the tiers in
    shop_profile.csv and meant to be tuned against measured parts.

    Contrast this with the FREEFORM term, where the Ra target drives a
    genuine geometric scallop and the stepover really does change.
    """
    if profile is None:
        return 1.0
    tiers = []
    for ra in FINISH_TIERS_UIN:                     # 250, 125, 63, 32, 16
        label = f"{ra:.0f}".rstrip("0").rstrip(".") if ra >= 1 else str(ra)
        key = f"finish_ra_factor_{int(ra)}uin"
        if key in profile.values:
            tiers.append((float(ra), profile.get(key)))
    if not tiers:
        return 1.0
    tiers.sort(key=lambda kv: kv[0])                # ascending Ra
    ra = max(float(finish_uin), 0.1)
    if ra <= tiers[0][0]:
        return tiers[0][1]
    if ra >= tiers[-1][0]:
        return tiers[-1][1]
    for (ra_lo, f_lo), (ra_hi, f_hi) in zip(tiers, tiers[1:]):
        if ra_lo <= ra <= ra_hi:
            # Interpolate in log(Ra); the tiers are roughly a geometric
            # series, so linear interpolation would bias toward the
            # coarser end of each interval.
            t = (math.log(ra) - math.log(ra_lo)) / (math.log(ra_hi) - math.log(ra_lo))
            return f_lo + t * (f_hi - f_lo)
    return 1.0


def _finish_rate_analytic(table, material: str, removal_type: str,
                           profile=None, finish_uin: float = 125.0,
                           tool_dia_in: float | None = None, flutes: int | None = None,
                           stepover_fraction: float | None = None) -> tuple[float, str]:
    """in^2/min for flat-tool finishing of analytic faces.

    `tool_dia_in` defaults to the standard finisher. Passing a smaller
    one is how the small-cutter term is priced -- and the rpm clamp
    inside is what makes that genuinely slow rather than merely
    proportionally slower.
    """
    dia = tool_dia_in or FINISH_TOOL_DIA_IN
    sfm = table.value(material, removal_type, "rough_open_sfm")
    ipt = table.value(material, removal_type, "rough_open_ipt")
    if not (sfm and ipt):
        return 0.0, ""
    sfm *= FINISH_SFM_FRACTION
    ipt *= FINISH_IPT_FRACTION
    rpm, clamped = clamp_rpm(rpm_from_sfm(sfm, dia), profile)
    feed_ipm = clamp_feed(rpm * (flutes or FINISH_TOOL_FLUTES) * ipt, profile)
    stepover = dia * (stepover_fraction or FINISH_ANALYTIC_STEPOVER_FRACTION)
    duty = profile.get("finish_duty", 1.0) if profile else 1.0
    ra_factor = finish_ra_factor(finish_uin, profile)
    rate = stepover * feed_ipm * duty / (ra_factor if ra_factor > 0 else 1.0)
    return rate, (
        f"{dia:.3f}\" flat at {sfm:,.0f} sfm"
        f"{' (rpm clamped)' if clamped else ''}, "
        f"stepover {stepover:.3f}\" -> {feed_ipm:,.0f} ipm, duty {duty:.0%}, "
        f"{finish_uin:.0f} µin Ra factor ×{ra_factor:.2f}")


def _finish_rate_freeform(table, material: str, removal_type: str,
                           finish_uin: float, profile=None,
                           ball_radius_in: float | None = None) -> tuple[float, str]:
    """in^2/min for ball-nose finishing, stepover driven by the Ra target.

    `ball_radius_in` defaults to the standard ball. A smaller one prices
    the small-cutter term: its scallop stepover shrinks with the radius,
    and the rpm clamp takes its surface speed down as well.
    """
    radius = ball_radius_in or BALL_TOOL_RADIUS_IN
    sfm = table.value(material, removal_type, "rough_open_sfm")
    ipt = table.value(material, removal_type, "rough_open_ipt")
    if not (sfm and ipt):
        return 0.0, ""
    sfm *= FINISH_SFM_FRACTION
    ipt *= FINISH_IPT_FRACTION
    # Chip load scales with the tool: a 1/8" ball cannot take the feed per
    # tooth of a 1/2" one without breaking.
    ipt *= min(1.0, radius / BALL_TOOL_RADIUS_IN)
    rpm, clamped = clamp_rpm(rpm_from_sfm(sfm, radius * 2.0), profile)
    feed_ipm = clamp_feed(rpm * FINISH_TOOL_FLUTES * ipt, profile)
    duty = profile.get("finish_duty", 1.0) if profile else 1.0
    feed_ipm *= duty
    stepover = scallop_stepover_in(finish_uin, radius)
    detail = (f"{radius * 2:.3f}\" ball at {sfm:,.0f} sfm"
              f"{' (rpm clamped)' if clamped else ''}, "
              f"{finish_uin:.0f} µin Ra -> stepover {stepover:.4f}\", "
              f"{feed_ipm:,.0f} ipm")
    return stepover * feed_ipm, detail


@dataclass
class FinishAreas:
    """The finished surface, in^2, split by the tool that finishes it."""
    planar: float = 0.0       # flat faces: the 0.500" end mill
    curved: float = 0.0       # cylinders, cones, spheres, tori, other: the ball
    freeform: float = 0.0     # BSpline / Bezier: the ball
    hole_walls: float = 0.0   # bore walls left out: the hole term times them


def finishing_areas(features: dict, results: dict | None = None) -> FinishAreas:
    """Planar, curved and freeform area to finish.

    Curved is every non-planar face that is not freeform: analytic area
    less planar, plus the 'other' surface types (revolution, extrusion,
    offset), less the walls of the detected holes, which are drilled and
    timed by the hole term rather than surfaced. Features without the
    per-type split (no area_planar_in2) count all analytic area as planar.
    """
    analytic = float(features.get("area_analytic_in2") or 0.0)
    planar = features.get("area_planar_in2")
    planar = analytic if planar is None else min(float(planar), analytic)
    other = float(features.get("area_other_surface_in2") or 0.0)
    walls = 0.0
    for h in (results or {}).get("holes") or []:
        dia = float(getattr(h, "nominal_diameter_mm", 0.0) or 0.0)
        depth = float(getattr(h, "depth_mm", 0.0) or 0.0)
        walls += math.pi * dia * depth / MM_PER_IN ** 2
    raw_curved = max(analytic - planar, 0.0) + other
    walls = min(walls, raw_curved)
    return FinishAreas(planar=planar, curved=raw_curved - walls,
                       freeform=float(features.get("area_freeform_in2") or 0.0),
                       hole_walls=walls)


def estimate_cycle_time(features: dict, results: dict, table,
                         material: str, finish_uin: float,
                         removal_type: str = "mill",
                         spindle_hp: float | None = None,
                         load_unload_min: float | None = None,
                         profile=None,
                         operations: int | None = None,
                         tapped_override: int | None = None,
                         tolerance_in: float | None = None) -> CycleEstimate:
    """Builds the term-by-term estimate.

    `features` is the derived feature vector, `results` the raw analysis
    dict, `table` a loaded RateTable, `profile` a loaded ShopProfile.
    `tolerance_in` (the tightest tolerance) picks the shop's tolerance
    factor; None or 0 is the reference tier.
    """
    if removal_type == "lathe":
        # Turning is priced by its own model -- see geometry/turn_time.py.
        from . import turn_time

        return turn_time.estimate_turning(
            features, results, table, material, finish_uin, profile,
            operations=operations, tapped_override=tapped_override,
            load_unload_min=load_unload_min, tolerance_in=tolerance_in)

    est = CycleEstimate(material=material, removal_type=removal_type,
                        finish_uin=float(finish_uin))

    def p(key, default=0.0):
        return profile.get(key, default) if profile else default

    if spindle_hp is None:
        if profile:
            spindle_hp = p("lathe_hp", DEFAULT_LATHE_HP) if removal_type == "lathe" \
                else p("spindle_hp", DEFAULT_SPINDLE_HP)
        else:
            spindle_hp = DEFAULT_LATHE_HP if removal_type == "lathe" else DEFAULT_SPINDLE_HP

    if table.get(material, removal_type, "unit_power") is None:
        est.warnings.append(
            f"No rate data for {material!r}. Add a row to machining_rates.csv.")
        return est

    cal_rough = p("calibrate_roughing", 1.0) or 1.0
    # One finishing factor, flat-tool and ball-nose alike. They were once
    # calibrated apart; on a real shop's parts the two split each other's
    # error (ball-nose went to the bottom of its range, flat-tool up) and
    # one factor estimated better.
    cal_finish = p("calibrate_finishing", 1.0) or 1.0
    cal_freeform = cal_finish
    cal_holes = p("calibrate_holes", 1.0) or 1.0

    part_vol = float(features.get("volume_in3") or 0.0)
    stock_vol = float(features.get("stock_volume_in3") or 0.0)
    solidity = float(features.get("solidity") or 0.0)
    hull_vol = (part_vol / solidity) if solidity > 0 else part_vol

    mrr_open, bound, detail = _mrr_open(table, material, removal_type,
                                         spindle_hp, profile)
    if not mrr_open:
        est.warnings.append("Incomplete roughing data; roughing not estimated.")
        mrr_open = 0.0
    mrr_open /= cal_rough if cal_rough else 1.0

    # The stock holds only (stock - part) of material to remove, whatever its
    # shape. Pockets (hull - part) come out of that first and the rest is
    # outside roughing. For stock that encloses the hull -- every recommended
    # size -- this is exactly stock - hull and hull - part. It matters when
    # the stock does not: a user-chosen size tighter than the hull, or an
    # extrusion whose own section already leaves the concave regions open.
    removable = max(stock_vol - part_vol, 0.0) if stock_vol > 0 else None
    fx = fixture_plan(results) if removal_type == "mill" else None
    if fx is not None:
        # Tabbed fixturing leaves the frame of stock on: only the facing, the
        # channel and what lies inside it come out.
        removable = max(float(fx.removed_volume_in3), 0.0)
    pocket_vol = max(hull_vol - part_vol, 0.0)
    if removable is not None:
        pocket_vol = min(pocket_vol, removable)

    # --- 1. outside roughing -------------------------------------------
    outside_vol = max(removable - pocket_vol, 0.0) if removable is not None else 0.0
    basis = ("stock − hull" if stock_vol + 1e-9 >= hull_vol
             else "stock − part − pockets (stock is tighter than the hull)")
    channel_vol = 0.0
    if fx is not None:
        channel_vol = min(float(fx.channel_volume_in3), outside_vol)
        outside_vol -= channel_vol
        basis = "facing + stock inside the channel, less the part's pockets (frame left on)"
    if mrr_open > 0 and outside_vol > 0:
        est.terms.append(TimeTerm(
            name="Outside roughing", minutes=outside_vol / mrr_open,
            quantity=outside_vol, quantity_units="in³",
            rate=mrr_open, rate_units="in³/min",
            limited_by=bound,
            detail=f"{basis} = {outside_vol:,.2f} in³ at "
                   f"{mrr_open:,.2f} in³/min ({bound}-limited: {detail})"))

    # --- 1b. the tab channel --------------------------------------------
    # Slotted with a cutter as wide as the channel, buried on both sides:
    # a fraction of the open rate, its own (tunable) shop-profile setting.
    if fx is not None and channel_vol > 0 and mrr_open > 0:
        frac = p("fixture_channel_mrr_fraction", 0.35) or 0.35
        rate_ch = mrr_open * frac
        est.terms.append(TimeTerm(
            name="Tab channel", minutes=channel_vol / rate_ch,
            quantity=channel_vol, quantity_units="in³",
            rate=rate_ch, rate_units="in³/min", limited_by=bound,
            detail=f"{fx.channel_width_in:.3f}\" channel round {fx.perimeter_in:,.1f} in of "
                   f"outline = {channel_vol:,.2f} in³ at {rate_ch:,.2f} in³/min "
                   f"({frac:.0%} of open roughing)"))

    # --- 2. pocket roughing --------------------------------------------
    # Two separate reductions, not one. `pocket_engagement` is a RATE
    # reduction (a buried tool cuts slower even when fully engaged, from
    # poor chip evacuation and higher radial load). The duty ratio is a
    # TIME reduction (helical entry at every level, corner slowdowns,
    # linking moves, retracts between stepdowns). Conflating them hides
    # which one is wrong when the estimate misses.
    engagement = p("pocket_engagement", POCKET_MRR_FRACTION) or POCKET_MRR_FRACTION
    duty_ratio = 1.0
    if profile:
        open_duty = p("rough_open_duty", 1.0) or 1.0
        duty_ratio = (p("rough_pocket_duty", open_duty) or open_duty) / open_duty
    mrr_pocket = mrr_open * engagement * duty_ratio
    if mrr_pocket > 0 and pocket_vol > 0:
        est.terms.append(TimeTerm(
            name="Pocket roughing", minutes=pocket_vol / mrr_pocket,
            quantity=pocket_vol, quantity_units="in³",
            rate=mrr_pocket, rate_units="in³/min",
            limited_by=bound,
            detail=f"hull − part = {pocket_vol:,.2f} in³ at "
                   f"{mrr_pocket:,.2f} in³/min "
                   f"(engagement {engagement:.0%}, duty {p('rough_pocket_duty', 1.0):.0%})"))

    # --- 2b. rest roughing ----------------------------------------------
    # The main rougher cannot reach a corner tighter than its own radius,
    # so whatever it leaves behind needs a second, smaller, slower tool.
    # This was missing entirely, and on a part with small internal radii
    # it is a substantial share of roughing.
    rest_fraction = p("rest_rough_fraction", 0.0)
    rest_rate_fraction = p("rest_rough_rate_fraction", 0.35) or 0.35
    if rest_fraction > 0 and pocket_vol > 0 and mrr_pocket > 0:
        rest_vol = pocket_vol * rest_fraction
        rest_rate = mrr_pocket * rest_rate_fraction
        min_rad = float(features.get("min_internal_radius_in") or 0.0)
        reach_note = ""
        if 0 < min_rad < ROUGH_TOOL_DIA_IN / 2.0:
            reach_note = (f"; smallest internal radius {min_rad:.3f}\" is below the "
                          f"{ROUGH_TOOL_DIA_IN / 2:.3f}\" rougher radius")
        est.terms.append(TimeTerm(
            name="Rest roughing", minutes=rest_vol / rest_rate,
            quantity=rest_vol, quantity_units="in³",
            rate=rest_rate, rate_units="in³/min",
            detail=f"{rest_fraction:.0%} of pocket volume left by the rougher, "
                   f"cleaned at {rest_rate:,.2f} in³/min{reach_note}"))

    # --- 2c. semi-finishing ---------------------------------------------
    # Roughing leaves a scalloped surface. Going straight to the finisher
    # would overload it and leave witness marks, so there is almost always
    # an intermediate pass -- and it was not being charged.
    # A face the stock leaves as it came (stock_faces.py) is not cut at all.
    left = stock_faces.stock_surface(features, (results or {}).get("stock"))
    total_area = (float(features.get("area_analytic_in2") or 0.0)
                  + float(features.get("area_freeform_in2") or 0.0))
    if left is not None:
        total_area = max(total_area - left.total_in2, 0.0)
        est.stock_surface_in2 = left.total_in2
        est.stock_surface_note = left.text()
    if profile and profile.flag("semi_finish_enabled") and total_area > 0:
        sfm_v = table.value(material, removal_type, "rough_open_sfm")
        ipt_v = table.value(material, removal_type, "rough_open_ipt")
        if sfm_v and ipt_v:
            rpm_sf, _c = clamp_rpm(rpm_from_sfm(sfm_v, FINISH_TOOL_DIA_IN), profile)
            feed_sf = clamp_feed(rpm_sf * FINISH_TOOL_FLUTES * ipt_v, profile)
            step_sf = FINISH_TOOL_DIA_IN * p("semi_finish_stepover_fraction", 0.40)
            rate_sf = step_sf * feed_sf * p("finish_duty", 1.0)
            if rate_sf > 0:
                est.terms.append(TimeTerm(
                    name="Semi-finishing", minutes=total_area / rate_sf,
                    quantity=total_area, quantity_units="in²",
                    rate=rate_sf, rate_units="in²/min",
                    detail=f"{total_area:,.2f} in² at {rate_sf:,.1f} in²/min "
                           f"({FINISH_TOOL_DIA_IN:.3f}\" at {step_sf:.3f}\" stepover)"))

    # --- thin-wall feed derate -------------------------------------------
    # Applied to FINISHING ONLY, on purpose. While roughing there is still
    # material on both sides, so the wall is not thin yet -- it only
    # becomes thin as the last passes go on, which is exactly when the
    # feed has to come down.
    thin_multiplier = 1.0
    thin_note = ""
    if profile and profile.flag("thin_wall_derate_enabled"):
        thin_frac = float(features.get("thin_area_fraction") or 0.0)
        derate = p("thin_wall_feed_derate", 1.0) or 1.0
        if thin_frac > 0 and derate < 1.0:
            thin_multiplier = (1.0 - thin_frac) + thin_frac / derate
            thin_note = (f", thin-wall derate x{thin_multiplier:.2f} "
                         f"({thin_frac:.0%} of area at {derate:.0%} feed)")

    # --- 3. flat-tool finishing -----------------------------------------
    # The 0.500" end mill at a wide stepover: floors with its end, walls
    # with its side. Without the tool-access simulation that is every flat
    # face and nothing else. With it (geometry/access.py), curved faces
    # whose axis runs along the spindle -- corner radii, bosses, round
    # pockets, drafted walls -- are profiled the same way; faces the
    # standard cutter cannot reach take a smaller end mill or a long-reach
    # one; and only the rest of the curved surface goes to the ball nose.
    areas = finishing_areas(features, results)
    acc = access_areas(features)
    rate_a, detail_a = _finish_rate_analytic(table, material, removal_type,
                                              profile, finish_uin)
    rate_a /= cal_finish if cal_finish else 1.0
    rate_a /= thin_multiplier
    detail_a += thin_note

    planar_std = areas.planar if acc is None else min(acc.planar_std, areas.planar)
    # Stock faces come off the standard finisher's flat area first (they are
    # the outside of the part, where it reaches), any rest off long reach.
    stock_planar = min(left.planar_in2, areas.planar) if left is not None else 0.0
    planar_cut = min(stock_planar, planar_std)
    planar_std -= planar_cut
    planar_long_cut = stock_planar - planar_cut
    # Walls by their side passes (see access._wall_passes), floors by area,
    # and the top and bottom with a face mill: a wide cutter at a wide
    # stepover, several times the end mill's rate.
    by_pass = (acc is not None and acc.wall_pass_len is not None
               and p("wall_by_pass_enabled", 1.0) >= 0.5)
    planar_walls = facing = 0.0
    face_dia = p("face_mill_dia_in", 0.0)
    if by_pass and acc.planar_std > 0:
        whole = planar_std + planar_cut
        scale = whole / acc.planar_std
        facing = acc.facing * scale if face_dia > 0 else 0.0
        planar_walls = min(acc.planar_wall_std * scale, whole - facing)
        floors = max(whole - facing - planar_walls, 0.0)
        # Faces left as stock are the part's outside: its top and bottom
        # first, then its sides, and only then anything inside.
        cut = planar_cut
        for_facing = min(cut, facing)
        facing -= for_facing
        cut -= for_facing
        for_walls = min(cut, planar_walls)
        planar_walls -= for_walls
        planar_std = max(floors - (cut - for_walls), 0.0)
    if facing > 0:
        rate_fm, detail_fm = _finish_rate_analytic(
            table, material, removal_type, profile, finish_uin, tool_dia_in=face_dia,
            flutes=int(p("face_mill_inserts", FACE_MILL_INSERTS) or FACE_MILL_INSERTS),
            stepover_fraction=FACE_MILL_STEPOVER_FRACTION)
        rate_fm /= (cal_finish if cal_finish else 1.0) * thin_multiplier
        if rate_fm > 0:
            est.terms.append(TimeTerm(
                name=FACING_TERM, minutes=facing / rate_fm,
                quantity=facing, quantity_units="in²",
                rate=rate_fm, rate_units="in²/min",
                detail=f"{facing:,.2f} in² of top and bottom faces at {rate_fm:,.1f} in²/min "
                       f"({detail_fm})"))
        else:
            planar_std += facing
    if rate_a > 0 and planar_std > 0:
        est.terms.append(TimeTerm(
            name="Finishing, planar", minutes=planar_std / rate_a,
            quantity=planar_std, quantity_units="in²",
            rate=rate_a, rate_units="in²/min",
            detail=f"{planar_std:,.2f} in² of flat "
                   f"{'floors' if by_pass else 'faces'} at {rate_a:,.1f} in²/min "
                   f"({detail_a})"))

    curved = areas.curved               # less hole walls
    # The bar's own OD: off the side-profiled walls first, any rest off the
    # ball-nose area below.
    od_rest = min(left.curved_in2, curved) if left is not None else 0.0
    walls_std = 0.0
    flat_tools = 0
    if acc is not None:
        walls_std = min(acc.wall_std, curved)
        od_cut = min(od_rest, walls_std)
        walls_std -= od_cut
        curved -= od_cut
        od_rest -= od_cut
        if by_pass and rate_a > 0 and walls_std + planar_walls > 0:
            # One pass along each wall per step-down, at the finisher's feed.
            measured = acc.planar_wall_std + acc.wall_std
            share = min((planar_walls + walls_std) / measured, 1.0) if measured > 0 else 0.0
            length = acc.wall_pass_len * share
            feed = rate_a / (FINISH_TOOL_DIA_IN * FINISH_ANALYTIC_STEPOVER_FRACTION)
            est.terms.append(TimeTerm(
                name=WALL_TERM, minutes=length / feed,
                quantity=length, quantity_units="in",
                rate=feed, rate_units="in/min",
                detail=f"{planar_walls + walls_std:,.2f} in² of walls (flat and curved) "
                       f"profiled with the side of the {FINISH_TOOL_DIA_IN:.3f}\" end mill: "
                       f"{length:,.1f} in of passes, each wall's length once per "
                       f"{WALL_STEP_IN:g} in of height, at {feed:,.0f} in/min"))
        elif rate_a > 0 and walls_std > 0:
            est.terms.append(TimeTerm(
                name="Finishing, curved walls", minutes=walls_std / rate_a,
                quantity=walls_std, quantity_units="in²",
                rate=rate_a, rate_units="in²/min",
                detail=f"{walls_std:,.2f} in² of cylinders and cones along the spindle "
                       f"(corner radii, bosses, round pockets), profiled with the side of "
                       f"the {FINISH_TOOL_DIA_IN:.3f}\" end mill at {rate_a:,.1f} in²/min"))
        curved -= walls_std

        # Smaller end mills where the standard one does not fit.
        small_min, small_area, bits = 0.0, 0.0, []
        for dia in sorted(acc.small, reverse=True):
            area = acc.small[dia]
            if area <= 0:
                continue
            rate_s, _d = _finish_rate_analytic(table, material, removal_type, profile,
                                               finish_uin, tool_dia_in=dia)
            rate_s /= (cal_finish if cal_finish else 1.0) * thin_multiplier
            if rate_s <= 0:
                continue
            flat_tools += 1
            small_min += area / rate_s
            small_area += area
            bits.append(f"{area:,.2f} in² with a {dia:.3f}\" end mill at {rate_s:,.1f} in²/min")
        curved -= min(acc.wall_small_total, curved)
        if small_min > 0:
            est.terms.append(TimeTerm(
                name="Finishing, small end mill", minutes=small_min,
                quantity=small_area, quantity_units="in²",
                detail="Where the standard finisher does not fit (tight corners, narrow "
                       "slots and pockets): " + "; ".join(bits)))

        # Deeper than the cutter reaches, or reached only by a special tool.
        long_area = max(acc.planar_long + acc.wall_long + acc.planar_blocked
                        - planar_long_cut, 0.0)
        curved -= min(acc.wall_long, curved)
        long_frac = p("long_reach_rate_fraction", 0.5) or 0.5
        if rate_a > 0 and long_area > 0:
            rate_l = rate_a * long_frac
            note = (f"; {acc.planar_blocked:,.2f} in² no straight end mill reaches "
                    f"(undercut: T-slot or lollipop cutter)" if acc.planar_blocked > 0 else "")
            est.terms.append(TimeTerm(
                name="Finishing, long reach", minutes=long_area / rate_l,
                quantity=long_area, quantity_units="in²",
                rate=rate_l, rate_units="in²/min",
                detail=f"{long_area:,.2f} in² deeper than {access_mod.REACH_DIAMETERS:.0f} "
                       f"cutter diameters below the top, at {long_frac:.0%} of the "
                       f"standard rate ({rate_l:,.1f} in²/min){note}"))

    # --- 4. curved and freeform finishing: the ball nose ------------------
    curved = max(curved - od_rest, 0.0)          # the bar's OD the walls did not hold
    rate_f, detail_f = _finish_rate_freeform(table, material, removal_type,
                                              finish_uin, profile)
    rate_f /= cal_freeform
    rate_f /= thin_multiplier
    detail_f += thin_note

    # Blends: fillets and edge rounds of 1/4" radius or less. A shop does not
    # scallop them with a ball: a fillet between floor and wall is left by
    # the corner radius of the end mill in the same passes, an edge round is
    # one pass of a corner-rounding tool. Each is one pass along its length
    # at the finisher's feed. Priced by area with a small ball they cost
    # minutes per part on nearly every part, which tuning could only offset
    # by pushing ball-nose finishing down for the parts with real 3D surface.
    blend_area = 0.0
    if (acc is not None and acc.blend_concave is not None and rate_a > 0
            and p("blend_by_edge_enabled", 1.0) >= 0.5):
        concave = min(acc.blend_concave, curved)
        convex = min(acc.blend_convex, curved - concave)
        length = 0.0
        if acc.blend_concave > 0:
            length += acc.blend_concave_len * concave / acc.blend_concave
        if acc.blend_convex > 0:
            length += acc.blend_convex_len * convex / acc.blend_convex
        corner = min(acc.blend_corner, curved - concave - convex)
        blend_area = concave + convex + corner
        feed = rate_a / (FINISH_TOOL_DIA_IN * FINISH_ANALYTIC_STEPOVER_FRACTION)
        if blend_area > 0 and length > 0:
            curved -= blend_area
            est.terms.append(TimeTerm(
                name=BLEND_TERM, minutes=length / feed,
                quantity=length, quantity_units="in",
                rate=feed, rate_units="in/min",
                detail=f"{length:,.1f} in of fillets and rounds up to 1/4\" radius "
                       f"({concave:,.2f} in² concave, by the end mill's corner radius; "
                       f"{convex:,.2f} in² convex, by a corner-rounding tool), one pass "
                       f"along the edge at {feed:,.0f} in/min"))
            if convex > 0:
                flat_tools += 1                      # the corner-rounding tool
        # Concave blends were also counted as needing a small ball.
        acc.ball_small = max(acc.ball_small - concave, 0.0)
    if acc is not None and acc.blend_concave is not None and curved < MIN_TOOL_AREA_IN2:
        # Scraps where faces run into each other: the passes beside them
        # leave them, and they are not worth a ball nose.
        curved = 0.0
        acc.ball_small = 0.0

    # Small-radius surface: a concave radius tighter than the standard
    # ball's cannot be reached by it. A ball no bigger than the radius is
    # slower twice over -- its scallop stepover shrinks, and it wants an
    # rpm the spindle cannot reach, so its surface speed collapses too.
    small_area = 0.0
    if profile and profile.flag("small_cutter_derate_enabled"):
        small_area = (acc.ball_small if acc is not None
                      else float(features.get("area_radius_under_1_4in_in2") or 0.0))
        small_area = min(small_area, curved)
    if small_area > 0:
        min_rad = float(features.get("min_internal_radius_in") or 0.0)
        small_dia = max(2.0 * min_rad, p("small_cutter_min_dia_in", 0.0625))
        small_dia = min(small_dia, 2.0 * BALL_TOOL_RADIUS_IN)
        rate_small, detail_small = _finish_rate_freeform(
            table, material, removal_type, finish_uin, profile,
            ball_radius_in=small_dia / 2.0)
        rate_small /= cal_freeform * thin_multiplier
        curved -= small_area
        if rate_small > 0:
            est.terms.append(TimeTerm(
                name="Finishing, small ball", minutes=small_area / rate_small,
                quantity=small_area, quantity_units="in²",
                rate=rate_small, rate_units="in²/min",
                detail=f"{small_area:,.2f} in² needs a {small_dia:.3f}\" ball "
                       f"(smallest internal radius {min_rad:.3f}\"): "
                       f"{rate_small:,.2f} in²/min vs {rate_f:,.2f} for the "
                       f"{2 * BALL_TOOL_RADIUS_IN:.3f}\" ball ({detail_small})"))

    if rate_f > 0 and curved > 0:
        holes_note = (f"; {areas.hole_walls:,.2f} in² of hole walls left to the hole "
                      f"term" if areas.hole_walls > 0 else "")
        what = ("cylinders, cones, spheres and tori" if acc is None else
                "curved faces no end mill can profile (off the spindle axis, or out of "
                "reach)")
        est.terms.append(TimeTerm(
            name="Finishing, curved", minutes=curved / rate_f,
            quantity=curved, quantity_units="in²",
            rate=rate_f, rate_units="in²/min",
            detail=f"{curved:,.2f} in² of {what} at "
                   f"{rate_f:,.2f} in²/min ({detail_f}){holes_note}"))

    if rate_f > 0 and areas.freeform > 0:
        est.terms.append(TimeTerm(
            name="Finishing, freeform", minutes=areas.freeform / rate_f,
            quantity=areas.freeform, quantity_units="in²",
            rate=rate_f, rate_units="in²/min",
            detail=f"{areas.freeform:,.2f} in² at {rate_f:,.2f} in²/min ({detail_f})"))

    # --- 4b. spring pass -------------------------------------------------
    # Below a threshold Ra, a wall gets re-cut at nominal depth to take
    # out whatever the tool deflected away from.
    #
    # FLAT-TOOL AREA ONLY, deliberately. A spring pass is a wall and floor
    # technique: leave a few thou, take it, then repeat at zero depth. On
    # a ball-nosed surface you do not re-run every stepover pass -- you
    # take a finer stepover, and the scallop model upstream has already
    # charged for that. Charging a ball-nose repeat as well would count
    # the same tightening twice, and produced a 2.2x cliff at the
    # threshold that no real part shows.
    spring_threshold = p("spring_pass_below_uin", 0.0)
    spring_fraction = p("spring_pass_fraction", 1.0)
    spring_area = planar_std + walls_std
    if (spring_threshold > 0 and finish_uin <= spring_threshold
            and spring_fraction > 0 and rate_a > 0 and spring_area > 0):
        spring_min = (spring_area / rate_a) * spring_fraction
        est.terms.append(TimeTerm(
            name="Spring pass", minutes=spring_min,
            quantity=spring_area, quantity_units="in²",
            detail=f"{finish_uin:.0f} µin Ra is at or below the "
                   f"{spring_threshold:.0f} µin threshold; flat-tool faces re-cut at "
                   f"{spring_fraction:.0%} of a finish pass "
                   f"(ball-nosed surface excluded — the scallop stepover already "
                   f"covers tightening it)"))

    # --- 4c. detail ---------------------------------------------------------
    # Area / (stepover x feed) assumes every pass sweeps a full stepover. A
    # face narrower than that still takes a pass along its whole length and
    # a move in and out, so a hundred 0.01 in steps cost far more than the
    # one 1 in step of the same area. Charged on the sharp edges and the
    # face regions (edge_convexity.py), holes left out. Both rates are 0
    # as shipped: shop tuning turns them on if detailed parts run long.
    detail = detail_minutes(features, profile)
    if detail is not None:
        minutes, length, regions, s_in, s_face = detail
        est.terms.append(TimeTerm(
            name=DETAIL_TERM, minutes=minutes,
            quantity=length, quantity_units="in",
            detail=f"{length:,.1f} in of sharp edge at {s_in:.2f} s/in + {regions:,} face "
                   f"regions at {s_face:.1f} s each (tangent edges and holes left out)"))

    if acc is not None:
        if acc.side_only >= 0.5:
            est.warnings.append(
                f"{acc.side_only:,.1f} in² can only be reached from a side of the stock "
                f"(a side groove or pocket): it needs a side setup. Check the operations.")
        if acc.planar_blocked >= 0.1:
            est.warnings.append(
                f"{acc.planar_blocked:,.2f} in² of flat face no straight end mill reaches "
                f"from any side (an undercut): priced as long-reach work.")

    # --- 5. holes and 6. tapping ---------------------------------------
    hole_minutes, tap_minutes, hole_detail, tap_detail = _hole_time(
        table, material, removal_type, results, features, profile, tapped_override)
    hole_minutes *= cal_holes
    tap_minutes *= cal_holes
    if hole_minutes > 0:
        est.terms.append(TimeTerm(
            name="Holes", minutes=hole_minutes,
            quantity=float(features.get("hole_total_depth_in") or 0.0),
            quantity_units="in", detail=hole_detail))
    if tap_minutes > 0:
        est.terms.append(TimeTerm(
            name="Tapping", minutes=tap_minutes,
            quantity=0.0, quantity_units="", detail=tap_detail))

    # --- 7. deburring -----------------------------------------------------
    # Door-to-door includes breaking edges at the machine, and nothing was
    # charged for it at all. Convex edges carry most of the burr: a burr
    # forms where the tool exits the material, so outside corners are the
    # target. An internal corner usually carries the cutter radius already
    # and throws little, hence the much lower concave share. Tangent
    # (smooth) edges are excluded entirely -- there is no edge to break.
    if profile and profile.flag("deburr_enabled"):
        convex = float(features.get("convex_edge_length_in") or 0.0)
        concave = float(features.get("concave_edge_length_in") or 0.0)
        rate_ipm = p("deburr_rate_ipm", 0.0)
        length = (convex * p("deburr_convex_fraction", 1.0)
                  + concave * p("deburr_concave_fraction", 0.0))
        deburr_min = (length / rate_ipm) if rate_ipm > 0 else 0.0
        deburr_min += int(features.get("hole_count") or 0) * p("deburr_hole_s", 0.0) / 60.0
        if deburr_min > 0:
            est.terms.append(TimeTerm(
                name="Deburring", minutes=deburr_min,
                quantity=length, quantity_units="in",
                rate=rate_ipm, rate_units="in/min",
                detail=f"{length:,.1f} in of edge at {rate_ipm:,.0f} in/min "
                       f"({convex:,.0f} in convex x{p('deburr_convex_fraction', 1.0):.2f}"
                       f" + {concave:,.0f} in concave x{p('deburr_concave_fraction', 0.0):.2f});"
                       f" tangent edges excluded"))

    # --- 7b. tab break-off -----------------------------------------------
    if fx is not None and fx.tab_count:
        tab_s = p("tab_breakoff_s", 45.0)
        if tab_s > 0:
            est.terms.append(TimeTerm(
                name="Tab break-off", minutes=fx.tab_count * tab_s / 60.0,
                quantity=float(fx.tab_count), quantity_units="tabs",
                detail=f"{fx.tab_count} tabs at {tab_s:.0f} s each to break out and "
                       f"file flush"))

    apply_shop_factors(est, profile, material, tolerance_in)

    # --- non-cutting ----------------------------------------------------
    # Deburring is hand work at the open door. It belongs in door-to-door
    # but NOT in the machine cycle, and it must not attract the rapid
    # allowance -- there is no spindle involved.
    est.deburr_minutes = sum(t.minutes for t in est.terms if t.name in HAND_TERMS)
    est.cut_minutes = sum(t.minutes for t in est.terms
                          if t.name not in HAND_TERMS)
    # Hole and tap terms already carry their own positioning and retract
    # time, so the blanket rapid allowance must not be charged on them
    # again. Nor the detail term: its seconds per region are the moves in
    # and out.
    per_hole_counted = sum(t.minutes for t in est.terms
                           if t.name in ("Holes", "Tapping", DETAIL_TERM))
    rapid_base = max(est.cut_minutes - per_hole_counted, 0.0)
    est.rapid_fraction = p("rapid_fraction", RAPID_FRACTION)
    est.rapid_minutes = rapid_base * est.rapid_fraction

    tools = _tool_count(features, results, tapped=tap_minutes > 0,
                        semi_finish=bool(profile and profile.flag("semi_finish_enabled")),
                        rest_rough=rest_fraction > 0,
                        finish_terms={t.name for t in est.terms}, small_end_mills=flat_tools)
    est.tool_count = tools
    est.tool_change_minutes = tools * p("tool_change_s", TOOL_CHANGE_S) / 60.0

    # --- 5-axis indexing --------------------------------------------------
    # Every distinct tool orientation is a rotary index the machine has to
    # make, and the extractor already counts them. The model charged
    # nothing for any of it, which matters most on exactly the contoured
    # work this tool was built for.
    index_s = p("index_time_s", 0.0)
    orientations = int(features.get("hole_axis_orientations_5p0deg") or 0)
    est.index_minutes = 0.0
    if index_s > 0 and orientations > 1:
        # One index per orientation beyond the first, per cutting tool that
        # has to visit it.
        est.index_minutes = (orientations - 1) * index_s / 60.0
        est.terms.append(TimeTerm(
            name="5-axis indexing", minutes=est.index_minutes,
            quantity=float(orientations), quantity_units="orientations",
            detail=f"{orientations} distinct tool orientations at 5°, "
                   f"{index_s:.0f} s per index"))
        # Deburring stays out of the machine cycle here too, or it is
        # charged twice: once in cut time and again in door-to-door.
        est.cut_minutes = sum(t.minutes for t in est.terms if t.name not in HAND_TERMS)

    # --- tabbed fixturing: the turn between sides ---------------------------
    if fx is not None and fx.procedure == "vertical":
        turn_min = p("fixture_turn_s", 15.0) / 60.0
        if turn_min > 0:
            est.terms.append(TimeTerm(
                name="Turn 180° (tabbed)", minutes=turn_min,
                quantity=1.0, quantity_units="turn",
                detail="the blank turns in the vise between side 1 and side 2"))
            est.index_minutes += turn_min
            est.cut_minutes = sum(t.minutes for t in est.terms if t.name not in HAND_TERMS)

    est.machine_cycle_minutes = (est.cut_minutes + est.rapid_minutes
                                  + est.tool_change_minutes)

    if load_unload_min is None:
        weight_lb = (float(features.get("stock_volume_in3") or 0.0)
                     * float(features.get("material_density_lb_in3") or 0.0))
        load_unload_min = (p("load_unload_base_min", MIN_LOAD_UNLOAD_MIN)
                           + weight_lb * p("load_unload_per_lb_min",
                                           LOAD_UNLOAD_PER_LB_MIN))
    est.load_unload_minutes = load_unload_min

    # --- operations ------------------------------------------------------
    # Each setup is its own machine cycle and its own load/unload. The
    # cutting work is split across them rather than duplicated -- the part
    # only has so much material to remove -- but the fixed overheads
    # repeat, which is why a two-op part is more than twice as expensive
    # as half a one-op part.
    if fx is not None:
        # The procedure suggests the setups (one standing in the vise, two
        # flat); a count given by hand stands.
        if operations is None:
            operations = int(fx.operations)
        est.warnings.extend(fx.warnings)
    if operations is None:
        operations = int(p("operations", 1.0)) or 1
    operations = max(int(operations), 1)
    est.operations = operations
    if operations > 1:
        extra_cycles = operations - 1
        est.tool_change_minutes *= operations
        est.load_unload_minutes *= operations
        est.machine_cycle_minutes = (est.cut_minutes + est.rapid_minutes
                                      + est.tool_change_minutes)
        est.warnings.append(
            f"{operations} operations charged: tool changes and load/unload "
            f"repeat per setup ({extra_cycles} extra).")

    est.part_overhead_minutes = part_overhead_minutes(profile)
    est.between_ops_minutes = between_operations_minutes(profile, operations)
    est.thin_part_minutes, est.thinness = thin_part_minutes(profile, features, operations)
    est.door_to_door_minutes = (est.machine_cycle_minutes
                                 + est.load_unload_minutes
                                 + est.deburr_minutes
                                 + est.between_ops_minutes
                                 + est.thin_part_minutes
                                 + est.part_overhead_minutes)

    overall = p("calibrate_overall", 1.0) or 1.0
    if overall != 1.0:
        est.door_to_door_minutes *= overall
        est.calibration = overall

    _add_warnings(est, features, removal_type)
    return est


#: Less surface than this for a smaller or long-reach end mill is a sharp
#: corner the finisher leaves at its own radius, not a reason for a tool.
MIN_TOOL_AREA_IN2 = 0.10


@dataclass
class AccessAreas:
    """The tool-access split of the finished area, in² (see access.py)."""
    planar_std: float = 0.0
    planar_long: float = 0.0
    planar_blocked: float = 0.0
    wall_std: float = 0.0
    wall_long: float = 0.0
    small: dict = field(default_factory=dict)       # end mill dia (in) -> in², flat + walls
    wall_small_total: float = 0.0
    ball_small: float = 0.0
    side_only: float = 0.0
    # Fillets (concave) and edge rounds (convex) of 1/4" radius or less that
    # no end mill profiles as a wall: in², and in along the edge. None when
    # the part was captured before they were measured.
    blend_concave: float | None = None
    blend_convex: float = 0.0
    blend_concave_len: float = 0.0
    blend_convex_len: float = 0.0
    blend_corner: float = 0.0       # small spheres where blends meet, in²
    # Walls the standard finisher profiles: the flat ones' area (part of
    # planar_std), and their side passes' length, in. None for a part
    # captured before they were measured.
    planar_wall_std: float = 0.0
    wall_pass_len: float | None = None
    facing: float = 0.0             # floors at the part's top and bottom, in²


def access_areas(features: dict) -> AccessAreas | None:
    """The access split from the derived features, or None when the part was
    not simulated (a mesh, or a part captured before it existed)."""
    if not features.get("access_checked"):
        return None
    from . import access as acc

    def f(key):
        return float(features.get(key) or 0.0)

    out = AccessAreas(planar_std=f("access_planar_std_in2"),
                      planar_long=f("access_planar_long_in2"),
                      planar_blocked=f("access_planar_blocked_in2"),
                      wall_std=f("access_wall_std_in2"), wall_long=f("access_wall_long_in2"),
                      ball_small=f("access_ball_small_in2"),
                      side_only=f("access_side_only_in2"))
    if "access_blend_concave_in2" in features:
        out.blend_concave = f("access_blend_concave_in2")
        out.blend_convex = f("access_blend_convex_in2")
        out.blend_concave_len = f("access_blend_concave_length_in")
        out.blend_convex_len = f("access_blend_convex_length_in")
        out.blend_corner = f("access_blend_corner_in2")
    if "access_wall_pass_length_in" in features:
        out.planar_wall_std = f("access_planar_wall_std_in2")
        out.wall_pass_len = f("access_wall_pass_length_in")
        out.facing = f("access_facing_in2")
    for dia in acc.TOOLS_IN[1:]:
        tag = acc.small_key(dia)
        wall = f(f"access_wall_small_{tag}_in2")
        planar = f(f"access_planar_small_{tag}_in2")
        if planar + wall < MIN_TOOL_AREA_IN2:
            # A sharp corner drawn in the model: cut with the finisher's own
            # radius, not worth another tool.
            out.planar_std += planar
            out.wall_std += wall
            continue
        out.small[dia] = planar + wall
        out.wall_small_total += wall
    if out.planar_long + out.wall_long + out.planar_blocked < MIN_TOOL_AREA_IN2:
        out.planar_std += out.planar_long + out.planar_blocked
        out.wall_std += out.wall_long
        out.planar_long = out.wall_long = out.planar_blocked = 0.0
    return out


#: Walls priced by their side passes (access._wall_passes).
WALL_TERM = "Finishing, walls"
WALL_STEP_IN = 1.0     # access.WALL_STEP_MM
#: The top and bottom faced with a face mill (face_mill_dia_in).
FACING_TERM = "Finishing, facing"
FACE_MILL_INSERTS = 5
FACE_MILL_STEPOVER_FRACTION = 0.75

_FLAT_TERMS = {"Finishing, planar", "Finishing, curved walls", WALL_TERM,
               "Finishing, long reach", BLEND_TERM}
_BALL_TERMS = {"Finishing, curved", "Finishing, freeform"}


def _tool_count(features: dict, results: dict | None = None, tapped: bool = False,
                 semi_finish: bool = False, rest_rough: bool = False,
                 finish_terms: set | None = None, small_end_mills: int = 0) -> int:
    """Distinct tools the part implies: rougher, finisher, ball, plus one
    drill per distinct hole diameter, a spot drill, a chamfer tool and a
    tap where those apply. `finish_terms` (the estimate's term names), when
    given, says which finishers were used; smaller end mills and a small
    ball count one each."""
    tools = 1                                        # rougher
    if finish_terms is not None:
        tools += 1 if finish_terms & _FLAT_TERMS else 0
        tools += 1 if finish_terms & _BALL_TERMS else 0
        tools += 1 if "Finishing, small ball" in finish_terms else 0
        tools += 1 if FACING_TERM in finish_terms else 0     # the face mill
        tools += int(small_end_mills)
    else:
        areas = finishing_areas(features, results)
        if areas.planar > 0:
            tools += 1                               # flat finisher
        if areas.curved > 0 or areas.freeform > 0:
            tools += 1                               # ball
    tools += int(features.get("hole_distinct_diameters") or 0)
    # One extra tool for counterboring, however many counterbores there
    # are -- the same endmill does them all. (Parenthesised deliberately:
    # `x or 0 > 0` binds as `x or (0 > 0)` and would add the whole count.)
    if int(features.get("hole_counterbored_count") or 0) > 0:
        tools += 1
    if int(features.get("hole_count") or 0) > 0:
        tools += 2                                   # spot drill + chamfer
    if tapped:
        tools += 1
    if semi_finish:
        tools += 1
    if rest_rough:
        tools += 1
    return tools


def _hole_time(table, material: str, removal_type: str,
                results: dict, features: dict, profile=None,
                tapped_override: int | None = None) -> tuple[float, float, str, str]:
    """Full hole CYCLE time, not just the seconds the drill is cutting.

    Returns (drill_minutes, tap_minutes, drill_note, tap_note).

    The earlier version charged only `depth / feed`, which for a
    0.250 in hole half an inch deep is 0.49 seconds. The real cycle is
    nearer four seconds once you count the rapid to position, the move
    down to the clearance plane and the retract -- and that is before a
    spot drill or a chamfer. On a part with sixty holes the difference
    is minutes, not seconds, which is why hole time was the second
    biggest source of optimism in this model.
    """
    sfm = table.value(material, removal_type, "drill_sfm")
    ipr_per_in = table.value(material, removal_type, "drill_ipr_per_inch_dia")
    if not (sfm and ipr_per_in):
        return 0.0, 0.0, "", ""

    def p(key, default=0.0):
        return profile.get(key, default) if profile else default

    # Every tool that visits a hole makes its own move to it, down to the
    # clearance plane and back out: the drill, the spot drill and the
    # chamfer tool each. (Once per hole undercharged a spotted, chamfered
    # hole by two of the three moves.)
    move_s = p("hole_position_s") + p("hole_approach_s") + p("hole_retract_s")
    spot = bool(profile and profile.flag("spot_drill_enabled"))
    chamfer_frac = p("chamfer_fraction", 1.0)
    visits = 1.0 + (1.0 if spot else 0.0) + (chamfer_frac if p("chamfer_s") > 0 else 0.0)
    per_hole_overhead_s = move_s * visits
    spot_s = p("spot_drill_s") if spot else 0.0
    chamfer_s = p("chamfer_s") * chamfer_frac

    holes = results.get("holes") or []
    tapped = shop.identify_tapped_holes(holes) if holes else []
    if tapped_override is not None:
        # Honour the user's count: keep the largest-diameter candidates,
        # or if they named more than we detected, scale the known ones.
        tapped = tapped[:max(int(tapped_override), 0)]
    tapped_ids = {id(h) for h, _l, _p in tapped}

    cut_min = 0.0
    overhead_min = 0.0
    pecked = 0
    counted = 0

    for h in holes:
        dia_in = float(getattr(h, "nominal_diameter_mm", 0.0)) / MM_PER_IN
        depth_in = float(getattr(h, "depth_mm", 0.0)) / MM_PER_IN
        if dia_in <= 0 or depth_in <= 0:
            continue
        counted += 1
        rpm, _c = clamp_rpm(rpm_from_sfm(sfm, dia_in), profile)
        feed_ipm = clamp_feed(rpm * ipr_per_in * dia_in, profile)
        if feed_ipm > 0:
            t = depth_in / feed_ipm
            if depth_in / dia_in > PECK_DEPTH_RATIO:
                t *= (1.0 + PECK_TIME_PENALTY)
                pecked += 1
            cut_min += t
        overhead_min += (per_hole_overhead_s + spot_s + chamfer_s) / 60.0

    if counted == 0:
        # Aggregate fallback when the hole list is not in hand.
        depth_total = float(features.get("hole_total_depth_in") or 0.0)
        dia_mean = float(features.get("hole_dia_mean_in") or 0.0)
        n = int(features.get("hole_count") or 0)
        if depth_total <= 0 or dia_mean <= 0:
            return 0.0, 0.0, "", ""
        rpm, _c = clamp_rpm(rpm_from_sfm(sfm, dia_mean), profile)
        feed_ipm = clamp_feed(rpm * ipr_per_in * dia_mean, profile)
        cut_min = depth_total / feed_ipm if feed_ipm > 0 else 0.0
        overhead_min = n * (per_hole_overhead_s + spot_s + chamfer_s) / 60.0
        total = cut_min + overhead_min
        return total, 0.0, (
            f"{n} hole(s), {depth_total:,.2f} in total depth at mean ⌀"
            f"{dia_mean:.3f}\" (aggregate); "
            f"{overhead_min:,.2f} min of cycle overhead"), ""

    drill_total = cut_min + overhead_min
    note = (f"{counted} hole(s) at {sfm:,.0f} sfm — "
            f"{cut_min:,.2f} min cutting + {overhead_min:,.2f} min cycle overhead "
            f"({per_hole_overhead_s + spot_s + chamfer_s:.1f} s each, "
            f"{visits:g} tool visits)")
    if pecked:
        note += f"; {pecked} pecked (+{PECK_TIME_PENALTY:.0%})"

    # --- tapping -------------------------------------------------------
    tap_min = 0.0
    tap_note = ""
    if tapped:
        tap_rpm = p("tap_rpm", 600.0)
        retract_ratio = p("tap_retract_ratio", 1.0) or 1.0
        tap_overhead_s = p("tap_overhead_s")
        depth_fraction = p("tap_depth_fraction", 0.75)
        for h, label, pitch_in in tapped:
            depth_in = float(getattr(h, "depth_mm", 0.0)) / MM_PER_IN * depth_fraction
            if depth_in <= 0 or pitch_in <= 0:
                continue
            feed_ipm = tap_rpm * pitch_in          # pitch-synchronised
            if feed_ipm <= 0:
                continue
            tap_min += depth_in / feed_ipm                    # in
            tap_min += depth_in / (feed_ipm * retract_ratio)  # back out
            tap_min += tap_overhead_s / 60.0
        labels = sorted({l for _h, l, _p in tapped})
        tap_note = (f"{len(tapped)} tapped hole(s) at {tap_rpm:,.0f} rpm "
                    f"({', '.join(labels[:4])}{'…' if len(labels) > 4 else ''}); "
                    f"detected from tap-drill diameters")
    return drill_total, tap_min, note, tap_note


def _add_warnings(est: CycleEstimate, features: dict, removal_type: str):
    if features.get("has_thin_walls"):
        est.warnings.append(
            "Thin walls present — real feeds will be lower than these "
            "published rates allow for.")
    if float(features.get("hole_captured_count") or 0) > 0 and removal_type == "mill":
        est.warnings.append(
            f"{int(features['hole_captured_count'])} captured hole(s) — "
            "implies an extra setup or special tooling not costed here.")
    min_rad = float(features.get("min_internal_radius_in") or 0.0)
    if 0 < min_rad < FINISH_TOOL_DIA_IN / 2.0:
        est.warnings.append(
            f"Smallest internal radius {min_rad:.3f}\" needs a cutter below the "
            f"{FINISH_TOOL_DIA_IN:.3f}\" assumed here; corner work will run slower.")
    if est.door_to_door_minutes > 0 and est.cut_minutes / max(est.door_to_door_minutes, 1e-9) < 0.3:
        est.warnings.append(
            "Non-cutting time dominates — the estimate is sensitive to the "
            "load/unload and tool-change assumptions rather than to geometry.")
