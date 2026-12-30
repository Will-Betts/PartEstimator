"""Manufacturability checks: can the part be made as drawn, and what to watch.

Every check returns a `Finding` with a severity:

    ERROR    it cannot be made as drawn, or will crack, tear or not fit the
             tooling: fix it before release
    CAUTION  it can be made but needs a look: an assumption, a tight margin,
             or a choice the shop should confirm

and, where it has one, a place: the bend(s) it is about and a point on the
flat (mm), so the window can highlight it and jump to it.

Two kinds of check:

  * Per bend, from the numbers: tooling match, radius minimums (with the
    grain when it is known), the natural air-bend radius, tonnage, flanges
    too short for the die, holes near the bend.
  * From the flat's geometry (`drawing.Blank`): where a bend ends in solid
    material with no relief, two bends meeting at a corner with no corner
    relief, a cut crossing or interrupting the bend zone, a bend segment too
    short for its die, and a notch or cut edge too close to the bend.

The geometric checks probe the flat for material around each bend zone, so
they work on any outline the unfold produces -- no feature recognition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .allowance import bend_allowance, k_factor
from .diag import LOGGER
from .materials import air_bend_tonnage, min_flange_length, natural_air_bend_radius

ERROR = "error"
CAUTION = "caution"

#: Findings about a whole bend rather than one place on it: shown by
#: marking the bend, not by a ring at a point.
BEND_WIDE = {"tool_none", "tool_unsuitable", "tool_caution", "tool_new", "tool_mismatch",
             "flat_overlap",
             "radius_min", "radius_grain", "natural_radius", "tonnage",
             "flange_short", "interrupted", "collision", "springback"}

#: A bend relief should run past the bend zone by at least this many
#: thicknesses, or the corner tears as the bend pulls on it.
RELIEF_DEPTH_T = 1.0


@dataclass
class Finding:
    severity: str
    code: str
    text: str
    bends: tuple[int, ...] = ()
    xy: tuple[float, float] | None = None      # on the flat, mm
    holes: tuple[int, ...] = field(default=())

    def __str__(self) -> str:
        return self.text

    @property
    def is_error(self) -> bool:
        return self.severity == ERROR

    def to_dict(self) -> dict:
        return {"severity": self.severity, "code": self.code, "text": self.text,
                "bends": list(self.bends),
                "xy": None if self.xy is None else [round(v, 3) for v in self.xy]}


def counts(findings) -> tuple[int, int]:
    """(errors, cautions)."""
    e = sum(1 for f in findings if f.severity == ERROR)
    return e, len(findings) - e


def by_bend(findings) -> dict[int, list[Finding]]:
    out: dict[int, list[Finding]] = {}
    for f in findings:
        for b in f.bends:
            out.setdefault(b, []).append(f)
    return out


def sequence_findings(part, seq, opts=None) -> list[Finding]:
    """The bend sequence's problems: a step that hits the tooling or the
    press is an error on its bend, with the least tooling change that would
    clear it (sequence.suggest_fix); an order that is not collision-free, or
    was cut short by the search budget, a caution."""
    if seq is None or not seq.steps:
        return []
    from .drawing import bend_numbers

    unit = None
    if opts is not None:
        from .report import resolve_unit

        unit = resolve_unit(part, opts)
    nums = bend_numbers(part)
    out = []
    for i, st in enumerate(seq.steps):
        if not st.hits:
            continue
        when = {"start": [], "end": []}
        for w, what in st.hits:
            if what not in when[w]:
                when[w].append(what)
        bits = []
        if when["start"]:
            bits.append("loading it, the part hits the " + ", ".join(when["start"]))
        if when["end"]:
            bits.append("at the bottom of the stroke it hits the "
                        + ", ".join(when["end"]))
        out.append(Finding(
            ERROR, "collision",
            f"step {st.number} (bend {nums.get(st.bend_id, st.bend_id)}): "
            + "; ".join(bits) + ". " + _fix_text(seq, i, unit),
            (st.bend_id,)))
    plan = getattr(seq, "plan", None)
    for su in (plan.setups if plan is not None else ()):
        if not su.note:
            continue
        steps = ", ".join(str(n) for n in su.steps)
        bends = tuple(seq.steps[n - 1].bend_id for n in su.steps
                      if 0 < n <= len(seq.steps))
        if "rack" in su.note:
            text = (f"setup {su.number} (step {steps}): {su.note} -- add sections "
                    f"to the punch or die in Tooling..., or choose other tooling")
        else:
            span = unit.length(su.span) if unit is not None else f"{su.span:.0f} mm"
            text = (f"setup {su.number} (step {steps}): the tooling needs {span} of "
                    f"bed, {su.note}")
        out.append(Finding(ERROR, "setup", text, bends))
    if seq.note and not out:
        out.append(Finding(CAUTION, "sequence", "bend sequence: " + seq.note))
    return out


def _fix_text(seq, index, unit) -> str:
    from .sequence import suggest_fix

    try:
        fix = suggest_fix(seq, index, unit)
    except Exception:  # noqa: BLE001 -- the warning stands without it
        fix = None
    if fix is None:
        return ("No standard change of punch or die clears it here: change the "
                "order, or the part.")
    return f"It would clear with {fix.text}; or change the order."


def sort_findings(findings) -> list[Finding]:
    """Errors first; otherwise in the order found."""
    return sorted(findings, key=lambda f: 0 if f.severity == ERROR else 1)


# ---------------------------------------------------------------------------


def find_problems(part, opts, flat=None) -> list[Finding]:
    """Every finding for the part, errors first.

    `flat` is the current 2D flat; built here (pure numpy, fast) when not
    given. The geometric checks are skipped, with a log line, if it cannot be.
    """
    from .drawing import bend_frames, bend_numbers

    out: list[Finding] = [Finding(CAUTION, "detection", w) for w in part.warnings]
    if flat is None and part.bends:
        flat = _build_flat(part, opts)
    nums = bend_numbers(part)
    frames = {f.bend_id: f for f in bend_frames(part, flat)} if flat is not None else {}

    out += _bend_checks(part, opts, flat, nums, frames)
    if flat is not None and part.bends:
        try:
            out += _geometry_checks(part, opts, flat, nums, list(frames.values()))
        except Exception as exc:  # noqa: BLE001 -- a check must never stop a run
            LOGGER.warning("geometry checks failed: %s", exc)
    return sort_findings(out)


def _build_flat(part, opts):
    try:
        from .model2d import build
        from .unfold import solve

        result = solve(part, opts)
        part.transforms = result.transforms
        return build(part, result, opts)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("no flat for the geometry checks: %s", exc)
        return None


def _grain_dir(part, opts):
    """The rolling direction on the flat (unit 2-vector), or None if unset.

    The Grain setting is the sheet's rolling direction in the frame of the
    flat as shown and exported: 0 along X (the blank's long side, which the
    placement puts along X), 90 along Y. The blank is squared to it.
    """
    del part
    g = getattr(opts, "grain_deg", None)
    if g is None:
        return None
    a = math.radians(g)
    return np.array([math.cos(a), math.sin(a)])


def _at(frame) -> tuple[float, float] | None:
    return None if frame is None else (float(frame.mid[0]), float(frame.mid[1]))


# ---------------------------------------------------------------------------
# per bend
# ---------------------------------------------------------------------------


def _bend_checks(part, opts, flat, nums, frames) -> list[Finding]:
    from .report import bend_v_die, resolve_material, resolve_unit
    from .units import standard_dies_mm_for

    mat = resolve_material(part, opts)
    unit = resolve_unit(part, opts)
    dies = standard_dies_mm_for(unit)
    t = part.thickness
    grain = _grain_dir(part, opts)
    out: list[Finding] = []

    for b in sorted(part.bends.values(), key=lambda x: x.id):
        n = nums.get(b.id, b.id)
        fr = frames.get(b.id)
        at = _at(fr)
        v = bend_v_die(b, part, opts, dies)
        r = b.r_actual_or_cad

        def add(sev, code, text, _b=b, _at=at):
            out.append(Finding(sev, code, text, (_b.id,), _at))

        # --- tooling against the CAD radius --------------------------------
        if b.radius_matched is False and b.tool is None and b.r_manual is None:
            add(CAUTION, "tool_none",
                f"bend {n}: no suitable punch and die forms within "
                f"{unit.length(opts.radius_match_tol)} of the CAD radius "
                f"R{unit.length(b.r_inner, False)}. The flat is developed at the "
                f"CAD radius; pick tooling or enter the radius on the Bends tab."
                + _recommendation(b, part, mat, opts, unit))
        if b.tool is not None:
            from .tooling import Rules, pair_problems

            why = pair_problems(b, b.tool, part, mat, Rules.from_opts(opts))
            if why:
                add(ERROR, "tool_unsuitable",
                    f"bend {n}: {b.tool.name} does not suit this bend: "
                    + "; ".join(why) + "."
                    + _recommendation(b, part, mat, opts, unit))
            else:
                from .tooling import pair_cautions

                warn = pair_cautions(b, b.tool, Rules.from_opts(opts), opts.method)
                if warn:
                    add(CAUTION, "tool_caution",
                        f"bend {n}: {b.tool.name} forms it, but " + "; ".join(warn)
                        + ". Pairs like this are not picked automatically."
                        + _recommendation(b, part, mat, opts, unit))
            new = [t for t in (b.tool.punch, b.tool.die) if t.recommended]
            if new:
                from .recommend import describe

                add(CAUTION, "tool_new",
                    f"bend {n} is formed with tooling that is not in the library: "
                    + " and ".join(describe(t) for t in new)
                    + ". Buy or make it, or add it to the library with Tooling...")
        if b.radius_source != "cad" and abs(r - b.r_inner) > opts.radius_match_tol + 1e-9:
            how = b.tool.name if b.tool is not None else "the hand-entered radius"
            add(CAUTION, "tool_mismatch",
                f"bend {n}: formed at R{unit.length(r, False)} ({how}) but "
                f"modeled at R{unit.length(b.r_inner, False)} -- more than "
                f"{unit.length(opts.radius_match_tol)} apart. The flat holds the "
                f"outside dimensions; the inside radius will not match the model.")
        if b.flat_width < 0:
            add(ERROR, "flat_overlap",
                f"bend {n}: at R{unit.length(r, False)} the flanges overlap "
                f"in the flat by {unit.length(-b.flat_width)}. The radius is much "
                f"larger than modeled; check that the outside dimensions can "
                f"still be held.")

        # --- minimum inside radius, and the grain --------------------------
        r_min_transverse, r_min_grain = mat.min_radius_t
        if r < r_min_transverse * t:
            add(ERROR, "radius_min",
                f"bend {n}: inside radius {r:.2f} mm is below the minimum "
                f"for {mat.name} ({r_min_transverse * t:.2f} mm = {r_min_transverse}t). "
                f"Expect cracking on the outside of the bend.")
        elif r < r_min_grain * t:
            along = None
            if grain is not None and fr is not None:
                along = abs(float(fr.d @ grain)) > math.cos(math.radians(45.0)) + 1e-6
            if along is None:
                add(CAUTION, "radius_grain",
                    f"bend {n}: inside radius {r:.2f} mm is acceptable across "
                    f"the grain but below the {r_min_grain}t minimum with the grain. "
                    f"Constrain the blank orientation when nesting.")
            elif along:
                add(ERROR, "radius_grain",
                    f"bend {n}: the bend line runs WITH the grain and the inside "
                    f"radius {r:.2f} mm is below the {r_min_grain}t minimum for that "
                    f"({r_min_grain * t:.2f} mm). Expect cracking: turn the blank "
                    f"90° on the sheet or open the radius.")

        # --- natural air-bend radius ---------------------------------------
        # A bend formed with library tooling already HAS the tooling's radius,
        # so this only asks about bends at a CAD or hand-entered radius.
        r_nat = natural_air_bend_radius(v, mat)
        if b.tool is None and r_nat > 0 and abs(r - r_nat) / r_nat > 0.25:
            k_nat = k_factor(r_nat, t, mat, opts.method)
            ba_nat = bend_allowance(b.angle, r_nat, t, k_nat)
            error = abs(ba_nat - b.bend_allowance)
            add(CAUTION, "natural_radius",
                f"bend {n}: the bend is set to R{r:.2f} but a {v:.0f} mm "
                f"V-die naturally air bends {mat.name} to about R{r_nat:.2f}. "
                f"Either change the die, bottom the bend, or re-model the radius -- "
                f"otherwise the blank is developed for a radius the tooling will not "
                f"produce, and every bend lands {error:.3f} mm out "
                f"({error * len(part.bends):.3f} mm over the whole part).")

        # --- springback -------------------------------------------------------
        if getattr(opts, "springback_auto", True):
            from .springback import RADIUS_OPENS, estimate, measured_for

            gc = abs(float(fr.d @ grain)) if grain is not None and fr is not None else None
            sb = estimate(mat, t, r, b.angle_deg, opts.method, gc,
                          measured_for(mat, getattr(opts, "springback_measured", None)))
            if sb is not None and sb.takes_no_set:
                add(ERROR, "springback",
                    f"bend {n}: at R{r:.2f} on {t:.2f} mm {mat.name} the bend stays "
                    f"elastic and springs back flat. It cannot be air bent; roll or "
                    f"bump-bend it.")
            elif sb is not None and not sb.measured and \
                    sb.opens > max(RADIUS_OPENS * r, opts.radius_match_tol):
                add(CAUTION, "springback",
                    f"bend {n}: springs back about {sb.angle_deg:.1f}° and the inside "
                    f"radius opens from R{r:.2f} to about R{sb.r_released:.2f} when "
                    f"released. Overbend to {b.angle_deg + sb.angle_deg:.1f}° and check "
                    f"the formed radius against its tolerance.")

        # --- tonnage --------------------------------------------------------
        tons = air_bend_tonnage(b.length_material, t, v, mat,
                                newtons_per_unit=unit.newtons_per_force_unit)
        if opts.press_capacity_t is not None and tons > opts.press_capacity_t:
            add(ERROR, "tonnage",
                f"bend {n}: needs about {tons:.1f} t but the press is rated "
                f"{opts.press_capacity_t:.1f} t. Use a wider die or bend in stages.")

        # --- flanges too short for the die -----------------------------------
        min_flange = min_flange_length(v, 180.0 - math.degrees(b.angle))
        for fid in (b.flange_a, b.flange_b):
            fl = part.flanges.get(fid)
            if fl is None or b.length_envelope <= 0:
                continue
            approx = fl.area / b.length_envelope
            if approx < min_flange:
                add(ERROR, "flange_short",
                    f"flange {fid} at bend {n} is roughly {approx:.1f} mm wide, under "
                    f"the {min_flange:.1f} mm minimum for a {v:.0f} mm V-die at "
                    f"{b.angle_deg:.0f}° (a sharper bend needs a longer flange: it "
                    f"leans further into the V). It will fall into the die rather "
                    f"than sit on the shoulders.")

    # --- holes near bends --------------------------------------------------
    for h in part.holes:
        for b in sorted(part.bends.values(), key=lambda x: x.id):
            d = distance_to_bend_zone(h.center, b)
            zone = b.r_inner + 1.5 * t
            if d < zone:
                xy = None
                if flat is not None and h.flange_id is not None:
                    p = flat.to_flat(part, h.flange_id, h.center)
                    xy = None if p is None else (float(p[0]), float(p[1]))
                out.append(Finding(
                    CAUTION, "hole_near_bend",
                    f"hole at {np.round(h.center, 1).tolist()} sits {d:.1f} mm from "
                    f"bend {nums.get(b.id, b.id)}, inside the {zone:.1f} mm deformation "
                    f"zone. It will distort into an oval. Move it, or pierce after "
                    f"forming.", (b.id,), xy or _at(frames.get(b.id)), (h.id,)))
                break
    return out


def _recommendation(bend, part, mat, opts, unit) -> str:
    """' Recommended: ...' for a warning about missing or unsuitable tooling,
    or '' when the library already has a suitable in-range pair, or nothing
    standard forms the bend."""
    from .recommend import recommend
    from .tooling import Library, Rules, needs_rec

    lib = opts.tooling or Library()
    rules = Rules.from_opts(opts)
    if not needs_rec(bend, lib, part, mat, opts.method, rules):
        return ""
    units = "in" if unit.name == "in" else "mm"
    recs = recommend(bend, lib, part, mat, opts.method, rules, units, limit=2)
    if not recs:
        return (" No standard punch and die forms this radius within the match "
                "tolerance.")
    return " Recommended: " + "; or ".join(r.text(unit) for r in recs) + "."


def distance_to_bend_zone(point, bend) -> float:
    from . import geom

    return abs(geom.point_line_distance(point, bend.axis_point, bend.axis_dir)
               - bend.r_inner)


# ---------------------------------------------------------------------------
# from the flat's geometry
# ---------------------------------------------------------------------------


def _geometry_checks(part, opts, flat, nums, frames) -> list[Finding]:
    from .drawing import Blank
    from .report import bend_v_die, resolve_unit
    from .units import standard_dies_mm_for

    unit = resolve_unit(part, opts)
    dies = standard_dies_mm_for(unit)
    blank = Blank(flat)
    t = part.thickness
    eps = max(0.1 * t, 0.05)
    clear_t = float(getattr(opts, "cut_clearance_t", 2.0))
    seg_v = float(getattr(opts, "min_segment_v", 1.0))
    out: list[Finding] = []

    # Each place a bend zone stops: (frame, along, outward sign).
    ends: list[tuple] = []
    for f in frames:
        b = part.bends[f.bend_id]
        L = f.length
        segs, partial = _segments(blank, f, eps)
        n = nums.get(f.bend_id, f.bend_id)
        if partial is not None:
            p = f.at(partial, 0.0)
            out.append(Finding(
                ERROR, "cut_in_bend",
                f"bend {n}: a hole or cut-out runs into the bend zone "
                f"{unit.length(partial)} along the bend line. The bend will "
                f"distort around it. Move it clear of the bend (at least "
                f"{unit.length(clear_t * t + b.r_actual_or_cad)} from it) or open "
                f"it into a full relief across the bend.",
                (f.bend_id,), (float(p[0]), float(p[1]))))
        if not segs:
            continue
        if len(segs) > 1:
            lengths = ", ".join(unit.length(s1 - s0, False) for s0, s1 in segs)
            gap = (segs[0][1] + segs[1][0]) / 2.0
            p = f.at(gap, 0.0)
            out.append(Finding(
                CAUTION, "interrupted",
                f"bend {n} is interrupted: a cut-out crosses the whole bend zone "
                f"and it forms as {len(segs)} separate segments ({lengths} "
                f"{unit.label}). Each segment end needs a relief, and the segments "
                f"must still line up after forming.",
                (f.bend_id,), (float(p[0]), float(p[1]))))
        v = bend_v_die(b, part, opts, dies)
        for s0, s1 in segs:
            if s1 - s0 < seg_v * v:
                p = f.at((s0 + s1) / 2.0, 0.0)
                out.append(Finding(
                    CAUTION, "short_segment",
                    f"bend {n}: a bend segment only {unit.length(s1 - s0)} long, "
                    f"under {seg_v:g} x the {unit.length(v)} V-opening. Short bends "
                    f"twist and slip in the die; it may need a segmented punch or "
                    f"a hand finish.",
                    (f.bend_id,), (float(p[0]), float(p[1]))))
            ends.append((f, _true_end(blank, f, s0, -1.0, b, t, eps), -1.0))
            ends.append((f, _true_end(blank, f, s1, +1.0, b, t, eps), +1.0))
        out += _near_cuts(blank, f, segs, b, t, eps, clear_t, unit, n)

    # Corners: two bends ending near each other.
    corner = set()
    for i in range(len(ends)):
        fi, si, oi = ends[i]
        pi = fi.at(si, 0.0)
        for j in range(i + 1, len(ends)):
            fj, sj, oj = ends[j]
            if fj.bend_id == fi.bend_id:
                continue
            pj = fj.at(sj, 0.0)
            bi, bj = part.bends[fi.bend_id], part.bends[fj.bend_id]
            reach = fi.half + fj.half + bi.r_actual_or_cad + bj.r_actual_or_cad + 2 * t
            if float(np.linalg.norm(pi - pj)) > reach:
                continue
            corner.update({i, j})
            c = _corner_point(fi, pi, fj, pj, reach)
            probes = np.array([c, (pi + pj) / 2.0])
            if blank.contains(probes).any():
                ni, nj = sorted((nums.get(fi.bend_id), nums.get(fj.bend_id)))
                out.append(Finding(
                    ERROR, "corner_relief",
                    f"bends {ni} and {nj} meet at a corner with no corner relief. "
                    f"The material at the corner has nowhere to go and will crack "
                    f"or bulge. Add a corner relief (a hole or notch at the bend "
                    f"lines' intersection, at least "
                    f"{unit.length(2 * max(bi.r_actual_or_cad, bj.r_actual_or_cad) + 2 * t)} "
                    f"across).",
                    (fi.bend_id, fj.bend_id), (float(c[0]), float(c[1]))))

    # Single bend ends running into flat material.
    for k, (f, s, out_sign) in enumerate(ends):
        if k in corner:
            continue
        found = _relief_at(blank, f, s, out_sign, part.bends[f.bend_id], t, eps)
        if found is None:
            continue
        depth, p = found
        b = part.bends[f.bend_id]
        n = nums.get(f.bend_id, f.bend_id)
        need = RELIEF_DEPTH_T * t
        grow = zone_growth(b, f)
        wider = ""
        if grow > 0.05 * t:
            wider = (f" Formed at R{unit.length(b.r_actual_or_cad, False)} rather than "
                     f"the CAD R{unit.length(b.r_inner, False)}, the bend zone is "
                     f"{unit.length(2 * grow)} wider than modeled, and the relief "
                     f"has to clear the zone actually formed.")
        if depth < 0.25 * t:
            if depth > -0.25 * t - grow and depth > -0.5 * t:
                where = ("its relief (or cut) stops right at the edge of the bend "
                         "zone, so the bend still ends in solid material")
            else:
                where = "it ends in solid material with no bend relief"
            out.append(Finding(
                ERROR, "no_relief",
                f"bend {n}: {where}. The flange beside it stays flat while the "
                f"bend pulls on it, so the corner tears. Run a relief at least "
                f"{unit.length(t)} wide on {unit.length(need)} past the bend zone "
                f"(about {unit.length(need - depth)} further than now), or end the "
                f"bend at an edge with nothing beside it." + wider,
                (f.bend_id,), (float(p[0]), float(p[1]))))
        elif depth < need:
            out.append(Finding(
                CAUTION, "shallow_relief",
                f"bend {n}: the bend relief stops {unit.length(depth)} past the "
                f"bend zone; at least {unit.length(need)} ({RELIEF_DEPTH_T:g}t) "
                f"stops the corner tearing." + wider,
                (f.bend_id,), (float(p[0]), float(p[1]))))
    return out


def zone_growth(bend, f=None) -> float:
    """How far the zone the bend really forms reaches past the flat's bend
    strip, each side (mm).

    The flat keeps every flange at its CAD tangent line and holds the formed
    part's outside dimensions, so a bend formed at a bigger radius than the
    CAD's gets a NARROWER strip -- but on the sheet the real tangent lines are
    further out, by the change in setback:

        (R formed - R CAD) * tan(angle / 2)

    (OSSB(R_formed) - OSSB(R_cad), independent of the K-factor). Zero when it
    is formed at or under the CAD radius."""
    dr = bend.r_actual_or_cad - bend.r_inner
    if dr <= 0:
        return 0.0
    return dr * math.tan(min(abs(bend.angle), math.radians(179.0)) / 2.0)


def _zone_offsets(half: float, eps: float) -> np.ndarray:
    if half <= 2 * eps:
        return np.array([0.0])
    return np.array([-half + eps, -half / 2.0, 0.0, half / 2.0, half - eps])


def _segments(blank, f, eps):
    """Stretches of the bend line where the bend zone is all material.

    Returns (segments [(start, end) along the line], first partly-cut place
    or None). A place where the zone is only PARTLY material is a cut running
    into the bend; a place where it is empty all the way across is a gap
    between segments. Empty stretches at either end are just where the bend
    stops (a skewed end), not interruptions.
    """
    L = f.length
    n = int(min(400, max(24, L / max(5.0 * eps, L / 400.0))))
    along = np.linspace(eps, L - eps, n) if L > 2 * eps else np.array([L / 2.0])
    across = _zone_offsets(f.half, eps)
    pts = f.at(along[:, None], across[None, :]).reshape(-1, 2)
    inside = blank.contains(pts).reshape(len(along), len(across))
    full = inside.all(axis=1)
    some = inside.any(axis=1)

    partial = None
    solid_idx = np.flatnonzero(full)
    if len(solid_idx):
        lo, hi = solid_idx[0], solid_idx[-1]
        mid = (some & ~full)[lo:hi + 1]
        if mid.any():
            partial = float(along[lo + int(np.flatnonzero(mid)[0])])

    segs = []
    start = None
    step = (along[1] - along[0]) if len(along) > 1 else L
    for i, ok in enumerate(full):
        if ok and start is None:
            start = i
        if (not ok or i == len(full) - 1) and start is not None:
            end = i if ok else i - 1
            s0 = 0.0 if start == 0 else float(along[start]) - step / 2.0
            s1 = L if end == len(full) - 1 else float(along[end]) + step / 2.0
            segs.append((s0, s1))
            start = None
    return segs, partial


def _true_end(blank, f, s, out_sign, bend, t, eps) -> float:
    """Where the bend really stops: past the last place its zone is all
    material, the first place it is empty all the way across.

    A chamfered, filleted or skewed end tapers the zone off over a short
    stretch; the relief is judged beyond that, not inside the taper (which
    would read as solid material against the bend).
    """
    r = bend.r_actual_or_cad
    limit = 2.0 * f.half + 2.0 * (r + t)
    step = max(min(eps, 0.25 * t), 0.02)
    dist = np.arange(step, limit + step, step)
    across = _zone_offsets(f.half, eps)
    pts = f.at((s + out_sign * dist)[:, None], across[None, :]).reshape(-1, 2)
    some = blank.contains(pts).reshape(len(dist), len(across)).any(axis=1)
    empty = np.flatnonzero(~some)
    if not len(empty):
        return s + out_sign * limit
    return s + out_sign * (float(dist[empty[0]]) - step)


def _relief_at(blank, f, s, out_sign, bend, t, eps):
    """How far past the bend zone the material starts, beyond one bend end.

    Probes a line across the bend just beyond its (true) end. None if there is
    no material there at all (the bend ends at an edge), or if the material
    there does not carry on along the bend line for R + 2t -- a fillet or
    chamfer flaring the flange out by a little, not a flange the bend tears
    away from. Else (depth past the tangent line, where); below zero means
    material right against the bend zone.
    """
    r = bend.r_actual_or_cad
    grow = zone_growth(bend, f)
    reach = f.half + grow + 3.0 * (r + t) + t
    delta = max(0.25 * t, eps)
    offsets = np.linspace(0.0, reach, 60)
    need = RELIEF_DEPTH_T * t

    def first(s_probe, side):
        pts = f.at(np.full(len(offsets), s_probe), side * offsets)
        inside = blank.contains(pts)
        if not inside.any():
            return None
        i = int(np.flatnonzero(inside)[0])
        # Measured from the zone the bend really forms (wider than the flat's
        # strip when it is formed at a bigger radius than the CAD's).
        return float(offsets[i]) - f.half - grow, pts[i]

    worst = None
    for side in (-1.0, 1.0):
        hit = first(s + out_sign * delta, side)
        if hit is None:
            continue
        depth, where = hit
        # A hole beyond the end is a relief hole only if the material after it
        # is further out; material only at the far end of the probe means the
        # bend ends at an edge with an unrelated flange beyond.
        if depth > 3.0 * (r + t):
            continue
        if depth < need:
            # Only a flange that runs on beside the bend holds it back.
            later = first(s + out_sign * (delta + r + 2.0 * t), side)
            if later is None or later[0] >= need:
                continue
        if worst is None or depth < worst[0]:
            worst = (depth, where)
    return worst


def _corner_point(fi, pi, fj, pj, reach):
    """Where the two bend lines meet, if they meet near their ends."""
    di, dj = fi.d, fj.d
    cross = di[0] * dj[1] - di[1] * dj[0]
    if abs(cross) > math.sin(math.radians(10.0)):
        w = pj - pi
        s = (w[0] * dj[1] - w[1] * dj[0]) / cross
        c = pi + s * di
        if float(np.linalg.norm(c - pi)) <= reach and float(np.linalg.norm(c - pj)) <= reach:
            return c
    return (pi + pj) / 2.0


def _near_cuts(blank, f, segs, bend, t, eps, clear_t, unit, n):
    """A notch or cut edge alongside the bend zone, closer than the clearance.

    Probes outward from each tangent line along every segment (keeping clear
    of the segment ends, which the relief checks cover). Empty space that has
    material beyond it is a cut, not the flange's own edge; flange holes are
    left to the hole check.
    """
    r = bend.r_actual_or_cad
    clearance = clear_t * t + r
    margin = r + 2 * t
    out = []
    for s0, s1 in segs:
        if s1 - s0 <= 2 * margin:
            continue
        along = np.linspace(s0 + margin, s1 - margin,
                            int(min(200, max(8, (s1 - s0) / max(t, 0.5)))))
        offs = np.linspace(eps, clearance, 6)
        beyond = clearance + 2.0 * t
        for side in (-1.0, 1.0):
            near = f.at(along[:, None], side * (f.half + offs[None, :]))
            far = f.at(along, side * (f.half + beyond))
            near_in = blank.contains(near.reshape(-1, 2)).reshape(len(along), len(offs))
            far_in = blank.contains(far)
            empty = (~near_in).any(axis=1)
            # The flange's own edge empties the probe all along the bend
            # (that is a short flange, checked elsewhere); a cut empties it
            # locally, or has material again beyond it.
            gap = empty & far_in
            if not gap.any() and empty.any() and empty.mean() < 0.9:
                gap = empty
            if not gap.any():
                continue
            i = int(np.flatnonzero(gap)[0])
            j = int(np.flatnonzero(~near_in[i])[0])
            p = near[i, j]
            if blank.in_hole(p[None, :])[0]:
                continue
            out.append(Finding(
                CAUTION, "near_cut",
                f"bend {n}: a notch or cut edge comes within "
                f"{unit.length(float(offs[j]))} of the bend zone. Keep cuts at "
                f"least {unit.length(clearance)} away ({clear_t:g}t + R) or they "
                f"distort and tear as it bends.",
                (f.bend_id,), (float(p[0]), float(p[1]))))
            return out
    return out
