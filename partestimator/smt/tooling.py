"""The in-house press brake tooling library, and which tool forms each bend.

WHY THE RADIUS IS NOT THE CAD RADIUS
------------------------------------
The model gives every bend an inside radius. The shop gets whatever radius its
tooling produces. In air bending that is set mostly by the die opening (the
"20 percent rule", `materials.natural_air_bend_radius`), with the punch nose as
a floor: a nose larger than the natural radius wraps the sheet round itself.
When bottoming or coining, the sheet is pressed round the nose, so the radius
is the punch radius.

So a tool here is a punch and a die, and its radius is COMPUTED for the
material and method in hand rather than stored:

    air                  R = max(punch radius, air_radius_coeff * V)
    bottoming / coining  R = punch radius

The same tool on aluminium and on stainless gives different radii. That is the
physics, not an inconsistency.

THE LIBRARY FILE
----------------
`partestimator/data/tooling.csv`, one row per punch/die set:

    name,punch_radius,v_opening,units,notes

`units` is `in` or `mm` and applies to both dimensions on that row. Edit it in
Excel or from "Tooling..." in the Sheet Metal tab. Values are held in
millimetres internally, like every other length in this package.

WHAT A BEND CARRIES
-------------------
`Bend.tool` (a `Tool`, or None) and `Bend.r_manual` (mm, or None) are the
user's choice; `allowance` resolution turns them into `Bend.r_actual`. With
neither set the bend is formed at its CAD radius, exactly as before this
module existed.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

#: Columns of tooling.csv, in order.
HEADER = ("name", "punch_radius", "v_opening", "units", "notes")

#: The shipped library. Starts as a header only: the tools are the shop's own.
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tooling.csv"

MM_PER_IN = 25.4

#: Default auto-pick window: a tool is matched to a bend when its radius is
#: within this of the CAD radius. 0.030 in, held in mm.
DEFAULT_MATCH_TOL_MM = 0.030 * MM_PER_IN


@dataclass(frozen=True)
class Tool:
    """One punch and die set."""

    name: str
    punch_radius: float      # mm
    v_opening: float         # mm
    units: str = "in"        # what the row was entered in, for writing it back
    notes: str = ""

    def radius(self, material, method: str = "air") -> float:
        """The inside radius this tool forms, in mm. See the module docstring."""
        if method in ("bottoming", "coining"):
            return self.punch_radius
        coeff = getattr(material, "air_radius_coeff", 0.0) or 0.0
        return max(self.punch_radius, coeff * self.v_opening)


class ToolingError(ValueError):
    """A tooling.csv row that cannot be read."""


def _to_mm(value: float, units: str) -> float:
    return value * MM_PER_IN if units == "in" else value


def _from_mm(value: float, units: str) -> float:
    return value / MM_PER_IN if units == "in" else value


def parse_row(rec: dict, line: int = 0) -> Tool:
    """One CSV record as a Tool, or ToolingError saying what is wrong."""
    name = (rec.get("name") or "").strip()
    if not name:
        raise ToolingError(f"line {line}: no name")
    units = (rec.get("units") or "in").strip().lower()
    if units not in ("in", "mm"):
        raise ToolingError(f"line {line} ({name}): units must be 'in' or 'mm', not {units!r}")
    try:
        punch = float(rec.get("punch_radius") or "")
        v = float(rec.get("v_opening") or "")
    except ValueError:
        raise ToolingError(
            f"line {line} ({name}): punch_radius and v_opening must be numbers"
        ) from None
    if punch < 0 or v <= 0:
        raise ToolingError(
            f"line {line} ({name}): punch_radius must be >= 0 and v_opening > 0"
        )
    return Tool(
        name=name,
        punch_radius=_to_mm(punch, units),
        v_opening=_to_mm(v, units),
        units=units,
        notes=(rec.get("notes") or "").strip(),
    )


def load_tools(path: str | Path | None = None) -> tuple[list[Tool], list[str]]:
    """Every readable tool in the library, and a message for each row that was
    skipped. A missing file is an empty library, not an error."""
    p = Path(path) if path else DATA_PATH
    if not p.exists():
        return [], []
    tools: list[Tool] = []
    problems: list[str] = []
    seen: set[str] = set()
    with p.open(newline="", encoding="utf-8-sig") as fh:
        for line, rec in enumerate(csv.DictReader(fh), start=2):
            if not any((v or "").strip() for v in rec.values() if isinstance(v, str)):
                continue                      # a blank line Excel left behind
            try:
                tool = parse_row(rec, line)
            except ToolingError as exc:
                problems.append(str(exc))
                continue
            if tool.name in seen:
                problems.append(f"line {line}: duplicate name {tool.name!r}, skipped")
                continue
            seen.add(tool.name)
            tools.append(tool)
    return tools, problems


def save_tools(tools: list[Tool], path: str | Path | None = None) -> Path:
    p = Path(path) if path else DATA_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        for t in tools:
            w.writerow((
                t.name,
                f"{_from_mm(t.punch_radius, t.units):.6g}",
                f"{_from_mm(t.v_opening, t.units):.6g}",
                t.units,
                t.notes,
            ))
    return p


# ---------------------------------------------------------------------------
# matching tools to bends
# ---------------------------------------------------------------------------


def ranked(r_cad: float, tools, material, method: str, tol_mm: float):
    """Every tool as (tool, radius_mm, |radius - r_cad|, in_range), closest
    first. Tools within `tol_mm` of the CAD radius come before the rest."""
    out = []
    for t in tools:
        r = t.radius(material, method)
        d = abs(r - r_cad)
        out.append((t, r, d, d <= tol_mm + 1e-9))
    out.sort(key=lambda row: (not row[3], row[2], row[0].name))
    return out


def best_match(r_cad: float, tools, material, method: str, tol_mm: float):
    """The closest tool within `tol_mm` of the CAD radius, or None."""
    for t, _r, _d, ok in ranked(r_cad, tools, material, method, tol_mm):
        return t if ok else None
    return None


def auto_assign(part, tools, material, method: str, tol_mm: float) -> None:
    """Give every bend the closest in-range tool, or leave it at its CAD radius.

    Only ever picks within tolerance. A bend with no tool in range keeps its
    CAD radius and is flagged (`radius_matched = False`), which the warnings
    pick up; the user can still choose any tool for it by hand.
    """
    from .materials import get_material

    mat = get_material(material) if isinstance(material, str) else material
    for b in part.bends.values():
        b.r_manual = None
        if not tools:
            b.tool = None
            b.radius_matched = None
            continue
        tool = best_match(b.r_inner, tools, mat, method, tol_mm)
        b.tool = tool
        b.radius_matched = tool is not None


def set_tool(bend, tool: Tool | None) -> None:
    """Form this bend with `tool` (None: back to the CAD radius)."""
    bend.tool = tool
    bend.r_manual = None


def set_manual(bend, r_mm: float) -> None:
    """Form this bend at a radius typed in by hand, with no library tool."""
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
    """Distinct brake setups the part needs.

    One per distinct library tool. A bend without a tool (manual or CAD radius)
    still needs SOME tooling, and bends sharing a radius can share it, so each
    distinct radius among those counts once.
    """
    keys = set()
    for b in part.bends.values():
        if b.tool is not None:
            keys.add(("tool", b.tool.name))
        else:
            keys.add(("r", round(b.r_actual or b.r_inner, 3)))
    return len(keys)
