"""Shop tuning: a library of parts your shop has run, and the cycle-time
model fitted to them.

WHY

The estimate is built bottom-up from published cutting data. No catalogue
knows your machines, fixtures, tooling or programmers, so out of the box it
is a physically sensible starting point, not your shop's number. The way to
close that gap is to measure it: keep a library of parts you have actually
run, each with the inputs it was run with and the door-to-door minutes it
took, and fit a few of the shop-profile settings until the estimates match.

WHAT IS KEPT

Not the STEP files. When a part is added, its geometry is analysed once and
what the estimate reads is CAPTURED -- the derived feature vector (volumes,
areas by surface type, edge lengths, radii, thin-wall share...), every hole
(diameter, depth, axis) and, for round parts, the turning profile. That is a
few kilobytes of JSON per part, and it is all the estimate ever needs, so the
library never goes back to the model. The STEP file's path is noted only so
"Open in Machining tab" can show the part again while it is still there.

What can change after capture is the part's INPUTS -- material, process,
finish, operations, tapped holes and the stock -- and those are re-applied
to the captured geometry on every estimate.

WHERE

    <the tool's folder>\\shop\\tuning\\   (or the folder in PE_TUNING_DIR)
        parts.csv          the library: one row per part; edit it in Excel too
        captured\\         <id>.json: each part's captured geometry
        shop_tuning.csv    the adjustments, laid over data/shop_profile.csv
        last_fit.json      a summary of the fit that is in use

It is in .gitignore: your shop's data never goes into the repository, and a
new shop starts from the published values and builds its own. It stays in
the tool's folder (the tool writes nothing outside it), so a new version
unzipped elsewhere starts empty: it finds the library of a copy of the tool
beside it (other_libraries) and merges it in (import_library), and parts
captured by an older analysis are brought up to date from their STEP files
with refresh_entries. Point PE_TUNING_DIR at a shared folder to share one
library and one tuning between the people in a shop.

shop_tuning.csv can hold ANY shop_profile.csv key -- spindle_hp, operations,
deburr_enabled. Rows marked `fit` are written by the fit; any other row is
yours and the fit leaves it alone (and fits on top of it).

THE FIT

Each part's estimate is a function of the chosen settings. The fit finds the
values that make estimate/measured closest to 1 across the library:

    minimise  sum over parts   rho( ln(estimate / measured) / 0.25 )^2
            + sum over settings     ( ln(value / shipped)     / ln 3 )^2

  * Errors are RATIOS (log), so a 2-minute part counts as much as a 2-hour
    one.
  * rho is a soft (Huber-like) loss: one bad record -- a measured time that
    included setup, a wrong operation count -- cannot drag the fit far.
  * The second sum keeps each setting near its shipped value unless the
    parts give a reason to move it. A setting the parts say nothing about
    (lathe settings with no lathe parts) simply stays put, and the report
    says the data did not pin it.

It is solved by Levenberg-Marquardt in numpy alone (no SciPy), on the log of
each setting, inside a factor of 10 either way. With 6+ parts it also
reports a cross-validated error: each part estimated by a fit that never saw
it -- the honest figure for what to expect on a new part.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from dataclasses import dataclass, field, fields, replace
from datetime import date, datetime
from pathlib import Path

import numpy as np

from partestimator import __version__

from .geometry import cycle_time, materials, shop
from .geometry import stock as st

ENV_DIR = "PE_TUNING_DIR"
FOLDER_NAME = "tuning"
LIBRARY_FILE = "parts.csv"
TUNING_FILE = "shop_tuning.csv"
#: This shop's starting values: what the fits hold each setting near in
#: place of the shipped value, and what estimates use where no fitted or
#: hand-set value says otherwise (make_start).
START_FILE = "shop_start.csv"
SUMMARY_FILE = "last_fit.json"
CAPTURED_DIR = "captured"
# Bump if the captured record changes shape. Records are never thrown away
# for being old -- the STEP file may be long gone -- so readers must cope
# with every format written so far.
CAPTURE_FORMAT = 1
# Bump when the analysis captures something new the estimate reads (as tool
# access and the planar/curved split did). A record from an older analysis
# still estimates -- the estimate falls back where a feature is missing --
# but not as a part captured today would, so the library offers to capture
# it again from its STEP file (refresh_entries).
ANALYSIS_VERSION = 7          # 3: detail edges and regions; 4: the envelope; 5: blends;
                              # 6: wall passes; 7: spline faces read as planes etc.
#: Version 7 changes only files exported with spline faces: a version-6
#: record counts as outdated only if most of its surface was read as splines.
SPLINE_SHARE = 0.5
# What a record written before ANALYSIS_VERSION was recorded must carry to
# count as current.
CURRENT_FEATURES = ("area_planar_in2", "access_checked", "detail_region_count",
                    "envelope_t_in", "access_blend_concave_in2", "access_wall_pass_length_in")

# The analysis the Machining window runs on every file. Kept here, the one
# place both it and the library read, so a captured part is always what the
# window would have seen.
ANALYSIS_OPTIONS = {
    "oriented_box": True,      # tightest stock size
    "cylinder": True,          # round-stock fit
    "undercut": False,         # expensive, coarse heuristic
    "edges": True,             # model edges for display
    "robust_concavity": False, # slow global point-in-solid fallback
    "edge_convexity": True,    # concave-edge complexity metric
    "extrusion_fit": True,     # open on an extrusion when one beats plate
}

PROCESSES = ("auto", "mill", "lathe")
STOCK_TYPES = ("plate", "round", "extrusion")

COLUMNS = ["include", "part", "id", "material", "process", "finish_uin",
           "tolerance_in", "operations", "tapped_holes", "stock_type", "stock_size",
           "stock_profile", "measured_min", "notes", "source_file", "added"]

README = """\
PartEstimator shop tuning
=========================

This folder is your shop's own data. It is never committed to the
repository.

The STEP files are not kept. Each part's geometry was analysed when it was
added and what the cycle-time estimate needs is in captured\\<id>.json.

parts.csv        One row per part. Edit it here in Excel (keep the header
                 row, save as CSV) or in the Shop tuning window.
  include        1 to use the part in the fit, 0 to leave it out
  part           a name for it
  id             links the row to captured\\<id>.json -- do not edit
  material       as named in the tool, e.g. Aluminum 6061-T6
  process        mill, lathe or auto
  finish_uin     target surface finish, micro-inches Ra
  tolerance_in   tightest tolerance, inches; picks the tolerance factor
  operations     machine operations (setups) per part
  tapped_holes   blank = detect from tap-drill sizes
  stock_type     plate, round or extrusion
  stock_size     plate: T x W x L     round: D x L     extrusion: length
                 inches; fractions are fine (1-1/4)
  stock_profile  extrusion only: AND10133-2004, or e.g. Angle 2 x 2 x 1/4
  measured_min   MEASURED door-to-door minutes PER PART, every operation,
                 load/unload and deburr at the machine included. NOT the
                 batch setup: divide that out or leave it off.
  notes          anything
  source_file    where the STEP file was when it was added (for reference)

shop_tuning.csv  The adjustments in use, over the tool's shop_profile.csv.
                 Rows with source "fit" come from the last saved fit. Add
                 your own rows (source "manual") for any shop_profile key,
                 e.g. tool_change_s,8,manual,timed at the VF-2 -- the fit
                 holds them as they are and fits the rest around them.

shop_start.csv   Your shop's starting values, in place of the published ones
                 ("Make these the starting values"). Estimates use them where
                 shop_tuning.csv says nothing, and the fits hold each setting
                 near them rather than near the published value.

Delete shop_tuning.csv and shop_start.csv (or press "Back to shipped values")
to go back to the published values.
"""


# ---------------------------------------------------------------------------
# where
# ---------------------------------------------------------------------------


def tool_dir() -> Path:
    """The PartEstimator folder (the one holding the launcher)."""
    return Path(__file__).resolve().parents[2]


def tuning_dir() -> Path:
    """$PE_TUNING_DIR, else the shop folder's tuning library (shopdir.py)."""
    env = os.environ.get(ENV_DIR, "").strip()
    if env:
        return Path(env).expanduser()
    from partestimator.shopdir import shop_path

    return shop_path(FOLDER_NAME)


def other_libraries(current: Path | None = None, limit: int = 300) -> list[Path]:
    """Tuning libraries kept by other copies of the tool beside this one in
    the same parent folder (an older version unzipped next to a newer one,
    or a copy kept under another name): the ones worth offering for import.
    Most recently changed first. Only looks; nothing is read or written
    outside those folders' parts.csv."""
    current = Path(current) if current is not None else tuning_dir()
    seen, out = set(), []

    def consider(folder: Path):
        try:
            key = folder.resolve()
            if key in seen or key == current.resolve():
                return
            seen.add(key)
            if (folder / LIBRARY_FILE).is_file():
                out.append(folder)
        except OSError:
            pass

    try:
        siblings = [d for d in tool_dir().parent.iterdir() if d.is_dir()][:limit]
    except OSError:
        siblings = []
    for d in siblings:
        consider(d / "shop" / FOLDER_NAME)      # copies since the shop folder
        consider(d / FOLDER_NAME)               # older copies
    return sorted(out, key=lambda f: -(f / LIBRARY_FILE).stat().st_mtime)


# ---------------------------------------------------------------------------
# numbers as people type them
# ---------------------------------------------------------------------------

_MIXED = re.compile(r"^(\d+(?:\.\d*)?)?\s*[- ]?\s*(?:(\d+)\s*/\s*(\d+))?$")


def parse_length(text: str) -> float:
    """'1.25', '1-1/4', '1 1/4', '5/8', '2"' and '2 in' -> inches."""
    s = str(text).strip().lower().replace('"', "").replace("in", "").strip()
    if not s:
        raise ValueError("empty")
    try:
        return float(s)
    except ValueError:
        pass
    m = _MIXED.match(s)
    if not m or not (m.group(1) or m.group(2)):
        raise ValueError(f"not a length: {text!r}")
    whole = float(m.group(1) or 0.0)
    frac = float(m.group(2)) / float(m.group(3)) if m.group(2) else 0.0
    return whole + frac


def parse_sizes(text: str) -> list[float]:
    """'1.25 x 4 x 6' -> [1.25, 4.0, 6.0]. 'x', 'X', '*' and the times sign
    all separate."""
    parts = [p for p in re.split(r"\s*[x×*]\s*", str(text).strip(), flags=re.IGNORECASE) if p]
    return [parse_length(p) for p in parts]


def _num(text, default=None, cast=float):
    s = str(text if text is not None else "").strip()
    if s == "":
        return default
    try:
        return cast(float(s)) if cast is int else cast(s)
    except ValueError:
        return default


def _fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# the library
# ---------------------------------------------------------------------------


@dataclass
class Entry:
    part: str
    id: str
    material: str = ""
    process: str = "mill"
    finish_uin: float = 63.0
    tolerance_in: float | None = None
    operations: int = 1
    tapped_holes: int | None = None
    stock_type: str = "plate"
    stock_size: str = ""
    stock_profile: str = ""
    measured_min: float | None = None
    include: bool = True
    notes: str = ""
    source_file: str = ""
    added: str = ""

    def to_row(self) -> dict:
        return {
            "include": "1" if self.include else "0",
            "part": self.part,
            "id": self.id,
            "material": self.material,
            "process": self.process,
            "finish_uin": _fmt(self.finish_uin),
            "tolerance_in": "" if self.tolerance_in is None else _fmt(self.tolerance_in),
            "operations": str(self.operations),
            "tapped_holes": "" if self.tapped_holes is None else str(self.tapped_holes),
            "stock_type": self.stock_type,
            "stock_size": self.stock_size,
            "stock_profile": self.stock_profile,
            "measured_min": "" if self.measured_min is None else _fmt(self.measured_min),
            "notes": self.notes,
            "source_file": self.source_file,
            "added": self.added,
        }

    @classmethod
    def from_row(cls, row: dict) -> "Entry":
        g = {k: (row.get(k) or "").strip() for k in COLUMNS}
        if not g["id"]:
            raise ValueError("no id (rows are added from the tool, which captures "
                             "the part's geometry)")
        process = g["process"].lower() or "auto"
        if process not in PROCESSES:
            raise ValueError(f"process {g['process']!r} is not mill, lathe or auto")
        stock_type = g["stock_type"].lower() or "plate"
        if stock_type not in STOCK_TYPES:
            raise ValueError(f"stock_type {g['stock_type']!r} is not one of "
                             f"{', '.join(STOCK_TYPES)}")
        measured = _num(g["measured_min"])
        if measured is not None and measured < 0:
            raise ValueError("measured_min is negative")
        return cls(
            part=g["part"] or g["id"],
            id=g["id"],
            material=g["material"],
            process=process,
            finish_uin=_num(g["finish_uin"], 63.0),
            tolerance_in=_num(g["tolerance_in"]),
            operations=max(_num(g["operations"], 1, int) or 1, 1),
            tapped_holes=_num(g["tapped_holes"], None, int),
            stock_type=stock_type,
            stock_size=g["stock_size"],
            stock_profile=g["stock_profile"],
            measured_min=measured,
            include=g["include"].lower() not in ("0", "no", "n", "false", "x"),
            notes=g["notes"],
            source_file=g["source_file"],
            added=g["added"],
        )


def file_id(path: Path) -> str:
    """A part's id: the start of its STEP file's SHA-1, so adding the same
    file twice finds the first entry."""
    h = hashlib.sha1()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class Library:
    """parts.csv and the captured geometry beside it."""

    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder) if folder is not None else tuning_dir()
        self.entries: list[Entry] = []
        self.errors: list[str] = []      # rows of parts.csv that could not be read

    @property
    def csv_path(self) -> Path:
        return self.folder / LIBRARY_FILE

    @property
    def captured_dir(self) -> Path:
        return self.folder / CAPTURED_DIR

    def ensure(self) -> None:
        """Create the folder, its README and an empty library."""
        self.captured_dir.mkdir(parents=True, exist_ok=True)
        readme = self.folder / "README.txt"
        if not readme.exists():
            readme.write_text(README, encoding="utf-8")
        if not self.csv_path.exists():
            self.save()

    # -- parts.csv -------------------------------------------------------------
    @classmethod
    def load(cls, folder: Path | None = None) -> "Library":
        lib = cls(folder)
        if not lib.csv_path.exists():
            return lib
        with lib.csv_path.open("r", newline="", encoding="utf-8-sig") as fh:
            for line, row in enumerate(csv.DictReader(fh), start=2):
                if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
                    continue
                try:
                    lib.entries.append(Entry.from_row(row))
                except ValueError as exc:
                    lib.errors.append(f"line {line}: {exc}")
        return lib

    def save(self) -> None:
        """Write parts.csv. A PermissionError usually means it is open in
        Excel."""
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.csv_path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            for e in self.entries:
                w.writerow(e.to_row())
        os.replace(tmp, self.csv_path)

    # -- entries and their captured geometry -----------------------------------
    def find(self, part_id: str) -> Entry | None:
        return next((e for e in self.entries if e.id == part_id), None)

    def snapshot_path(self, e: Entry) -> Path:
        return self.captured_dir / f"{e.id}.json"

    def has_snapshot(self, e: Entry) -> bool:
        return self.snapshot_path(e).is_file()

    def load_snapshot(self, e: Entry) -> dict | None:
        try:
            snap = json.loads(self.snapshot_path(e).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return snap if isinstance(snap, dict) and "features" in snap else None

    def save_snapshot(self, e: Entry, snap: dict) -> None:
        self.ensure()
        path = self.snapshot_path(e)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def add(self, entry: Entry, snap: dict) -> Entry:
        """Add (or, for an id already here, replace the geometry of) a part."""
        existing = self.find(entry.id)
        self.save_snapshot(entry, snap)
        if existing is None:
            if not entry.added:
                entry.added = date.today().isoformat()
            self.entries.append(entry)
            return entry
        return existing

    def remove(self, entry: Entry) -> None:
        self.entries.remove(entry)
        if self.find(entry.id) is None:
            try:
                self.snapshot_path(entry).unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# capturing a part: analysis results -> a small JSON record
# ---------------------------------------------------------------------------


def _plain(v):
    """JSON-safe: numpy scalars and arrays to Python numbers and lists."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (int, str)) or v is None:
        return v
    return str(v)


def capture(results: dict, stock, material: str = "") -> dict:
    """Everything the cycle-time estimate reads about a part's geometry.

    `results` is the analysis (pipeline.compute_analysis, as the Machining
    window holds it), `stock` the stock it is cut from. Stock and material
    are re-applied from the library row on every estimate; they are used
    here only so the captured features are complete as of today.
    """
    from .geometry import derived

    res = dict(results)
    res["stock"] = stock
    feats = derived.compute_derived_features(res, material=material)
    holes = [{
        "nominal_diameter_mm": float(getattr(h, "nominal_diameter_mm", 0.0)),
        "depth_mm": float(getattr(h, "depth_mm", 0.0)),
        "axis_direction": _plain(np.asarray(getattr(h, "axis_direction", (0, 0, 1)), float)),
        "axis_point": _plain(np.asarray(getattr(h, "axis_point", (0, 0, 0)), float)),
        "internal_groove_count": int(getattr(h, "internal_groove_count", 0) or 0),
    } for h in (results.get("holes") or [])]
    tg = results.get("turning")
    turning = ({f.name: _plain(getattr(tg, f.name)) for f in fields(tg)}
               if tg is not None else None)
    faces = [rec for rec in (_faces_record(stock, results),) if rec is not None]
    return {
        "format": CAPTURE_FORMAT,
        "analysis": ANALYSIS_VERSION,
        "tool_version": __version__,
        "captured": datetime.now().isoformat(timespec="seconds"),
        "features": _plain(dict(feats)),
        "holes": holes,
        "turning": turning,
        # Tabbed fixturing (geometry/fixture.py): the layout the estimate
        # charges the frame, channel and tabs from, for this stock.
        "fixture": _fixture_dict(results.get("fixture")),
        # Extrusion stock: the part's faces on the profile's own, for each
        # profile it has been placed in (extrusions.faces_on_profile).
        "extrusion_faces": faces,
    }


def _faces_record(stock, results: dict) -> dict | None:
    """The part's area on this extrusion's own faces, measured on the mesh
    where the stock is placed; None for other stock or without a mesh."""
    from .geometry import extrusions as ex

    if stock is None or not stock.is_extrusion or stock.placement is None:
        return None
    pts, tris = results.get("render_points"), results.get("render_triangles")
    if pts is None or tris is None or not len(pts):
        return None
    planar = curved = 0.0
    if stock.fits and stock.enough_material:
        planar, curved = ex.faces_on_profile(stock.profile, stock.placement, pts, tris)
    return {"profile": stock.profile.key, "planar_in2": planar, "curved_in2": curved}


def faces_for(snap: dict | None, profile) -> tuple[float, float] | None:
    """(planar, curved) in² the part keeps as `profile`'s own faces, as
    captured, or None when it was not measured in that profile."""
    for rec in (snap or {}).get("extrusion_faces") or []:
        if rec.get("profile") == profile.key:
            return float(rec.get("planar_in2") or 0.0), float(rec.get("curved_in2") or 0.0)
    return None


def _placed(results: dict, profile):
    """`profile` placed on the analysed part as the Machining window would."""
    from .geometry import extrusions as ex

    sp = results.get("shape_props")
    pts, tris = results.get("render_points"), results.get("render_triangles")
    have = pts is not None and tris is not None and len(pts)
    return ex.extrusion_stock(
        profile, results.get("rect_box"), results.get("cylinder"),
        points_mm=ex._sample(ex.surface_samples(pts, tris)) if have else None,
        mesh=(pts, tris) if have else None,
        part_volume_in3=sp.volume_mm3 / st.MM_PER_INCH ** 3 if sp is not None else None)


def _fixture_dict(plan):
    if plan is None:
        return None
    return plan if isinstance(plan, dict) else plan.to_dict()


@dataclass
class CapturedHole:
    """The attributes of a detected hole that the timing model reads."""
    nominal_diameter_mm: float
    depth_mm: float
    axis_direction: np.ndarray
    axis_point: np.ndarray
    internal_groove_count: int = 0


def _holes(snap: dict) -> list[CapturedHole]:
    return [CapturedHole(float(h["nominal_diameter_mm"]), float(h["depth_mm"]),
                         np.asarray(h.get("axis_direction", (0, 0, 1)), float),
                         np.asarray(h.get("axis_point", (0, 0, 0)), float),
                         int(h.get("internal_groove_count", 0) or 0))
            for h in snap.get("holes") or []]


def _turning(snap: dict):
    data = snap.get("turning")
    if not data:
        return None
    from .geometry.turning import TurningGeometry

    known = {f.name for f in fields(TurningGeometry)}
    kw = {k: v for k, v in data.items() if k in known}
    for k in ("axis_point_mm", "axis_direction", "profile_z_mm", "profile_r_mm"):
        if kw.get(k) is not None:
            kw[k] = np.asarray(kw[k], dtype=float)
    kw["axial_holes"] = [tuple(h) for h in kw.get("axial_holes") or []]
    return TurningGeometry(**kw)


# ---------------------------------------------------------------------------
# stock, written as a person would and rebuilt without the geometry
# ---------------------------------------------------------------------------


def find_profile(text: str):
    """An extrusion profile from what a person would write: a part number
    (AND10133-2004 / AMS...), '<Shape> <name>' (Angle 2 x 2 x 1/4), 'shape|name',
    or a bare catalog name if only one shape has it."""
    from .geometry import extrusions as ex

    s = (text or "").strip()
    if not s:
        return None
    try:
        sized = ex.parse_sized(s)
    except ValueError:
        return None
    if sized is not None:
        return sized
    if "|" in s:
        return ex.find(*[t.strip() for t in s.split("|", 1)])
    hit = ex.find_part_number(s)
    if hit is not None:
        return hit
    low = s.lower()
    profiles = ex.load_profiles()
    for p in profiles:
        if low in (f"{p.shape_label} {p.name}".lower(), f"{p.shape} {p.name}".lower()):
            return p
    named = [p for p in profiles if p.name.lower() == low]
    return named[0] if len(named) == 1 else None


def profile_text(p) -> str:
    """How an extrusion profile is written into parts.csv: a size entered by
    hand as its dimensions ('tee a=3 b=1.5 t=0.25 t2=0.25 fillet=0.25')."""
    if getattr(p, "sized", False):
        return p.spec_text()
    return p.name if (p.is_standard or p.custom) else f"{p.shape_label} {p.name}"


def stock_fields(stock) -> tuple[str, str, str]:
    """(stock_type, stock_size, stock_profile) for a StockSize."""
    if stock is None:
        raise ValueError("no stock")
    if stock.is_extrusion:
        return "extrusion", _fmt(stock.length_in), profile_text(stock.profile)
    if stock.is_round:
        return "round", f"{_fmt(stock.thickness_or_diameter_in)} x {_fmt(stock.length_in)}", ""
    return ("plate", f"{_fmt(stock.thickness_or_diameter_in)} x {_fmt(stock.width_in or 0.0)}"
                     f" x {_fmt(stock.length_in)}", "")


def stock_text(e: Entry) -> str:
    """One line for a table, readable back by parse_stock_text."""
    if e.stock_type == "extrusion":
        return f"extrusion {e.stock_profile} @ {e.stock_size}"
    return f"{e.stock_type} {e.stock_size}"


def parse_stock_text(text: str) -> tuple[str, str, str]:
    """'plate 1 x 4 x 6', 'round 2 x 6', 'extrusion AND10133-2004 @ 6.5'
    -> (stock_type, stock_size, stock_profile). Checked as it is parsed."""
    s = (text or "").strip()
    kind, _sp, rest = s.partition(" ")
    kind = kind.lower()
    if kind == "extrusion":
        profile, at, length = rest.partition("@")
        if not at:
            raise ValueError("write an extrusion as: extrusion <profile> @ <length>")
        fields_ = ("extrusion", length.strip(), profile.strip())
    elif kind in ("plate", "round"):
        fields_ = (kind, rest.strip(), "")
    else:
        raise ValueError("start with plate, round or extrusion")
    build_stock(Entry(part="", id="", stock_type=fields_[0], stock_size=fields_[1],
                      stock_profile=fields_[2]))
    return fields_


def build_stock(e: Entry):
    """The StockSize an entry was cut from, from its stock columns alone.
    Raises ValueError for a stock description that does not make sense."""
    try:
        size = parse_sizes(e.stock_size) if e.stock_size.strip() else []
    except ValueError as exc:
        raise ValueError(f"stock size {e.stock_size!r}: {exc}") from None
    if any(v <= 0 for v in size):
        raise ValueError(f"stock size {e.stock_size!r} has a zero")
    if e.stock_type == "plate":
        if len(size) != 3:
            raise ValueError(f"plate size needs T x W x L, got {e.stock_size!r}")
        return st.custom_rectilinear(*size)
    if e.stock_type == "round":
        if len(size) != 2:
            raise ValueError(f"round size needs D x L, got {e.stock_size!r}")
        return st.custom_cylindrical(*size)
    if e.stock_type != "extrusion":
        raise ValueError(f"stock type {e.stock_type!r}")
    prof = find_profile(e.stock_profile)
    if prof is None:
        raise ValueError(f"no extrusion profile called {e.stock_profile!r}")
    if len(size) != 1:
        raise ValueError(f"extrusion size is its length, got {e.stock_size!r}")
    from .geometry import extrusions as ex

    ex_in, ey_in = prof.envelope_in
    return st.StockSize(
        kind="extrusion", thickness_or_diameter_in=ex_in,
        width_in=None if prof.shape in ex.ROUND_SHAPES else ey_in,
        length_in=size[0], volume_in3=prof.area_in2 * size[0], basis=st.EXTRUSION,
        profile=prof, min_length_in=size[0], recommended_length_in=size[0])


def auto_stock(results: dict):
    """The stock the Machining window opens a part on: an extrusion when the
    analysis found one beats plate, else the recommended plate or bar."""
    from .geometry import extrusions as ex

    rect, cyl = results.get("rect_box"), results.get("cylinder")
    primary = results.get("primary")
    found = results.get("extrusion")
    if found and not (primary == "cylindrical" and cyl is not None):
        prof = ex.find(*found)
        if prof is not None:
            s = _placed(results, prof)
            if s is not None:
                return s
    return results.get("stock") or st.compute_stock(primary, rect, cyl)


# ---------------------------------------------------------------------------
# adding STEP files: analysed in worker processes, captured, not kept
# ---------------------------------------------------------------------------


def default_workers() -> int:
    return max(1, min(3, (os.cpu_count() or 2) // 2))


def _capture_worker(step_path: str, material: str, allowances: dict | None = None,
                    fixture_standard: dict | None = None, extrusions=()) -> dict:
    """Runs in a child process: analyse one file and capture it, with the
    parent's stock allowances and fixturing standard (a new process starts
    on the shipped ones). `extrusions`, profiles as parts.csv writes them,
    are placed on the part too, for the faces it keeps as extruded."""
    from .geometry import fixture, pipeline

    results = pipeline.compute_analysis(
        step_path, options={**ANALYSIS_OPTIONS, "stock_allowances": allowances})
    stock = auto_stock(results)
    standard = fixture.set_standard(fixture_standard)
    removal, _why = cycle_time.auto_removal_type({**results, "stock": stock})
    if fixture.applies(stock, removal, standard):
        plan = fixture.plan_for_results(results, stock, standard, grow_stock=True)
        if plan is not None:
            stock = fixture.grown_stock(plan)
            results["fixture"] = fixture.plan_for_results(results, stock, standard)
    snap = capture(results, stock, material)
    for text in extrusions or ():
        prof = find_profile(text)
        if prof is None or faces_for(snap, prof) is not None:
            continue
        rec = _faces_record(_placed(results, prof), results)
        if rec is not None:
            snap["extrusion_faces"].append(rec)
    return {"snapshot": snap, "stock": stock_fields(stock)}


def _kill(pool: cf.ProcessPoolExecutor) -> None:
    procs = list(getattr(pool, "_processes", {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass


def capture_files(paths, material: str = "", workers: int | None = None,
                  progress=None, cancelled=None, extrusions: dict | None = None) -> dict:
    """{path: captured or error string} for each STEP file.

    Runs `workers` files at a time, each in its own process, so a file that
    crashes the CAD kernel takes only itself down: the pool is rebuilt and
    the files that were in flight are retried one at a time.
    """
    paths = [Path(p) for p in paths]
    out: dict = {}
    total, done = len(paths), 0

    def report(p, value):
        nonlocal done
        done += 1
        out[p] = value
        if progress is not None:
            ok = isinstance(value, dict)
            progress(done, total, f"{p.stem}: {'captured' if ok else value}")

    def run(batch, n):
        orphans = []
        if not batch:
            return orphans
        pool = cf.ProcessPoolExecutor(max_workers=max(1, min(n, len(batch))),
                                      mp_context=mp.get_context("spawn"))
        from .geometry import fixture

        allowances = st.allowances()
        standard = fixture.standard().to_dict()
        futs = {pool.submit(_capture_worker, str(p), material, allowances, standard,
                            tuple((extrusions or {}).get(p, ()))): p
                for p in batch}
        pending = set(futs)
        try:
            while pending:
                if cancelled is not None and cancelled():
                    _kill(pool)
                    raise KeyboardInterrupt
                finished, pending = cf.wait(pending, timeout=0.25,
                                            return_when=cf.FIRST_COMPLETED)
                for f in finished:
                    try:
                        report(futs[f], f.result())
                    except cf.process.BrokenProcessPool:
                        orphans.append(futs[f])
                    except Exception as exc:  # noqa: BLE001
                        report(futs[f], f"{type(exc).__name__}: {exc}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return orphans

    todo = []
    for p in paths:
        if p.is_file():
            todo.append(p)
        else:
            report(p, "file not found")
    try:
        # A crash breaks the whole pool, so which file did it is unknown.
        # One at a time, the culprit only takes itself down.
        for p in run(todo, workers or default_workers()):
            for again in run([p], 1):
                report(again, "the CAD kernel crashed reading this file")
    except KeyboardInterrupt:
        pass
    return out


def add_files(library: Library, paths, material: str = "", finish_uin: float = 63.0,
              operations: int = 1, profile=None, workers=None, progress=None,
              cancelled=None) -> tuple[list[Entry], list[str], dict]:
    """Analyse, capture and add CAD files (STEP, IGES, BREP).
    Returns (added, already in the library, {path: error}). The files
    themselves are not kept. Meshes are refused: the estimate is fitted on
    holes and faces, which a mesh gives only approximately."""
    from .. import cadio

    already, fresh, ids = [], [], {}
    refused = {}
    for p in map(Path, paths):
        if not p.is_file():
            continue
        if cadio.kind_of(p) == cadio.MESH:
            refused[str(p)] = (f"{cadio.format_of(p).name} is a mesh: the tuning library "
                               f"takes exact CAD files (STEP, IGES, BREP).")
            continue
        pid = file_id(p)
        hit = library.find(pid)
        if hit is not None or pid in ids.values():
            already.append(hit.part if hit is not None else p.stem)
            continue
        ids[p] = pid
        fresh.append(p)
    errors = {str(p): "file not found" for p in map(Path, paths) if not p.is_file()}
    errors.update(refused)
    added = []
    for p, value in capture_files(fresh, material, workers, progress, cancelled).items():
        if not isinstance(value, dict):
            errors[str(p)] = value
            continue
        stock_type, stock_size, stock_profile = value["stock"]
        e = Entry(part=p.stem, id=ids[p], material=material, finish_uin=finish_uin,
                  operations=operations, stock_type=stock_type, stock_size=stock_size,
                  stock_profile=stock_profile, source_file=str(p.resolve()))
        snap = value["snapshot"]
        plan = snap.get("fixture")
        if plan:
            # Tabbed: at least the setups its procedure takes (flat is two).
            e.operations = max(int(operations), int(plan.get("operations") or 1))
        e.process, _why = cycle_time.auto_removal_type(
            {"derived": snap["features"], "stock": build_stock(e)}, profile)
        added.append(library.add(e, snap))
    return added, already, errors


# ---------------------------------------------------------------------------
# bringing a library across: other folders, older versions
# ---------------------------------------------------------------------------


def is_outdated(snap: dict | None, entry=None) -> bool:
    """Was this record captured by an older analysis than today's? It still
    estimates, but not as a part captured today would. With its `entry`, a
    part on an extrusion whose faces were not measured in that profile
    counts too."""
    if not snap:
        return False
    if entry is not None and entry.stock_type == "extrusion":
        prof = find_profile(entry.stock_profile)
        if prof is not None and faces_for(snap, prof) is None:
            return True
    if "analysis" in snap:
        version = int(snap.get("analysis") or 0)
        if version == 6:
            return read_as_splines(snap)
        return version < ANALYSIS_VERSION
    feats = snap.get("features") or {}
    return not all(k in feats for k in CURRENT_FEATURES)


def read_as_splines(snap: dict | None) -> bool:
    """Was most of this record's surface read as splines by an analysis
    that did not recognise a spline plane or cylinder (before version 7)?
    Such a file prices its flat faces as ball-nose surfacing and finds no
    holes; captured again, they are read as what they are."""
    if not snap or int(snap.get("analysis") or 0) >= 7:
        return False
    feats = snap.get("features") or {}
    free = float(feats.get("area_freeform_in2") or 0.0)
    total = float(feats.get("surface_area_in2") or 0.0)
    return total > 0 and free >= SPLINE_SHARE * total


@dataclass
class ImportResult:
    added: list = field(default_factory=list)        # part names
    already: list = field(default_factory=list)      # same id already here
    missing: list = field(default_factory=list)      # no captured geometry to bring
    settings: list = field(default_factory=list)     # what came across of shop_tuning.csv
    errors: list = field(default_factory=list)       # rows of its parts.csv not read
    outdated: int = 0                                # brought, from an older analysis

    def text(self) -> str:
        bits = [f"Imported {len(self.added)} part{'s' if len(self.added) != 1 else ''}"]
        if self.already:
            bits.append(f"{len(self.already)} already here")
        if self.missing:
            bits.append(f"{len(self.missing)} without captured geometry left behind")
        if self.errors:
            bits.append(f"{len(self.errors)} unreadable row"
                        f"{'s' if len(self.errors) != 1 else ''}")
        out = ", ".join(bits) + "."
        if self.settings:
            out += " Settings: " + "; ".join(self.settings) + "."
        if self.outdated:
            out += (f" {self.outdated} were captured by an older version: Refresh "
                    f"geometry brings them up to date where their STEP files are still "
                    f"there.")
        return out


def import_library(src, dest: Library) -> ImportResult:
    """Merge the library in folder `src` (or the folder of a parts.csv) into
    `dest`: every part with its inputs, measured time and captured geometry.
    A part already in `dest` (the same file) is left as it is there. Of
    shop_tuning.csv: everything when `dest` has no tuning yet (so the
    estimates carry on where they were), else only the hand-set rows `dest`
    lacks; fitted values belong to the library they were fitted on, so fit
    again after merging."""
    src = Path(src)
    if src.is_file():
        src = src.parent
    other = Library.load(src)
    if not other.csv_path.is_file():
        raise ValueError(f"there is no {LIBRARY_FILE} in {src}")
    if other.folder.resolve() == dest.folder.resolve():
        raise ValueError("that is the library in use")
    res = ImportResult(errors=list(other.errors))
    for e in other.entries:
        snap = other.load_snapshot(e)
        if snap is None:
            res.missing.append(e.part)
            continue
        if dest.find(e.id) is not None:
            res.already.append(e.part)
            continue
        dest.add(Entry(**{f.name: getattr(e, f.name) for f in fields(Entry)}), snap)
        res.added.append(e.part)
        res.outdated += is_outdated(snap, e)
    dest.save()

    their_start, _errs = read_overrides(other.folder, START_FILE)
    our_start, _errs = read_overrides(dest.folder, START_FILE)
    if their_start and not our_start:
        write_overrides(their_start, dest.folder, START_FILE)
        res.settings.append(f"its starting values ({len(their_start)})")
    theirs, _errs = read_overrides(other.folder)
    ours, _errs = read_overrides(dest.folder)
    if theirs and not ours:
        write_overrides(theirs, dest.folder)
        summary = other.folder / SUMMARY_FILE
        if summary.is_file():
            (dest.folder / SUMMARY_FILE).write_text(summary.read_text(encoding="utf-8"),
                                                    encoding="utf-8")
        res.settings.append(f"the tuning in use there ({len(theirs)} values)")
    elif theirs:
        manual = {k: o for k, o in theirs.items() if o.source != "fit" and k not in ours}
        if manual:
            write_overrides({**ours, **manual}, dest.folder)
            res.settings.append("hand-set " + ", ".join(sorted(manual)))
        if any(o.source == "fit" for o in theirs.values()):
            res.settings.append("its fitted values were not taken: fit again on the "
                                "merged library")
    return res


def refresh_entries(library: Library, entries, workers=None, progress=None,
                    cancelled=None) -> tuple[list, dict]:
    """Capture `entries` again with today's analysis, from their STEP files,
    keeping everything entered (inputs, stock, measured time). Returns
    (refreshed part names, {part: why not}). A part whose file is gone, or
    has changed since it was added (it is a different part now), is left as
    it was."""
    todo, skipped = {}, {}
    for e in entries:
        src = Path(e.source_file) if e.source_file else None
        if src is None or not src.is_file():
            skipped[e.part] = "its STEP file is no longer there"
            continue
        try:
            same = file_id(src) == e.id
        except OSError as exc:
            skipped[e.part] = str(exc)
            continue
        if not same:
            skipped[e.part] = "its STEP file has changed since it was added"
            continue
        todo.setdefault(src.resolve(), []).append(e)
    done = []
    profiles = {p: [e.stock_profile for e in group if e.stock_type == "extrusion"]
                for p, group in todo.items()}
    captured = capture_files(list(todo), workers=workers, progress=progress,
                             cancelled=cancelled, extrusions=profiles) if todo else {}
    for path, value in captured.items():
        for e in todo.get(Path(path).resolve(), []):
            if isinstance(value, dict):
                library.save_snapshot(e, value["snapshot"])
                done.append(e.part)
            else:
                skipped[e.part] = str(value)
    for path, group in todo.items():
        for e in group:
            if e.part not in done and e.part not in skipped:
                skipped[e.part] = "stopped"
    return done, skipped


# ---------------------------------------------------------------------------
# turning an entry into an estimate
# ---------------------------------------------------------------------------


@dataclass
class Prepared:
    """Everything an estimate needs that does not depend on the shop settings,
    worked out once per part so the fit only re-runs the arithmetic."""
    entry: Entry
    features: dict
    results: dict
    material: str
    finish_uin: float
    removal: str
    operations: int
    tapped: int | None
    measured: float | None
    tolerance: float | None = None
    spline_read: bool = False   # read_as_splines: captured again, it changes


def prepare(e: Entry, snap: dict, profile=None) -> Prepared:
    """The captured geometry with this entry's inputs applied."""
    stock = build_stock(e)
    if stock.is_extrusion:
        faces = faces_for(snap, stock.profile)
        if faces is not None:
            stock = replace(stock, face_planar_in2=faces[0], face_curved_in2=faces[1])
    feats = dict(snap["features"])
    feats.update(st.stock_features(stock, float(feats.get("volume_in3") or 0.0)))
    density = materials.density_lb_per_in3(e.material) if e.material else None
    if density is not None:
        feats["material_density_lb_in3"] = float(density)
    else:
        feats.pop("material_density_lb_in3", None)
    results = {"holes": _holes(snap), "turning": _turning(snap), "stock": stock,
               "derived": feats}
    from .geometry import fixture

    plan = snap.get("fixture")
    if plan is not None and fixture.matches_stock(plan, stock):
        # Tabbed as captured. A stock changed since in the library has no
        # layout to go by, so it is estimated without tabs.
        results["fixture"] = plan
    removal = e.process
    if removal == "auto":
        removal, _why = cycle_time.auto_removal_type(results, profile)
    return Prepared(entry=e, features=feats, results=results, material=e.material,
                    finish_uin=float(e.finish_uin), removal=removal,
                    operations=int(e.operations), tapped=e.tapped_holes,
                    measured=e.measured_min, tolerance=e.tolerance_in,
                    spline_read=read_as_splines(snap))


def estimate(p: Prepared, table, profile):
    return cycle_time.estimate_cycle_time(
        p.features, p.results, table, material=p.material, finish_uin=p.finish_uin,
        removal_type=p.removal, profile=profile, operations=p.operations,
        tapped_override=p.tapped, tolerance_in=p.tolerance)


def problems(e: Entry, table=None) -> list[str]:
    """What stops this entry being fitted, apart from its captured geometry."""
    out = []
    if not e.material:
        out.append("no material")
    elif table is not None and table.get(e.material, "mill", "unit_power") is None:
        out.append(f"no rates for {e.material}")
    if not e.measured_min or e.measured_min <= 0:
        out.append("no measured time")
    try:
        build_stock(e)
    except ValueError as exc:
        out.append(str(exc))
    return out


# ---------------------------------------------------------------------------
# the shop overrides (shop_tuning.csv)
# ---------------------------------------------------------------------------

OVERRIDE_COLUMNS = ["key", "value", "source", "notes"]
# The first row of shop_tuning.csv: "#format,<n>". Format 2 files may carry
# calibrate_freeform, a separate ball-nose finishing factor since folded
# back into calibrate_finishing (see read_overrides).
#: Settings no longer used: dropped on reading, with a note if set by hand.
RETIRED_KEYS = {
    "calibrate_freeform": "ball-nose finishing now follows calibrate_finishing "
                          "(Finishing ×), one factor for all finishing",
}
FORMAT_KEY = "#format"
OVERRIDES_FORMAT = 2


@dataclass
class Override:
    key: str
    value: float
    source: str = "manual"
    notes: str = ""


def read_overrides(folder: Path | None = None,
                   name: str = TUNING_FILE) -> tuple[dict[str, Override], list[str]]:
    """({key: Override}, problems). A missing file is no overrides."""
    path = (Path(folder) if folder is not None else tuning_dir()) / name
    out: dict[str, Override] = {}
    errors: list[str] = []
    if not path.is_file():
        return out, errors
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        for line, row in enumerate(csv.DictReader(fh), start=2):
            key = (row.get("key") or "").strip()
            if not key or key.startswith("#"):       # FORMAT_KEY among them
                continue
            try:
                value = float((row.get("value") or "").strip())
            except ValueError:
                errors.append(f"{name} line {line}: {key} is not a number")
                continue
            source = (row.get("source") or "").strip().lower() or "manual"
            out[key] = Override(key, value, source, (row.get("notes") or "").strip())
    for key, why in RETIRED_KEYS.items():
        old = out.pop(key, None)
        if old is not None and old.source != "fit":
            errors.append(f"{name}: {key} = {old.value:g}, set by hand, is no longer "
                          f"used: {why}. Set that instead if you need it.")
    return out, errors


def write_overrides(overrides: dict[str, Override], folder: Path | None = None,
                    name: str = TUNING_FILE) -> Path:
    folder = Path(folder) if folder is not None else tuning_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    tmp = path.with_suffix(".tmp")
    rows = sorted(overrides.values(), key=lambda o: (o.source == "fit", o.key))
    with tmp.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=OVERRIDE_COLUMNS)
        w.writeheader()
        w.writerow({"key": FORMAT_KEY, "value": OVERRIDES_FORMAT, "source": "",
                    "notes": "file layout version; leave this row in"})
        for o in rows:
            w.writerow({"key": o.key, "value": f"{o.value:.6g}", "source": o.source,
                        "notes": o.notes})
    os.replace(tmp, path)
    return path


@dataclass
class TuningState:
    """What the window says about the tuning in use."""
    folder: Path
    fitted: dict = field(default_factory=dict)     # key -> value from the fit
    manual: dict = field(default_factory=dict)     # key -> value set by hand
    start: dict = field(default_factory=dict)      # key -> starting value (START_FILE)
    summary: dict | None = None                    # last_fit.json
    errors: list = field(default_factory=list)

    @property
    def active(self) -> bool:
        return bool(self.fitted or self.manual or self.start)

    def describe(self) -> str:
        """One line, or "" for none."""
        if not self.active:
            return ""
        bits = []
        if self.fitted:
            s = self.summary or {}
            n, when = s.get("parts"), s.get("date", "")
            err = s.get("median_error_pct")
            what = f"tuned to {n} part{'s' if n != 1 else ''}" if n else "tuned"
            if when:
                what += f" on {when}"
            if err is not None:
                what += f", typical error {err:.0f}%"
            bits.append(what)
        if self.manual:
            bits.append(f"{len(self.manual)} setting{'s' if len(self.manual) != 1 else ''} "
                        f"set by hand")
        if self.start:
            bits.append(f"{len(self.start)} starting value{'s' if len(self.start) != 1 else ''}"
                        f" in place of the shipped ones")
        return "Shop tuning: " + "; ".join(bits) + "."


def load_tuned_profile(folder: Path | None = None, base_path=None):
    """(ShopProfile, TuningState): the shipped profile with this shop's
    overrides laid over it. A broken override is reported, not fatal: the
    shipped profile still loads."""
    folder = Path(folder) if folder is not None else tuning_dir()
    state = TuningState(folder=folder)
    overrides, state.errors = read_overrides(folder)
    start, start_errors = read_overrides(folder, START_FILE)
    state.errors += start_errors
    for o in overrides.values():
        (state.fitted if o.source == "fit" else state.manual)[o.key] = o.value
    state.start = {k: o.value for k, o in start.items()}
    try:
        profile = shop.load_profile(base_path, overrides={
            **state.start, **{k: o.value for k, o in overrides.items()}})
    except ValueError as exc:
        state.errors.append(f"{TUNING_FILE} or {START_FILE}: {exc} -- using the shipped "
                            f"values")
        state.fitted, state.manual, state.start = {}, {}, {}
        profile = shop.load_profile(base_path)
    summary = folder / SUMMARY_FILE
    if state.fitted and summary.is_file():
        try:
            state.summary = json.loads(summary.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state.summary = None
    return profile, state


def fit_baseline(folder: Path | None = None, base_path=None):
    """The profile a fit starts from: shipped values, this shop's starting
    values over them (START_FILE) and the hand-set rows over those, without
    any earlier fit. Fitting from here every time makes re-fitting give the
    same answer, rather than compounding on the last one. The fits hold
    each setting near its value here."""
    overrides, _errors = read_overrides(folder)
    start, _errors = read_overrides(folder, START_FILE)
    manual = {k: o.value for k, o in overrides.items() if o.source != "fit"}
    return shop.load_profile(base_path, overrides={
        **{k: o.value for k, o in start.items()}, **manual})


def make_start(folder: Path | None = None) -> int:
    """Make the saved fit this shop's starting values: its fitted rows move
    from TUNING_FILE to START_FILE (over any starting values already there),
    so estimates do not change, but from now on the fits hold each setting
    near this shop's own value rather than the shipped one. Hand-set rows
    stay as they are. Returns how many values moved."""
    folder = Path(folder) if folder is not None else tuning_dir()
    overrides, _errors = read_overrides(folder)
    fitted = {k: o for k, o in overrides.items() if o.source == "fit"}
    if not fitted:
        return 0
    start, _errors = read_overrides(folder, START_FILE)
    day = date.today().isoformat()
    for k, o in fitted.items():
        start[k] = Override(k, o.value, "start", f"starting value from the fit saved {day}"
                            + (f" ({o.notes})" if o.notes else ""))
    write_overrides(start, folder, START_FILE)
    clear_fit(folder)
    return len(fitted)


def read_start_file(path) -> dict[str, Override]:
    """The starting values in a file someone made: shop_start.csv's layout
    (key,value[,source,notes]). Every key must be a shop_profile setting and
    every value one it accepts; raises ValueError naming what is wrong."""
    path = Path(path)
    rows, errors = read_overrides(path.parent, path.name)
    if errors:
        raise ValueError("; ".join(errors))
    if not rows:
        raise ValueError(f"{path.name} holds no settings (key,value rows)")
    shipped = shop.load_profile()
    unknown = sorted(k for k in rows if k not in shipped.values
                     and not k.startswith("machinability_"))
    if unknown:
        raise ValueError(f"not shop_profile settings: {', '.join(unknown)}")
    shop.load_profile(overrides={k: o.value for k, o in rows.items()})   # range checks
    return {k: Override(k, o.value, "start", o.notes) for k, o in rows.items()}


def load_start(path, folder: Path | None = None, drop_hand_set: bool = True) -> dict:
    """Make the starting values in `path` this shop's (read_start_file),
    replacing any there were. The saved fit is cleared: it was fitted from
    the old starting values. With `drop_hand_set`, a hand-set row for a
    setting the file gives is removed, so the file's value is the one used.
    Returns {"loaded": n, "dropped": [keys of hand-set rows removed]}."""
    folder = Path(folder) if folder is not None else tuning_dir()
    start = read_start_file(path)
    overrides, _errors = read_overrides(folder)
    dropped = sorted(k for k, o in overrides.items()
                     if o.source != "fit" and k in start) if drop_hand_set else []
    keep = {k: o for k, o in overrides.items() if o.source != "fit" and k not in dropped}
    write_overrides(start, folder, START_FILE)
    if keep:
        write_overrides(keep, folder)
    elif (folder / TUNING_FILE).exists():
        (folder / TUNING_FILE).unlink()
    summary = folder / SUMMARY_FILE
    if summary.exists():
        summary.unlink()
    return {"loaded": len(start), "dropped": dropped}


def clear_start(folder: Path | None = None) -> None:
    """Forget this shop's starting values: back to the shipped ones."""
    path = (Path(folder) if folder is not None else tuning_dir()) / START_FILE
    if path.exists():
        path.unlink()


# ---------------------------------------------------------------------------
# the fit
# ---------------------------------------------------------------------------

SIGMA_PART = 0.25            # ln units: ~25% is ordinary scatter for one part
SIGMA_PRIOR = math.log(3.0)  # a setting moving 3x from shipped is one "sigma"
HUBER = 1.5                  # residuals past this many sigma count linearly
BOUND = 10.0                 # no setting moves more than 10x either way

#: How firmly the fits hold each setting near its shipped value: the move
#: (as a ratio) that costs as much as one part being SIGMA_PART off, i.e.
#: one step of the prior. Each setting's cost is its own and always adds
#: (squared distance in ln units), so two settings pulled opposite ways
#: both pay; the squared shape spreads a change over several small moves
#: rather than one setting run to its limit. The priors listed on the
#: settings are at "loose"; the others scale every one of them (additive
#: settings alike). "loose" was the only one before: a 3x move cost what
#: one part 25% off does, and on 40 parts a slight preference in the data
#: ran paired settings to opposite ends of their ranges.
HOLD_LEVELS = {"loose": math.log(3.0), "normal": math.log(1.5), "firm": math.log(1.2)}
DEFAULT_HOLD = "normal"


def hold_scale(hold: str | None = None) -> float:
    """The factor on every multiplier's prior for a hold level."""
    key = (hold or DEFAULT_HOLD).strip().lower()
    if key not in HOLD_LEVELS:
        raise ValueError(f"hold must be one of {', '.join(HOLD_LEVELS)}, not {hold!r}")
    return HOLD_LEVELS[key] / SIGMA_PRIOR


def _hold_vector(knobs, scale: float) -> np.ndarray:
    """`scale` for each knob fitted as a ratio. A hold level is a ratio
    (1.5x...), which says nothing about a setting in its own units that
    starts at 0 (seconds per inch of detail): those keep the width listed
    on them at every level."""
    return np.array([1.0 if kn.additive else scale for kn in _as_knobs(knobs)])

GROUPS = ("Calibration", "Material", "Tolerance", "Roughing", "Finishing", "Holes",
          "Handling and overheads", "Lathe")


@dataclass(frozen=True)
class Knob:
    """A shop-profile setting the fit can move.

    Most settings are fitted as a RATIO of their shipped value (u = ln of
    it), with a prior of `prior` in ln units. An `additive` one starts from
    0 as shipped, so a ratio cannot move it: it is fitted in its own units,
    with `prior` in those units. Fractions (shop.FRACTION_KEYS) cannot pass
    1. `neutral` is the value when the profile does not carry the key (the
    per-material machinability factors). `limits` is the realistic range of
    the setting's own value (seconds, minutes, a multiplier): the fit never
    takes it outside, whatever the parts say."""
    key: str
    label: str
    tip: str
    default: bool = True          # ticked for the standard fit
    group: str = "Calibration"
    additive: bool = False
    neutral: float = 1.0
    prior: float = SIGMA_PRIOR
    limits: tuple[float, float] | None = None

    def baseline(self, base) -> float:
        return float(base.values.get(self.key, self.neutral))

    def usable(self, base) -> bool:
        """index_time_s = 0 means a 3-axis machine, which a ratio cannot move."""
        return self.additive or self.baseline(base) > 0.0

    def bounds(self, base) -> tuple[float, float]:
        """Limits on u."""
        b = self.baseline(base)
        if self.additive:
            lo, hi = -b, 10.0 * self.prior
            if self.limits:
                lo, hi = max(lo, self.limits[0] - b), min(hi, self.limits[1] - b)
            return lo, max(lo, hi)
        lo, hi = -math.log(BOUND), math.log(BOUND)
        if self.key in shop.FRACTION_KEYS and b > 0:
            hi = min(hi, math.log(1.0 / b))
        if self.limits and b > 0:
            # A baseline set outside the range (by hand) stays reachable.
            lo = max(lo, min(math.log(self.limits[0] / b), 0.0))
            hi = min(hi, max(math.log(self.limits[1] / b), 0.0))
        return lo, hi

    def at_limit(self, base, value: float) -> str:
        """'' or which end of its realistic range `value` sits at."""
        if not self.limits:
            return ""
        lo, hi = self.limits
        tol = 0.01 * max(abs(hi), 1e-9)
        if value >= hi - tol and self.baseline(base) < hi - tol:
            return "top"
        if value <= lo + tol and self.baseline(base) > lo + tol:
            return "bottom"
        return ""

    def range_text(self) -> str:
        return f"{self.limits[0]:g} to {self.limits[1]:g}" if self.limits else ""

    def value(self, base, u: float) -> float:
        b = self.baseline(base)
        return max(b + u, 0.0) if self.additive else b * math.exp(u)


def _family_tip(family: str) -> str:
    return (f"Multiplies every cutting term (roughing, finishing, holes, tapping;\n"
            f"milled and turned) on {family.lower()} parts. Above 1: your shop cuts it\n"
            f"slower than the published speeds and feeds. Handling, tool changes\n"
            f"and hand work are not scaled. Only {family.lower()} parts can move it.")


KNOBS = (
    # --- the standard set ------------------------------------------------
    Knob("calibrate_roughing", "Roughing time ×",
         "Multiplies every roughing term, milled and turned.\n"
         "Above 1: your roughing takes longer than the published rates allow.",
         limits=(0.33, 3.0)),
    Knob("calibrate_finishing", "Finishing ×",
         "Multiplies every finishing pass: flat faces (floors and walls)\n"
         "with the 0.500\" end mill, ball-nose finishing of curved and\n"
         "freeform faces, fillets and rounds, the spring pass, and the\n"
         "turned finish pass.",
         limits=(0.33, 3.0)),
    Knob("calibrate_holes", "Hole and tapping time ×",
         "Multiplies drilling and tapping, cycle overheads included.",
         limits=(0.33, 3.0)),
    Knob("calibrate_turning", "Turned cutting ×",
         "Multiplies every cutting term of a turned part: turning, live-tool\n"
         "work, holes, grooves, part-off. Only lathe parts can move it, so\n"
         "the lathe's own speed does not drag the milled roughing with it.",
         limits=(0.33, 3.0)),
    # Handling is not ticked by default: it is time you can time at the
    # machine, and fitted it takes up whatever else a shop's parts miss
    # (see shipped_findings). Time it, set it by hand; the fit holds it.
    Knob("tool_change_s", "Tool change (s)",
         "Seconds per tool change, chip to chip. Repeats per operation.\n"
         "Better timed and set by hand than fitted.",
         False, group="Handling and overheads", limits=(3.0, 30.0)),
    Knob("load_unload_base_min", "Load / unload, mill (min)",
         "Minutes to load and unload a part, per operation, before the\n"
         "allowance for its weight: blowing out the chips included.\n"
         "Set by hand only (In use column): no fit moves it.", False,
         group="Handling and overheads", limits=(0.2, 6.0)),
    Knob("lathe_load_unload_min", "Load / unload, lathe (min)",
         "Minutes per lathe operation to load and unload, blowing out the\n"
         "chips included. Set by hand only (In use column): no fit\n"
         "moves it.", False, group="Lathe", limits=(0.15, 6.0)),
    Knob("calibrate_overall", "Whole estimate ×",
         "Multiplies the door-to-door total, handling included. A blanket\n"
         "correction: it takes up a miss before the setting for the time that\n"
         "is really off can, so it hides where the error is. Deep tune never\n"
         "fits it. Tick it only for an offset no other setting explains.", False,
         limits=(0.67, 1.5)),
    # --- material ----------------------------------------------------------
    *(Knob(cycle_time.machinability_family_key(f), f"Machinability, {f} ×",
           _family_tip(f), False, "Material", limits=(0.33, 3.0))
      for f in cycle_time.MACHINABILITY_FAMILIES),
    # --- tolerance ---------------------------------------------------------
    Knob("tolerance_factor_002in", "Tolerance ±0.002 in ×",
         "Multiplies finishing, the spring pass and holes on parts whose\n"
         "tightest tolerance is 0.002 in or tighter (to 0.0011). Needs the\n"
         "tolerance filled in on the parts.", False, "Tolerance", limits=(0.8, 3.0)),
    Knob("tolerance_factor_001in", "Tolerance ±0.001 in ×",
         "As above, for 0.001 in or tighter (to 0.0006).", False, "Tolerance", limits=(0.8, 3.0)),
    Knob("tolerance_factor_0005in", "Tolerance ±0.0005 in ×",
         "As above, for 0.0005 in or tighter.", False, "Tolerance", limits=(0.8, 4.0)),
    # --- roughing ------------------------------------------------------------
    Knob("rough_pocket_duty", "Pocket roughing efficiency",
         "Share of pocket-roughing time the tool is fully engaged. Separates\n"
         "pocketed parts from open ones: Roughing time × moves both alike.",
         False, "Roughing", limits=(0.2, 1.0)),
    Knob("rest_rough_rate_fraction", "Rest-roughing rate",
         "Rate of the smaller rest-roughing tool against the main rougher.",
         False, "Roughing", limits=(0.1, 1.0)),
    Knob("fixture_channel_mrr_fraction", "Tab channel rate",
         "Rate of the slot round a tabbed part against open roughing. Only\n"
         "tabbed parts can move it.", False, "Roughing", limits=(0.1, 1.0)),
    # --- finishing -----------------------------------------------------------
    Knob("semi_finish_stepover_fraction", "Semi-finish stepover",
         "Semi-finish stepover as a share of the tool. Higher = faster.",
         False, "Finishing", limits=(0.1, 0.9)),
    Knob("long_reach_rate_fraction", "Long-reach finishing rate",
         "Finishing rate of a long-reach end mill (faces deeper than 3\n"
         "diameters, from the tool-access check) against the standard one.",
         False, "Finishing", limits=(0.15, 1.0)),
    Knob("thin_wall_feed_derate", "Thin-wall feed",
         "Feed over thin walls as a share of normal. Higher = faster.",
         False, "Finishing", limits=(0.15, 1.0)),
    Knob("spring_pass_fraction", "Spring pass cost",
         "A spring pass as a share of a full finish pass (32 µin and finer).",
         False, "Finishing", limits=(0.2, 1.0)),
    Knob("detail_edge_s_per_in", "Detail, per inch of sharp edge (s)",
         "Seconds per inch of sharp (non-tangent) edge, holes left out: the\n"
         "pass each small face takes along its length, which area-based\n"
         "finishing misses. 0 as shipped; fitted in seconds. Parts captured\n"
         "before this version need Refresh geometry to move it.",
         False, "Finishing", additive=True, neutral=0.0, prior=1.0, limits=(0.0, 3.0)),
    Knob("detail_face_s", "Detail, per face region (s)",
         "Seconds per face region (faces joined across tangent edges count\n"
         "once), for the move in and out each takes. 0 as shipped; fitted in\n"
         "seconds. Needs parts captured by this version.",
         False, "Finishing", additive=True, neutral=0.0, prior=5.0, limits=(0.0, 15.0)),
    Knob("finish_ra_factor_63uin", "63 µin finish ×",
         "Extra cost of a 63 µin finish on flat-tool surfaces, against 125.",
         False, "Finishing",
         limits=(1.0, 3.0)),
    Knob("finish_ra_factor_32uin", "32 µin finish ×",
         "Extra cost of a 32 µin finish on flat-tool surfaces, against 125.",
         False, "Finishing",
         limits=(1.0, 4.0)),
    Knob("finish_ra_factor_16uin", "16 µin finish ×",
         "Extra cost of a 16 µin finish on flat-tool surfaces, against 125.",
         False, "Finishing",
         limits=(1.0, 6.0)),
    # --- holes -----------------------------------------------------------------
    Knob("hole_position_s", "Per-hole positioning (s)",
         "Seconds to move to each hole. Separates many-hole parts from\n"
         "deep-hole ones: Hole and tapping time × moves both alike.", False, "Holes",
         limits=(0.5, 8.0)),
    Knob("tap_overhead_s", "Per tapped hole (s)",
         "Seconds of cycle overhead per tapped hole, on top of the thread.",
         False, "Holes",
         limits=(1.0, 15.0)),
    # --- handling and overheads -------------------------------------------------
    Knob("part_overhead_min", "Per-part overhead (min)",
         "Fixed minutes per part at the machine beyond load/unload: in-process\n"
         "inspection, marking, paperwork. 0 as shipped. A blanket setting: it\n"
         "pads every part alike, so it hides which kind of time is off. Deep\n"
         "tune never fits it; better set by hand from a stopwatch.",
         False, "Handling and overheads", additive=True, neutral=0.0, prior=2.0,
         limits=(0.0, 5.0)),
    Knob("between_operations_min", "Between operations, mill (min)",
         "Milled parts: minutes between one operation and the next, beyond\n"
         "load/unload: turning the part over, blowing out the chips,\n"
         "re-clamping, re-indicating. Once per operation after the first.\n"
         "0 as shipped. Set it by hand from your own practice: the deep\n"
         "tune never fits it, since it would stand in for any time that\n"
         "comes with more operations.",
         False, "Handling and overheads", additive=True, neutral=0.0, prior=2.0,
         limits=(0.0, 15.0)),
    Knob("thin_part_op_min", "Thin part, per operation (min)",
         "Milled parts with thin walls or floors: extra minutes per\n"
         "operation for the care they take (soft jaws or a vacuum plate,\n"
         "light step-downs, chatter). Scaled by how thin: none at a median\n"
         "wall of 0.25 in and thicker, the full figure as the walls go to\n"
         "nothing. 0 as shipped; fitted in minutes. Needs the wall\n"
         "thickness, which every captured part has.",
         True, "Handling and overheads", additive=True, neutral=0.0, prior=10.0,
         limits=(0.0, 40.0)),
    Knob("load_unload_per_lb_min", "Load / unload per lb (min)",
         "Minutes added per pound of stock. Separates heavy parts from light.",
         False, "Handling and overheads",
         limits=(0.01, 0.4)),
    Knob("rapid_fraction", "Rapids and approach",
         "Rapids, approach and retract as a share of cut time.",
         False, "Handling and overheads",
         limits=(0.05, 0.4)),
    Knob("deburr_rate_ipm", "Hand deburr rate (in/min)",
         "Inches of edge broken per minute at the machine. Higher = faster.",
         False, "Handling and overheads",
         limits=(4.0, 60.0)),
    Knob("index_time_s", "5-axis index (s)",
         "Seconds per rotary index between tool orientations.",
         False, "Handling and overheads",
         limits=(2.0, 30.0)),
    Knob("tab_breakoff_s", "Tab break-off (s)",
         "Seconds to break out and file one tab. Only tabbed parts can move it.",
         False, "Handling and overheads",
         limits=(10.0, 180.0)),
    Knob("fixture_turn_s", "Turn between sides (s)",
         "Tabbed parts, vertical procedure: turning the blank between sides.",
         False, "Handling and overheads",
         limits=(5.0, 60.0)),
    # --- lathe -------------------------------------------------------------------
    Knob("turn_rough_duty", "Turned roughing efficiency",
         "Share of OD/ID roughing time the insert is cutting. Separates the\n"
         "lathe from the mill: Roughing time × moves both alike.", False, "Lathe",
         limits=(0.3, 1.0)),
    Knob("turret_index_s", "Turret index, lathe (s)",
         "Seconds per lathe tool change.", False, "Lathe", limits=(0.5, 5.0)),
    Knob("c_axis_index_s", "C-axis index (s)",
         "Seconds per C-axis index on the turn-mill.", False, "Lathe",
         limits=(0.5, 10.0)),
)
KNOB_BY_KEY = {k.key: k for k in KNOBS}

#: A material needs this many parts in the library before it gets its own
#: machinability factor on top of its family's.
MIN_PARTS_PER_MATERIAL = 3
#: The per-material factor refines the family's, so it is held closer.
MATERIAL_PRIOR = math.log(1.5)


def material_knob(material: str) -> Knob:
    from partestimator.materials_db import canonical

    name = canonical(material) or material
    return Knob(cycle_time.machinability_material_key(name), f"Machinability, {name} ×",
                f"{name} alone, on top of its family's factor. Only {name} parts\n"
                f"can move it.", False, "Material", prior=MATERIAL_PRIOR,
                limits=(0.5, 2.0))


def material_knobs(parts) -> list[Knob]:
    """A per-material machinability knob for each material with enough parts."""
    from partestimator.materials_db import canonical

    counts: dict[str, int] = {}
    for p in parts:
        name = canonical(p.material) or p.material
        if name:
            counts[name] = counts.get(name, 0) + 1
    return [material_knob(m) for m, c in sorted(counts.items()) if c >= MIN_PARTS_PER_MATERIAL]


def knob_for(key: str) -> Knob:
    """The Knob for any shop-profile key: a listed one, a per-material
    machinability factor, or any other setting fitted as a ratio."""
    if key in KNOB_BY_KEY:
        return KNOB_BY_KEY[key]
    if key.startswith("machinability_material_"):
        return Knob(key, "Machinability, " + key[len("machinability_material_"):]
                    .replace("_", " ") + " ×", "", False, "Material", prior=MATERIAL_PRIOR,
                    limits=(0.5, 2.0))
    return Knob(key, key, "", False, "Other")


@dataclass
class Stats:
    n: int = 0
    median_error_pct: float = 0.0     # median |estimate/measured - 1|
    bias_pct: float = 0.0             # geometric-mean estimate/measured - 1
    within_20_pct: float = 0.0        # share of parts within 20%
    mean_pct: float = 0.0             # average estimate/measured - 1
    std_dev: float = 0.0              # standard deviation of estimate/measured - 1
    log_sd: float = 0.0               # standard deviation of ln(estimate/measured)
    relative_sd: float = 0.0          # std_dev / average estimate/measured


    @classmethod
    def of(cls, ratios) -> "Stats":
        r = np.asarray([x for x in ratios if x and x > 0 and math.isfinite(x)], dtype=float)
        if not len(r):
            return cls()
        e = r - 1.0
        return cls(n=len(r),
                   median_error_pct=float(np.median(np.abs(e)) * 100.0),
                   bias_pct=float((np.exp(np.mean(np.log(r))) - 1.0) * 100.0),
                   within_20_pct=float(np.mean(np.abs(e) <= 0.20) * 100.0),
                   mean_pct=float(np.mean(e) * 100.0),
                   std_dev=float(np.std(e, ddof=1)) if len(r) > 1 else 0.0,
                   log_sd=float(np.std(np.log(r), ddof=1)) if len(r) > 1 else 0.0,
                   relative_sd=(float(np.std(e, ddof=1) / np.mean(r)) if len(r) > 1
                                else 0.0))

    def text(self) -> str:
        if not self.n:
            return "—"
        side = "high" if self.mean_pct > 0 else "low"
        return (f"{abs(self.mean_pct):.0f}% {side} on average, std dev {self.std_dev:.2f} "
                f"({self.relative_sd:.2f} relative), "
                f"typical error {self.median_error_pct:.0f}%, "
                f"{self.within_20_pct:.0f}% of parts within ±20%")


@dataclass
class KnobResult:
    key: str
    label: str
    baseline: float
    fitted: float
    spread: float          # 1-sigma factor, e.g. 1.15 = about ±15% (additive: ± in units)
    pinned: bool           # did the parts decide it (vs. the shipped value)?
    used: float            # mean share of a part's estimate it touches
    additive: bool = False

    def spread_text(self) -> str:
        if self.additive:
            return f"±{self.spread:.2g}"
        return f"{(self.spread - 1) * 100:.0f}%"


@dataclass
class PartResult:
    entry: Entry
    measured: float
    before: float
    after: float
    held_out: float | None = None    # estimate from a fit that did not see it

    @property
    def ratio_before(self) -> float:
        return self.before / self.measured

    @property
    def ratio_after(self) -> float:
        return self.after / self.measured

    @property
    def ratio_held_out(self) -> float | None:
        return self.held_out / self.measured if self.held_out else None


@dataclass
class Finding:
    kind: str              # "suspect", "pattern" or "note"
    text: str
    part: str = ""


@dataclass
class DeepInfo:
    """What the deep tune searched and found (see deep_fit)."""
    selected: list[str]               # keys fitted
    width: float                      # the prior width chosen, x each setting's own
    candidates: list[str]             # labels of the settings the parts could inform
    uninformed: list[str]             # labels of those too few parts touch
    standard: Stats | None            # the standard settings, each part unseen
    log: list[str]
    findings: list[Finding]
    seconds: float = 0.0
    split: "Split | None" = None      # time_split at the starting settings


@dataclass
class Fit:
    knobs: list[KnobResult]
    parts: list[PartResult]
    before: Stats
    after: Stats
    cross_checked: Stats | None
    warnings: list[str]
    when: str = ""
    deep: DeepInfo | None = None
    hold: str = DEFAULT_HOLD

    def values(self) -> dict:
        return {k.key: k.fitted for k in self.knobs}

    def moves(self) -> tuple[float, float, str] | None:
        """How far the fitted set strays from shipped, direction ignored:
        (typical, largest, label of the largest), each as a ratio >= 1 (0.5x
        and 2x are both 2). Typical is the root mean square over every
        fitted multiplier, moved or not. Settings in seconds or minutes
        added are left out: they have no ratio. None when there is none."""
        logs = [(abs(math.log(k.fitted / k.baseline)), k.label) for k in self.knobs
                if not k.additive and k.baseline > 0 and k.fitted > 0]
        if not logs:
            return None
        rms = math.sqrt(sum(x * x for x, _l in logs) / len(logs))
        big, label = max(logs, key=lambda x: x[0])
        return math.exp(rms), math.exp(big), label

    def moves_text(self) -> str:
        m = self.moves()
        if m is None:
            return ""
        typical, largest, label = m
        return (f"settings moved {typical:.2f}x typically, {largest:.2f}x at most "
                f"({label}), held {self.hold}")


def _profile_with(base, values: dict):
    return shop.ShopProfile(values={**base.values, **values}, notes=dict(base.notes))


def usable_knobs(base, keys) -> list[str]:
    """Settings that can be fitted: present and above zero in the profile
    (index_time_s = 0 means a 3-axis machine, which a ratio cannot move),
    or additive."""
    return [k for k in keys if knob_for(k).usable(base)]


def _as_knobs(knobs) -> list[Knob]:
    return [k if isinstance(k, Knob) else knob_for(k) for k in knobs]


def _values(base, knobs, u) -> dict:
    return {k.key: k.value(base, float(x)) for k, x in zip(knobs, u)}


def _estimates(parts, table, base, knobs, u) -> np.ndarray:
    knobs = _as_knobs(knobs)
    prof = _profile_with(base, _values(base, knobs, u))
    return np.array([max(estimate(p, table, prof).door_to_door_minutes, 1e-6)
                     for p in parts])


def _rho(r):
    a = np.abs(r)
    return np.where(a <= HUBER, 0.5 * a * a, HUBER * a - 0.5 * HUBER * HUBER)


def _huber_weights(r):
    a = np.abs(r)
    return np.where(a <= HUBER, 1.0, HUBER / np.maximum(a, 1e-12))


def _residuals(parts, table, base, knobs, u, y) -> np.ndarray:
    return (np.log(_estimates(parts, table, base, knobs, u)) - y) / SIGMA_PART


def _jacobian(parts, table, base, knobs, u, r0, y, bounds) -> np.ndarray:
    n, k = len(parts), len(knobs)
    J = np.empty((n, k))
    for j, kn in enumerate(knobs):
        h = 1e-3 if kn.additive else 1e-4
        du = np.array(u, dtype=float)
        if du[j] + h > bounds[j][1]:
            h = -h
        du[j] += h
        J[:, j] = (_residuals(parts, table, base, knobs, du, y) - r0) / h
    return J


def _solve(parts, table, base, knobs, max_iter: int = 40, cancelled=None,
           scale: float = 1.0, u0=None, ties=None):
    """Levenberg-Marquardt on u (ln of value / baseline, or the value's own
    units for an additive knob), with Huber weights (iteratively
    reweighted), each knob's prior widened by `scale` and the soft
    constraints `ties` (rows T: the cost adds |T u|^2 / 2; see _ties).
    Returns (u, J_part, residual_part)."""
    knobs = _as_knobs(knobs)
    n, k = len(parts), len(knobs)
    T = np.zeros((0, k)) if ties is None else np.asarray(ties, dtype=float)
    TT = T.T @ T
    y = np.log([p.measured for p in parts])
    bounds = [kn.bounds(base) for kn in knobs]
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    sig = np.array([kn.prior for kn in knobs]) * scale

    def cost(u, r):
        return float(np.sum(_rho(r)) + 0.5 * np.sum((u / sig) ** 2)
                     + 0.5 * np.sum((T @ u) ** 2)) if k else float(np.sum(_rho(r)))

    u = np.zeros(k) if u0 is None else np.clip(np.asarray(u0, dtype=float), lo, hi)
    r = _residuals(parts, table, base, knobs, u, y)
    c = cost(u, r)
    lam = 1e-2
    J = _jacobian(parts, table, base, knobs, u, r, y, bounds) if k else np.zeros((n, 0))
    for _ in range(max_iter):
        if k == 0 or (cancelled is not None and cancelled()):
            break
        w = _huber_weights(r)
        A = J.T @ (J * w[:, None]) + np.diag(1.0 / sig ** 2) + TT
        g = J.T @ (w * r) + u / sig ** 2 + TT @ u
        improved = False
        for _try in range(8):
            delta = np.linalg.solve(A + lam * np.diag(np.diag(A)), -g)
            u_new = np.clip(u + delta, lo, hi)
            r_new = _residuals(parts, table, base, knobs, u_new, y)
            c_new = cost(u_new, r_new)
            if c_new < c - 1e-12:
                improved = True
                break
            lam *= 4.0
        if not improved:
            break
        moved = float(np.max(np.abs(u_new - u)))
        u, r, c = u_new, r_new, c_new
        lam = max(lam / 3.0, 1e-7)
        if moved < 1e-5:
            break
        J = _jacobian(parts, table, base, knobs, u, r, y, bounds)
    return u, J, r


def _knob_results(knobs, base, u, J, r, scale: float = 1.0, ties=None) -> list[KnobResult]:
    """Fitted values with their uncertainty from the curvature at the
    answer, scaled by how scattered the parts really are (not just the
    assumed 25%)."""
    n, k = J.shape
    sig = np.array([kn.prior for kn in knobs]) * scale
    w = _huber_weights(r)
    A = J.T @ (J * w[:, None]) + np.diag(1.0 / sig ** 2) if k else np.zeros((0, 0))
    if k and ties is not None and len(ties):
        A = A + np.asarray(ties).T @ np.asarray(ties)
    scatter = float(np.sum(w * r * r) / max(n - min(k, n - 1), 1))
    cov = np.linalg.inv(A) * max(scatter, 1.0) if k else np.zeros((0, 0))
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None)) if k else np.zeros(0)
    used = (np.mean(np.abs(J), axis=0) * SIGMA_PART * sig) if k else np.zeros(0)
    out = []
    for j, kn in enumerate(knobs):
        out.append(KnobResult(
            key=kn.key, label=kn.label, baseline=kn.baseline(base),
            fitted=kn.value(base, u[j]),
            spread=float(sd[j]) if kn.additive else math.exp(sd[j]),
            pinned=bool(sd[j] < 0.5 * sig[j] and used[j] > 0.01),
            used=float(used[j]), additive=kn.additive))
    return out


def fit(parts: list[Prepared], table, base, keys, cross_check: bool = True,
        progress=None, cancelled=None, held=(), hold: str = DEFAULT_HOLD) -> Fit:
    """Fit `keys` (shop-profile settings) to the measured times of `parts`.
    `base` is the profile to start from (see fit_baseline); `held` are keys
    set by hand (see hand_set_keys), which stay as they are."""
    parts = [p for p in parts if p.measured and p.measured > 0]
    if not parts:
        raise ValueError("no parts with a measured time to fit to")
    knobs = [kn for kn in _as_knobs(keys) if kn.usable(base) and kn.key not in held
             and kn.key not in HAND_ONLY_KEYS]
    if progress:
        progress("Fitting…")
    # The same ties as the deep tune: with the material factors ticked
    # beside roughing, finishing and holes x, every material x3 and
    # finishing /3 estimate the same, and both ran to their limits. The most
    # common family (and material, finish and tolerance tier) stays at 1.
    T = _ties(knobs, parts)
    scale = _hold_vector(knobs, hold_scale(hold))
    u, J, r = _solve(parts, table, base, knobs, cancelled=cancelled, ties=T, scale=scale)
    n, k = len(parts), len(knobs)
    results_k = _knob_results(knobs, base, u, J, r, scale=scale, ties=T)

    before = _estimates(parts, table, base, knobs, np.zeros(k))
    after = _estimates(parts, table, base, knobs, u)
    results = [PartResult(p.entry, p.measured, float(b), float(a))
               for p, b, a in zip(parts, before, after)]

    cv = None
    if cross_check and n >= 6 and k:
        folds = n if n <= 12 else 5
        order = np.arange(n)
        for f in range(folds):
            if cancelled is not None and cancelled():
                break
            if progress:
                progress(f"Cross-checking… {f + 1} / {folds}")
            test = order[f::folds]
            train = [parts[i] for i in order if i not in set(test)]
            u_f, _J, _r = _solve(train, table, base, knobs, max_iter=25, cancelled=cancelled,
                                 ties=_ties(knobs, train), scale=scale)
            est = _estimates([parts[i] for i in test], table, base, knobs, u_f)
            for i, e in zip(test, est):
                results[i].held_out = float(e)
        held = [p.held_out / p.measured for p in results if p.held_out]
        cv = Stats.of(held) if len(held) == n else None

    stats_before = Stats.of([p.ratio_before for p in results])
    stats_after = Stats.of([p.ratio_after for p in results])
    warnings = _warnings(results, results_k, stats_before, stats_after, cv)
    warnings += _limit_warnings(knobs, base, results_k)
    for k in results_k:
        if k.key not in BLANKET_KEYS:
            continue
        moved = (abs(k.fitted - k.baseline) > 0.25 if k.additive else
                 abs(math.log(max(k.fitted, 1e-9) / k.baseline)) > math.log(1.1))
        if moved:
            warnings.append(f"{k.label} moved to {k.fitted:.2f}: a blanket correction that "
                            f"hides which kind of time is off. Untick it (or use Deep tune, "
                            f"which leaves it out) to see the miss land on the setting it "
                            f"belongs to.")
    return Fit(knobs=results_k, parts=results, before=stats_before, after=stats_after,
               cross_checked=cv, warnings=warnings,
               when=datetime.now().isoformat(timespec="seconds"), hold=hold or DEFAULT_HOLD)


def _warnings(parts, knobs, before, after, cv) -> list[str]:
    out = []
    n = len(parts)
    if n < 10:
        out.append(f"Only {n} part{'s' if n != 1 else ''}: treat this fit as provisional. "
                   f"Aim for 30 or more, spread across your usual work.")
    logs = np.log([p.ratio_after for p in parts])
    mad = float(np.median(np.abs(logs - np.median(logs)))) * 1.4826
    limit = max(math.log(1.6), 3.0 * mad)
    odd = [p for p, x in zip(parts, logs) if abs(x) > limit]
    if odd:
        names = ", ".join(f"{p.entry.part} ({p.ratio_after - 1:+.0%})" for p in odd[:6])
        out.append(f"Still far off after tuning: {names}"
                   f"{' and more' if len(odd) > 6 else ''}. Check their inputs "
                   f"(operations? stock? does the measured time include setup?) or "
                   f"leave them out.")
    loose = [k.label for k in knobs if not k.pinned]
    if loose:
        out.append("Loosely set by these parts (the prior holds them near the shipped "
                   "values; more varied parts will settle them): " + ", ".join(loose) + ".")
    if after.n and after.median_error_pct >= before.median_error_pct - 0.5:
        out.append("The fit barely improves on the shipped values. The misses are part "
                   "to part, not a shop-wide offset: look at the parts furthest off.")
    if cv is not None and cv.median_error_pct > 1.5 * max(after.median_error_pct, 1.0) + 5:
        out.append(f"On parts it has not seen the fit does worse "
                   f"({cv.median_error_pct:.0f}% vs {after.median_error_pct:.0f}%): it is "
                   f"fitting noise. Fit fewer settings or add parts.")
    return out


def _limit_warnings(knobs, base, results) -> list[str]:
    """Settings the fit pushed to the end of their realistic range: the
    parts want time those settings cannot honestly explain."""
    by_key = {kn.key: kn for kn in knobs}
    top, bottom = [], []
    for r in results:
        kn = by_key.get(r.key)
        end = kn.at_limit(base, r.fitted) if kn else ""
        if end:
            (top if end == "top" else bottom).append(f"{kn.label} ({kn.range_text()})")
    out = []
    if top:
        out.append("At the top of a realistic range: " + ", ".join(top) + ". The parts "
                   "take longer than these settings can account for. Check the measured "
                   "times (per part, batch setup left out?) and the parts furthest off "
                   "before trusting the rest of the fit.")
    if bottom:
        out.append("At the bottom of a realistic range: " + ", ".join(bottom) + ". The "
                   "parts run quicker than these settings allow: check the measured times "
                   "and each part's operations and stock.")
    return out


def hand_set_keys(folder: Path | None = None) -> set[str]:
    """Settings set by hand in shop_tuning.csv. A fit holds them: a value
    timed at the machine is better than one inferred from the parts."""
    overrides, _errors = read_overrides(folder)
    return {k for k, o in overrides.items() if o.source != "fit"}


def set_by_hand(key: str, value: float | None, folder: Path | None = None) -> Path:
    """Set a shop-profile setting by hand in shop_tuning.csv (replacing a
    fitted value for it), or with None take the hand-set value away, back to
    the fitted or shipped one. A fit then holds it (hand_set_keys)."""
    if value is not None and (not math.isfinite(value) or value < 0):
        raise ValueError(f"{value:g} is not a usable value: it must be 0 or more")
    overrides, _errors = read_overrides(folder)
    if value is None:
        if key in overrides and overrides[key].source != "fit":
            del overrides[key]
    else:
        overrides[key] = Override(key, float(value), "manual",
                                  f"set by hand {date.today().isoformat()}")
    return write_overrides(overrides, folder)


# ---------------------------------------------------------------------------
# the deep tune: every setting the parts can inform, each held as firmly as
# parts it has not seen say it should be
# ---------------------------------------------------------------------------
#
# The standard fit moves the settings you tick, each held near its shipped
# value by the same prior. With 30-odd parts and 40 settings that could move,
# ticking more is not simply better: each one fitted freely is one more way
# to chase the noise in a few parts, and the estimate of the NEXT part gets
# worse even as the fitted parts look better. Ticking fewer throws away what
# the parts do say. The deep tune settles it the only honest way: by how
# well each choice estimates parts it was not fitted to.
#
#   1. Every setting your parts could inform is fitted: one that moves the
#      estimate of at least MIN_PARTS_PER_KNOB parts by MIN_EFFECT or more.
#      A setting identical in effect to another (a material whose family has
#      no other material in the library) is dropped.
#   2. What is chosen is how FIRMLY each group of settings (calibration,
#      material, tolerance, roughing, ...) is held to its shipped value: the
#      width of its prior, from 1/8 of the usual to 4x it, or held exactly
#      (off). A tight prior lets a setting move only as far as many parts
#      agree; a loose one lets a few parts move it. Around the current answer
#      the estimate is linearised, and on that linear model leave-one-out
#      cross-validation is exact and costs one small matrix solve (the
#      hat-matrix identity e_-i = e_i / (1 - h_ii)), so every width for every
#      group can be scored, group by group, until none improves.
#   3. The settings are fitted properly at those widths (the full nonlinear
#      estimate), the estimate is linearised again at the new answer, and 2
#      repeats until the widths settle.
#   4. The whole search is then run again with each part left out in turn,
#      and that part estimated by the result: the honest figure for a new
#      part, search and all. The standard settings get the same treatment,
#      so the two can be compared fairly; if the search did not beat them,
#      it says so.
#   5. The unseen errors are examined: parts far outside the rest (a record
#      to check), and errors that follow something about the part (material,
#      tolerance, size, holes...) that the settings do not yet capture.
#
# Tried and not kept, on a synthetic shop with known settings, noise and bad
# records (35 parts fitted, 300 held back, 8 draws): choosing settings one at
# a time (forward/backward stepwise on the same cross-validation) left the
# held-back log std dev at 0.28 against 0.25 for this, because which
# settings it picked swung with the draw; averaging it over resamplings
# (bagging) gained little and biased the estimates 15-20% low. The standard
# fit gave 0.33, fitting exactly the true settings 0.23, and the noise floor
# was 0.20.

MIN_PARTS_PER_KNOB = 3
MIN_EFFECT = 0.05            # a one-sigma move changes the part's estimate by 5%
#: Prior widths tried, x each knob's own at the hold level. None wider than
#: the standard fit's: 2x and 4x were tried too, and on a shop's 40 parts
#: the deep tune chose 4x, next to no hold at all, and lost to the standard
#: settings on parts it had not seen.
WIDTHS = (0.125, 0.25, 0.5, 1.0)
DEEP_ROUNDS = 4
MIN_DEEP_PARTS = 8


class Cancelled(RuntimeError):
    pass


def candidate_knobs(parts, base, held=()) -> list[Knob]:
    """Everything the deep tune may move, for these parts. Not the blanket
    settings (BLANKET_KEYS): a multiplier on the whole estimate, or minutes
    added to every part, would take up the miss before the settings for the
    time that is really off could (roughing, holes, a material...), and the
    deep tune is there to find those."""
    seen, out = set(held) | set(BLANKET_KEYS) | set(HAND_ONLY_KEYS), []
    for kn in list(KNOBS) + material_knobs(parts):
        if kn.key not in seen and kn.usable(base):
            seen.add(kn.key)
            out.append(kn)
    return out


def _informed(J, knobs) -> np.ndarray:
    """Which knobs move enough parts' estimates to be fitted from them, with
    any whose effect duplicates an earlier knob's removed."""
    sig = np.array([kn.prior for kn in knobs])
    effect = np.abs(J) * SIGMA_PART * sig[None, :]
    ok = (effect >= MIN_EFFECT).sum(axis=0) >= MIN_PARTS_PER_KNOB
    norms = np.linalg.norm(J, axis=0)
    kept: list[int] = []
    for j in range(J.shape[1]):
        if not ok[j]:
            continue
        for i in kept:
            cos = abs(float(J[:, i] @ J[:, j])) / max(norms[i] * norms[j], 1e-300)
            if cos > 0.999:
                ok[j] = False
                break
        if ok[j]:
            kept.append(j)
    return ok


def _loo_linear(J, z, w, sig, S, T=None) -> float:
    """Mean Huber loss of the leave-one-out residuals of the linearised fit
    on the knobs in S, each with prior sig[j] (exact for the linear model)."""
    if not S:
        return float(np.mean(_rho(-z)))
    idx = sorted(S)
    Js = J[:, idx]
    A = Js.T @ (Js * w[:, None]) + np.diag(1.0 / sig[idx] ** 2)
    if T is not None and len(T):
        A = A + T[:, idx].T @ T[:, idx]
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return float("inf")
    u = Ainv @ (Js.T @ (w * z))
    r = Js @ u - z
    h = w * np.einsum("ij,jk,ik->i", Js, Ainv, Js)
    e = r / np.maximum(1.0 - h, 1e-6)
    return float(np.mean(_rho(e)))


#: The whole-estimate factor. The deep tune leaves it out (candidate_knobs).
#: Fitted freely as a regression's intercept, it took up a shop-wide miss
#: before the settings that cause it could: on a synthetic shop whose
#: roughing ran 1.8x, roughing came out 1.2x and the blanket 1.18x, and
#: parts it had not seen were estimated worse than without it. If the
#: standard Fit is given it by hand, it is not shrunk differently from the
#: rest (INTERCEPT_WIDTH applies only should it be a deep candidate).
INTERCEPT_KEY = "calibrate_overall"
INTERCEPT_WIDTH = 4.0
#: Settings that adjust every part alike rather than a kind of time: the
#: deep tune never fits them, and the standard Fit warns when they move.
#: Per-part overhead is the additive twin of the whole-estimate factor:
#: fitted, it pads small parts by minutes no machine spends on them.
BLANKET_KEYS = (INTERCEPT_KEY, "part_overhead_min")
#: Settings a shop sets by hand from its own practice. No fit moves them,
#: standard or deep: the time between operations would take up whatever
#: comes with more operations (tool changes, the cutting split over setups),
#: and load/unload whatever does not grow with the part. Time them.
HAND_ONLY_KEYS = ("between_operations_min", "load_unload_base_min", "lathe_load_unload_min")


#: How firmly the machinability factors are tied to average 1 (ln units).
TIE_SIGMA = 0.05


def _ties(knobs, parts) -> np.ndarray:
    """Soft constraints (rows T, so |T u|^2 / 2 joins the cost) that keep
    the material factors to what tells materials APART.

    A shop that cuts everything slowly could be told so by roughing x, by
    finishing x, or by raising every material's machinability alike. Left
    to the priors the fit spreads the miss over all of them, which says
    nothing about where it is. So the family with the most parts is the
    reference, its factor held at 1, and the other families are measured
    against it; within a family, likewise its most common material. A
    slowdown common to every material then has to go to the setting for
    the kind of time that is slow. (Tying the families to a part-weighted
    average of 1 instead split a slow material: stainless at 2x came out
    1.6x, with roughing raised 1.4x on every material.)"""
    knobs = _as_knobs(knobs)
    K = len(knobs)
    rows = []

    def anchor(cols_by_name: dict[str, int], counts: dict[str, int]) -> None:
        present = [n for n in cols_by_name if counts.get(n, 0)]
        if present:
            main = max(counts, key=lambda n: (counts[n], n))
            if main in cols_by_name:
                row = np.zeros(K)
                row[cols_by_name[main]] = 1.0
                rows.append(row)

    fam_key = {cycle_time.machinability_family_key(f): f
               for f in cycle_time.MACHINABILITY_FAMILIES}
    fam_count: dict[str, int] = {}
    mat_count: dict[str, dict[str, int]] = {}
    for p in parts:
        fam = cycle_time.material_family(p.material) if p.material else ""
        fam_count[fam] = fam_count.get(fam, 0) + 1
        if p.material:
            key = cycle_time.machinability_material_key(p.material)
            per = mat_count.setdefault(fam, {})
            per[key] = per.get(key, 0) + 1
    anchor({fam_key[k.key]: j for j, k in enumerate(knobs) if k.key in fam_key}, fam_count)
    for fam, counts in mat_count.items():
        anchor({k.key: j for j, k in enumerate(knobs) if k.key in counts}, counts)
    # The finish and tolerance tiers likewise: when most parts are 63 µin,
    # the 63 µin factor is just flat-tool finishing again, and the two
    # split whatever finishing is off between them. The most common tier
    # (whether a factor or the 125 µin / loose reference) stays as shipped,
    # and the others say what a finer finish or a tighter tolerance adds.
    for tier_of in (_finish_tier, _tolerance_tier):
        counts: dict[str, int] = {}
        for p in parts:
            key = tier_of(p)
            counts[key] = counts.get(key, 0) + 1
        anchor({k.key: j for j, k in enumerate(knobs) if k.key in counts and k.key}, counts)
    return np.array(rows).reshape(-1, K) / TIE_SIGMA


def _finish_tier(p) -> str:
    """The finish factor a part's estimate turns on: its nearest tier."""
    ra = float(getattr(p, "finish_uin", 0.0) or 0.0)
    if ra <= 0:
        return ""
    tier = min(cycle_time.FINISH_TIERS_UIN, key=lambda t: abs(math.log(t / ra)))
    return f"finish_ra_factor_{int(tier)}uin"


def _tolerance_tier(p) -> str:
    tol = getattr(p, "tolerance", None)
    if not tol or tol <= 0:
        return ""
    for limit, key in cycle_time.TOLERANCE_TIERS:
        if tol <= limit * (1.0 + 1e-6):
            return key
    return ""


def _choose_width(J, z, w, sig, allowed, free, cancelled=None, T=None):
    """(loss, width): the one prior width, x each knob's own, under which
    the linearised fit of the `allowed` knobs best estimates each part left
    out. `free` knobs keep INTERCEPT_WIDTH whatever the width."""
    best = None
    for s in WIDTHS:
        if cancelled is not None and cancelled():
            raise Cancelled("Stopped.")
        eff = sig * np.where(free, INTERCEPT_WIDTH, s)
        loss = _loo_linear(J, z, w, eff, allowed, T)
        if best is None or loss < best[0] - 1e-12:
            best = (loss, s)
    return best


def _deep_select(parts, table, base, knobs, u_init=None, rounds: int = DEEP_ROUNDS,
                 cancelled=None, log=None, hold=1.0):
    """The search (steps 1-3 above) on `parts`. Returns (indices of the
    knobs fitted, the prior width of every knob, u over all knobs, informed
    mask, the width chosen)."""
    K = len(knobs)
    y = np.log([p.measured for p in parts])
    hold = np.broadcast_to(np.asarray(hold, dtype=float), (K,))
    sig = np.array([kn.prior for kn in knobs]) * hold
    free = np.array([kn.key == INTERCEPT_KEY for kn in knobs])
    bounds = [kn.bounds(base) for kn in knobs]
    T = _ties(knobs, parts)
    u = np.zeros(K) if u_init is None else np.array(u_init, dtype=float)
    allowed = None
    width = None
    idx, per_knob = [], np.zeros(K)
    for rnd in range(rounds):
        if cancelled is not None and cancelled():
            raise Cancelled("Stopped.")
        r = _residuals(parts, table, base, knobs, u, y)
        J = _jacobian(parts, table, base, knobs, u, r, y, bounds)
        if allowed is None:
            ok = _informed(J, knobs)
            allowed = [j for j in range(K) if ok[j]]
        prev = width
        # On the linear model a residual is J u - z, so z = J u - r here.
        loss, width = _choose_width(J, J @ u - r, _huber_weights(r), sig, allowed, free,
                                    cancelled, T)
        idx = list(allowed)
        per_knob = np.zeros(K)
        per_knob[idx] = np.where(free[idx], INTERCEPT_WIDTH, width) * hold[idx]
        sub = [knobs[i] for i in idx]
        u_sub, _J, _r = _solve(parts, table, base, sub, max_iter=30, cancelled=cancelled,
                               scale=per_knob[idx], u0=u[idx], ties=T[:, idx])
        u = np.zeros(K)
        u[idx] = u_sub
        if log is not None:
            log.append(f"Round {rnd + 1}: prior width x{width:g}, linearised unseen loss "
                       f"{loss:.3f}")
        if prev == width:
            break
    ok = np.zeros(K, dtype=bool)
    ok[allowed or []] = True
    return idx, per_knob, u, ok, (width or 1.0)


def deep_fit(parts: list[Prepared], table, base, seed_keys=None, nested: bool = True,
             progress=None, cancelled=None, held=(), hold: str = DEFAULT_HOLD) -> Fit:
    """The deep tune (see above). Slow by design: minutes for 30-odd parts.
    `seed_keys` are the standard settings it is compared against (default:
    the ones ticked by default)."""
    t0 = time.perf_counter()
    parts = [p for p in parts if p.measured and p.measured > 0]
    n = len(parts)
    if n < MIN_DEEP_PARTS:
        raise ValueError(f"the deep tune needs at least {MIN_DEEP_PARTS} measured parts "
                         f"(it judges every setting on parts it has not seen); "
                         f"there are {n}")
    seed = set(seed_keys or [k.key for k in KNOBS if k.default])
    knobs = candidate_knobs(parts, base, held)
    K = len(knobs)
    say = progress or (lambda _m: None)

    def stop():
        return cancelled is not None and cancelled()

    log: list[str] = []
    say(f"Searching {K} settings…")
    scale = _hold_vector(knobs, hold_scale(hold))
    idx, per_knob, u, informed, width = _deep_select(parts, table, base, knobs,
                                                     cancelled=cancelled, log=log, hold=scale)
    chosen = [knobs[i] for i in idx]
    y = np.log([p.measured for p in parts])
    r = _residuals(parts, table, base, knobs, u, y)
    bounds = [kn.bounds(base) for kn in chosen]
    J = _jacobian(parts, table, base, chosen, u[idx], r, y, bounds) if idx else np.zeros((n, 0))
    knob_results = _knob_results(chosen, base, u[idx], J, r, per_knob[idx],
                                 _ties(knobs, parts)[:, idx])

    before = _estimates(parts, table, base, knobs, np.zeros(K))
    after = _estimates(parts, table, base, knobs, u)
    results = [PartResult(p.entry, p.measured, float(b), float(a))
               for p, b, a in zip(parts, before, after)]
    measured = np.array([p.measured for p in parts])

    # The standard settings, each part unseen, for comparison.
    std = [kn for kn in _as_knobs(sorted(seed)) if kn.usable(base) and kn.key not in held]
    standard = None
    if std:
        std_held = np.full(n, np.nan)
        std_scale = _hold_vector(std, hold_scale(hold))
        u_std, _J, _r = _solve(parts, table, base, std, cancelled=cancelled, scale=std_scale)
        for i in range(n):
            if stop():
                raise Cancelled("Stopped.")
            say(f"Standard settings on unseen parts… {i + 1} / {n}")
            train = parts[:i] + parts[i + 1:]
            u_i, _J, _r = _solve(train, table, base, std, max_iter=20, cancelled=cancelled,
                                 scale=std_scale, u0=u_std)
            std_held[i] = _estimates([parts[i]], table, base, std, u_i)[0]
        standard = Stats.of(list(std_held / measured))

    cv = None
    if nested:
        for i in range(n):
            if stop():
                raise Cancelled("Stopped.")
            say(f"Repeating the search with each part unseen… {i + 1} / {n}")
            train = parts[:i] + parts[i + 1:]
            _idx, _w, u_i, _ok, _g = _deep_select(train, table, base, knobs, u_init=u,
                                                  rounds=2, cancelled=cancelled, hold=scale)
            results[i].held_out = float(_estimates([parts[i]], table, base, knobs, u_i)[0])
        cv = Stats.of([p.ratio_held_out for p in results])

    say("Looking for patterns in what is left…")
    tuned = _profile_with(base, _values(base, knobs, u))
    findings = diagnose(parts, results, table, tuned, chosen,
                        [knobs[j] for j in range(K) if informed[j]],
                        [knobs[j] for j in range(K) if not informed[j]])
    say("Splitting the measured times by kind…")
    split = time_split(parts, table, base)
    findings = shipped_findings(parts, table, base, split=split) + findings
    if cv is not None and standard is not None and standard.n:
        if cv.log_sd >= standard.log_sd * 0.98:
            findings.insert(0, Finding("note", (
                f"The deep tune did not beat the standard settings on parts it had not "
                f"seen (relative std dev {cv.relative_sd:.2f} against "
                f"{standard.relative_sd:.2f}): these parts do not say enough to move more "
                f"settings. Use the standard Fit, or add parts.")))
        else:
            findings.insert(0, Finding("note", (
                f"On parts it had not seen, the deep tune's relative std dev is "
                f"{cv.relative_sd:.2f}, against {standard.relative_sd:.2f} for the "
                f"standard settings.")))

    stats_before = Stats.of([p.ratio_before for p in results])
    stats_after = Stats.of([p.ratio_after for p in results])
    warnings = _warnings(results, knob_results, stats_before, stats_after, None)
    warnings = [w for w in warnings
                if not w.startswith(("Still far off", "Loosely set"))]
    warnings += _limit_warnings(chosen, base, knob_results)
    info = DeepInfo(selected=[kn.key for kn in chosen], width=width,
                    candidates=[knobs[j].label for j in range(K) if informed[j]],
                    uninformed=[knobs[j].label for j in range(K) if not informed[j]],
                    standard=standard, log=log, findings=findings,
                    seconds=time.perf_counter() - t0, split=split)
    return Fit(knobs=knob_results, parts=results, before=stats_before, after=stats_after,
               cross_checked=cv, warnings=warnings,
               when=datetime.now().isoformat(timespec="seconds"), deep=info,
               hold=hold or DEFAULT_HOLD)


# ---------------------------------------------------------------------------
# diagnosis: what the remaining misses have in common
# ---------------------------------------------------------------------------

SUSPECT_Z = 3.0              # robust z-score of a part's unseen error
SUSPECT_MIN = math.log(1.5)  # ...and at least 50% off
PATTERN_T = 2.5              # how clearly a group or trend stands out
PATTERN_MIN = math.log(1.15) # ...and by at least 15%


def term_shares(est) -> dict[str, float]:
    """Where an estimate's minutes go, by kind, as shares of the total."""
    groups: dict[str, float] = {}

    def add(k, m):
        if m > 0:
            groups[k] = groups.get(k, 0.0) + m

    for t in est.terms:
        name = t.name.lower()
        if t.name in cycle_time.HAND_TERMS:
            add("hand work", t.minutes)
        elif t.name in ("Holes", "Tapping", "ID boring"):
            add("holes", t.minutes)
        elif "index" in name or name.startswith("turn 180"):
            add("indexing", t.minutes)
        elif ("rough" in name or t.name in ("Tab channel", "Facing", "Part-off",
                                             "Live-tool milling", "Grooving")):
            add("roughing", t.minutes)
        else:
            add("finishing", t.minutes)
    add("rapids", est.rapid_minutes)
    add("tool changes", est.tool_change_minutes)
    add("load/unload", est.load_unload_minutes)
    add("between operations", est.between_ops_minutes)
    add("per-part overhead", est.part_overhead_minutes)
    total = sum(groups.values()) or 1.0
    return {k: v / total for k, v in sorted(groups.items(), key=lambda kv: -kv[1])}


def _tolerance_group(t) -> str:
    if t is None or t <= 0:
        return "not entered"
    for limit, text in ((0.0005, "±0.0005 in or tighter"), (0.001, "±0.001 in"),
                        (0.002, "±0.002 in")):
        if t <= limit * (1 + 1e-6):
            return text
    return "looser than ±0.002 in"


def _attributes(p: Prepared, est):
    """({attribute: group}, {quantity: value}) describing one part."""
    f = p.features
    family = cycle_time.material_family(p.material) or "other"
    areas = cycle_time.finishing_areas(f, p.results)
    total_area = areas.planar + areas.curved + areas.freeform + areas.hole_walls
    contoured = (areas.curved + areas.freeform) / total_area if total_area > 0 else 0.0
    from partestimator.materials_db import canonical

    cats = {
        "Material family": family,
        "Material": canonical(p.material) or p.material,
        "Process": p.removal,
        "Operations": str(p.operations) if p.operations < 3 else "3 or more",
        "Finish": ("32 µin or finer" if p.finish_uin <= 32 else
                   "63 µin" if p.finish_uin <= 63 else "125 µin or rougher"),
        "Tolerance": _tolerance_group(p.tolerance),
        "Stock": p.entry.stock_type or "plate",
        "Fixturing": "tabbed" if p.results.get("fixture") is not None else "vise",
        "Tapped holes": ("tapped" if any(t.name == "Tapping" and t.minutes > 0
                                         for t in est.terms) else "none tapped"),
        "Surface": "contoured" if contoured >= 0.15 else "mostly flat",
    }
    stock_vol = float(f.get("stock_volume_in3") or 0.0)
    nums = {
        "stock size": stock_vol,
        "material removed": max(stock_vol - float(f.get("volume_in3") or 0.0), 0.0),
        "hole count": float(f.get("hole_count") or 0.0),
        "finished area": total_area,
        "edge length": float(f.get("convex_edge_length_in") or 0.0),
        **({"thin area": float(f["thin_area_fraction"])}
           if f.get("thin_area_fraction") is not None else {}),
        **({"sharp edge length": float(f.get("detail_edge_length_in") or 0.0),
            "face regions": float(f.get("detail_region_count") or 0)}
           if "detail_region_count" in f else {}),
        "estimated time": est.door_to_door_minutes,
    }
    return cats, nums


#: What could absorb a pattern in each attribute: knob keys, in order.
def _remedies(attr: str, group: str, part_material: str = "") -> list[str]:
    if attr == "Material family":
        fam = next((f for f in cycle_time.MACHINABILITY_FAMILIES if f.lower() == group.lower()),
                   None)
        return [cycle_time.machinability_family_key(fam)] if fam else []
    if attr == "Material":
        fam = cycle_time.material_family(group)
        out = [cycle_time.machinability_material_key(group)]
        if fam:
            out.append(cycle_time.machinability_family_key(fam))
        return out
    if attr == "Process":
        return (["lathe_load_unload_min", "calibrate_turning", "turn_rough_duty"]
                if group == "lathe" else ["calibrate_roughing", "load_unload_base_min"])
    if attr == "Operations":
        # The time between operations is charged only after the first: a
        # one-op part runs long on its load/unload and tool changes.
        return (["load_unload_base_min", "tool_change_s"] if group == "1" else
                ["between_operations_min", "load_unload_base_min", "tool_change_s"])
    if attr == "Finish":
        return {"32 µin or finer": ["finish_ra_factor_32uin", "finish_ra_factor_16uin",
                                    "spring_pass_fraction"],
                "63 µin": ["finish_ra_factor_63uin"]}.get(group, ["calibrate_finishing"])
    if attr == "Tolerance":
        return {"±0.0005 in or tighter": ["tolerance_factor_0005in"],
                "±0.001 in": ["tolerance_factor_001in"],
                "±0.002 in": ["tolerance_factor_002in"]}.get(group, [])
    if attr == "Fixturing":
        return ["tab_breakoff_s", "fixture_channel_mrr_fraction", "fixture_turn_s"]
    if attr == "Tapped holes":
        return ["tap_overhead_s", "calibrate_holes"]
    if attr == "Surface":
        return ["calibrate_finishing"]
    if attr == "Stock":
        return []
    return {
        "stock size": ["load_unload_per_lb_min", "calibrate_roughing"],
        "material removed": ["calibrate_roughing", "rough_pocket_duty"],
        "hole count": ["hole_position_s", "calibrate_holes"],
        "finished area": ["calibrate_finishing"],
        "edge length": ["deburr_rate_ipm", "detail_edge_s_per_in"],
        "thin area": ["thin_part_op_min"],
        "sharp edge length": ["detail_edge_s_per_in", "detail_face_s"],
        "face regions": ["detail_face_s", "detail_edge_s_per_in"],
        "estimated time": ["part_overhead_min", "load_unload_base_min"],
    }.get(attr, [])


def _remedy_text(keys, chosen, informed, uninformed) -> str:
    chosen_k = {k.key for k in chosen}
    informed_k = {k.key for k in informed}
    uninformed_k = {k.key for k in uninformed}
    label = lambda key: knob_for(key).label  # noqa: E731
    for key in keys:
        if key in chosen_k:
            return (f"{label(key)} is fitted and it remains: these parts disagree with "
                    f"each other here, so check their inputs.")
    for key in keys:
        if key in informed_k:
            return (f"{label(key)} was tried and did not help parts it had not seen: "
                    f"more parts like these would settle it.")
    for key in keys:
        if key in uninformed_k or key.startswith("machinability_material_"):
            return f"Too few parts touch {label(key)} to fit it: add more parts like these."
    if keys:
        return f"Look at {label(keys[0])}."
    return "Nothing in the estimate models this yet."


def _welch(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    va = np.var(a, ddof=1) / len(a) if len(a) > 1 else 0.0
    vb = np.var(b, ddof=1) / len(b) if len(b) > 1 else 0.0
    se = math.sqrt(va + vb)
    return float((np.mean(a) - np.mean(b)) / se) if se > 0 else 0.0


def _spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _pct(log_ratio: float) -> str:
    return f"{math.exp(log_ratio) - 1:+.0%}"


def diagnose(parts, results, table, profile, chosen=(), informed=(), uninformed=()) -> list:
    """Findings on the unseen errors (held_out, else the fitted ones).

    Patterns are looked for first, over every part: a whole material that
    runs long is a pattern, not a handful of bad records. A part is then a
    record to check only if it is far off even against the other parts of
    its pattern."""
    out: list[Finding] = []
    n = len(parts)
    ratios = [(r.ratio_held_out or r.ratio_after) for r in results]
    e = np.log(np.asarray(ratios, dtype=float))
    ests = [estimate(p, table, profile) for p in parts]
    attrs = [_attributes(p, est) for p, est in zip(parts, ests)]

    # --- patterns ----------------------------------------------------------------
    patterns = []                    # (|t|, text)
    shift = np.zeros(n)              # each part's share of the strongest group pattern
    strength = np.zeros(n)
    if n >= 6:
        for attr in attrs[0][0]:
            groups: dict[str, list[int]] = {}
            for i, (cats, _nums) in enumerate(attrs):
                groups.setdefault(cats[attr], []).append(i)
            if len(groups) < 2:
                continue
            for g, members in groups.items():
                others = [i for i in range(n) if i not in members]
                if len(members) < 3 or len(others) < 3:
                    continue
                t = _welch(e[members], e[others])
                m_in, m_out = float(np.median(e[members])), float(np.median(e[others]))
                if abs(t) >= PATTERN_T and abs(m_in - m_out) >= PATTERN_MIN:
                    side = "high" if m_in > m_out else "low"
                    text = (f"{attr} {g}: these {len(members)} parts come out "
                            f"{_pct(m_in)} (median), against {_pct(m_out)} for the rest "
                            f"(estimate {side}). "
                            + _remedy_text(_remedies(attr, g), chosen, informed, uninformed))
                    patterns.append((abs(t), text))
                    for i in members:
                        if abs(t) > strength[i]:
                            strength[i], shift[i] = abs(t), m_in - m_out
        # A quantity older captures lack is judged on the parts that have it.
        names = list(dict.fromkeys(a for _c, nums in attrs for a in nums))
        for attr in names:
            x = np.array([nums.get(attr, np.nan) for _c, nums in attrs], dtype=float)
            have = np.isfinite(x)
            m = int(have.sum())
            if m < 6 or np.ptp(x[have]) <= 0:
                continue
            x, ev = x[have], e[have]
            rho = _spearman(x, ev)
            t = rho * math.sqrt((m - 2) / max(1.0 - rho * rho, 1e-9))
            order = np.argsort(x)
            third = max(m // 3, 2)
            lo = float(np.median(ev[order[:third]]))
            hi = float(np.median(ev[order[-third:]]))
            if abs(t) >= PATTERN_T and abs(hi - lo) >= PATTERN_MIN:
                text = (f"The error follows {attr}: the smallest third come out {_pct(lo)}, "
                        f"the largest third {_pct(hi)} (medians; rank correlation "
                        f"{rho:+.2f}). "
                        + _remedy_text(_remedies(attr, ""), chosen, informed, uninformed))
                patterns.append((abs(t), text))

    # --- records to check ----------------------------------------------------
    adj = e - shift
    med = float(np.median(adj))
    mad = max(float(np.median(np.abs(adj - med))) * 1.4826, 0.02)
    z = (adj - med) / mad
    suspects = [i for i in range(n)
                if abs(z[i]) >= SUSPECT_Z and abs(adj[i] - med) >= SUSPECT_MIN]
    for i in sorted(suspects, key=lambda i: -abs(z[i])):
        p, est = parts[i], ests[i]
        shares = term_shares(est)
        top = ", ".join(f"{k} {v:.0%}" for k, v in list(shares.items())[:3])
        if adj[i] > med:
            why = ("The estimate is far ABOVE the measured time. Is the measured time per "
                   "part, not per lot? Fewer operations, a smaller stock or a looser finish "
                   "than entered?")
        else:
            why = ("The estimate is far BELOW the measured time. Does the measured time "
                   "include setup, first-article inspection or rework? Is there work the "
                   "estimate does not model (EDM, grinding, hand fitting, a 4th axis)? A "
                   "harder material or tighter tolerance than entered?")
        shown = results[i].held_out or results[i].after
        out.append(Finding("suspect", (
            f"{p.entry.part}: {ratios[i] - 1:+.0%} on a part the fit had not seen "
            f"(measured {p.measured:,.1f} min, estimated {shown:,.1f}); "
            f"{abs(z[i]):.1f}x the usual scatter. Its estimate is {top}. {why}"),
            part=p.entry.part))
    if suspects and n - len(suspects) >= 3:
        rest = [ratios[i] for i in range(n) if i not in suspects]
        everything, cleaner = Stats.of(ratios), Stats.of(rest)
        out.append(Finding("note", (
            f"Without the {len(suspects)} part{'s' if len(suspects) != 1 else ''} flagged "
            f"above, the relative std dev on unseen parts would be "
            f"{cleaner.relative_sd:.2f} instead of {everything.relative_sd:.2f}. If their "
            f"records are wrong, fix or untick them and tune again.")))

    for _t, text in sorted(patterns, key=lambda x: -x[0]):
        out.append(Finding("pattern", text))
    if not patterns:
        out.append(Finding("note", (
            "No pattern stands out in what is left: the remaining scatter does not follow "
            "material, process, operations, finish, tolerance, stock, fixturing, holes, "
            "surface, size or time. It is part to part -- in the measured times as much as "
            "in the estimate. Better records (the same clock rules for every part) are now "
            "the way to lower it.")))
    return out


#: How far the measured times' spread may differ from the estimates' before
#: it is reported (the slope of ln measured on ln estimate, 1 when they agree).
RANGE_SLOPE_TOL = 0.15
#: ...over parts whose estimates span at least this much (ratio)...
RANGE_MIN_SPAN = 3.0
#: ...and judged on at least this many parts.
RANGE_MIN_PARTS = 8


def range_slope(estimated, measured) -> tuple[float, float, float] | None:
    """(slope, lower, upper) of ln measured against ln estimated: the
    Theil-Sen slope (the median of the slopes between every two parts, so a
    bad record or two does not swing it) and a rough 90% interval. None when
    the estimates span too little to tell."""
    x = np.log(np.asarray(estimated, dtype=float))
    y = np.log(np.asarray(measured, dtype=float))
    n = len(x)
    if n < RANGE_MIN_PARTS or np.ptp(x) < math.log(RANGE_MIN_SPAN):
        return None
    i, j = np.triu_indices(n, 1)
    dx = x[j] - x[i]
    keep = np.abs(dx) > 0.05 * np.ptp(x)
    s = np.sort((y[j] - y[i])[keep] / dx[keep])
    m = len(s)
    if m < 3:
        return None
    # The distribution-free interval for a Theil-Sen slope (Sen, 1968).
    half = 1.645 * math.sqrt(n * (n - 1) * (2 * n + 5) / 18.0) / 2.0
    lo = s[max(int(math.floor((m - 1) / 2.0 - half)), 0)]
    hi = s[min(int(math.ceil((m - 1) / 2.0 + half)), m - 1)]
    return float(np.median(s)), float(lo), float(hi)


@dataclass
class SplitTerm:
    """One kind of time in time_split: what the shipped settings charge for it,
    and what the measured times say, with a 90% range from resampling."""
    label: str
    unit: str          # "x" (a multiplier on the shipped minutes), "min" or "s" (per count)
    shipped: float
    fitted: float
    low: float
    high: float
    parts: int         # parts the term is charged on


@dataclass
class Split:
    terms: list
    n: int
    sd_shipped: float  # relative std dev of the shipped estimates (ratio to measured)
    sd_split: float    # ...and of the split, both after scaling out the mean miss
    held: list | None = None   # the terms refit with the tool change as it is now


SPLIT_TOOL_TERM = "Per tool, mill"


SPLIT_RESAMPLES = 200
SPLIT_MIN_PARTS = 3


def _split_columns(parts, table, base):
    """(columns [(label, unit, shipped, x)], y, w): each part's door-to-door
    time as a sum of kinds of time, each a quantity from the shipped estimate
    (minutes of a kind of cutting, or a count of operations, tools, face
    regions) times a figure to find. What no figure covers (the weight
    allowance, the lathe's turret) stays as shipped, in `known`."""
    cols: dict[str, list] = {}
    meta: dict[str, tuple] = {}

    def put(i, label, unit, shipped, q):
        meta.setdefault(label, (unit, shipped))
        cols.setdefault(label, [0.0] * len(parts))[i] += q

    known = np.zeros(len(parts))
    measured = np.array([p.measured for p in parts], dtype=float)
    load_mill = base.values.get("load_unload_base_min", cycle_time.MIN_LOAD_UNLOAD_MIN)
    load_lathe = base.values.get("lathe_load_unload_min", 0.35)
    tool_s = base.values.get("tool_change_s", cycle_time.TOOL_CHANGE_S)
    face_s = base.values.get("detail_face_s", 0.0)
    have_regions = all("detail_region_count" in p.features for p in parts
                       if p.removal != "lathe")
    for i, p in enumerate(parts):
        est = estimate(p, table, base)
        ops = max(int(est.operations or 1), 1)
        hand = est.deburr_minutes
        if p.removal == "lathe":
            cut = est.cut_minutes + est.rapid_minutes
            put(i, "Turned cutting and rapids", "x", 1.0, cut)
            put(i, "Per operation, lathe", "min", load_lathe, ops)
            put(i, "Hand deburr", "x", 1.0, hand)
            known[i] = est.door_to_door_minutes - cut - hand - load_lathe * ops
            continue
        holes = sum(t.minutes for t in est.terms if t.name in ("Holes", "Tapping"))
        detail = sum(t.minutes for t in est.terms if t.name == cycle_time.DETAIL_TERM)
        regions = float(p.features.get("detail_region_count") or 0) if have_regions else 0.0
        if regions and face_s > 0:
            detail = min(detail, regions * face_s / 60.0)
        else:
            detail = 0.0
        cut = est.cut_minutes + est.rapid_minutes - holes - detail
        tool_min = est.tool_change_minutes
        put(i, "Milled cutting and rapids", "x", 1.0, cut)
        put(i, "Holes and tapping", "x", 1.0, holes)
        put(i, "Hand deburr", "x", 1.0, hand)
        put(i, "Per operation, mill", "min", load_mill, ops)
        thin_min = base.values.get("thin_part_op_min", 0.0)
        if est.thinness > 0:
            put(i, "Thin part, per operation", "min", thin_min, est.thinness * ops)
        put(i, "Per tool, mill", "s", tool_s, est.tool_count * ops / 60.0)
        if have_regions:
            put(i, "Per face region, mill", "s", face_s, regions / 60.0)
        known[i] = (est.door_to_door_minutes - cut - holes - detail - hand
                    - load_mill * ops - tool_min - est.thin_part_minutes)
    out = []
    for label, x in cols.items():
        x = np.array(x)
        if int((x > 0).sum()) >= SPLIT_MIN_PARTS:
            unit, shipped = meta[label]
            out.append((label, unit, shipped, x))
    return out, measured - known, 1.0 / measured


def _nnls_subsets(X, y, w):
    """Weighted least squares with every coefficient >= 0, exactly: the best
    of the unconstrained fits on each subset of columns that comes out
    non-negative. Few columns, so every subset is tried. Two Huber
    reweightings keep a bad record from setting the answer."""
    k = X.shape[1]
    ww = w.copy()
    best = np.zeros(k)
    for _rnd in range(3):
        sw = np.sqrt(ww)
        Xs, ys = X * sw[:, None], y * sw
        best_sse, best = float(ys @ ys), np.zeros(k)
        for mask in range(1, 1 << k):
            idx = [j for j in range(k) if mask >> j & 1]
            c, *_ = np.linalg.lstsq(Xs[:, idx], ys, rcond=None)
            if np.any(c < -1e-12):
                continue
            r = Xs[:, idx] @ c - ys
            sse = float(r @ r)
            if sse < best_sse - 1e-12:
                best_sse = sse
                best = np.zeros(k)
                best[idx] = np.maximum(c, 0.0)
        rel = np.abs((X @ best - y) * w)
        scale = max(float(np.median(rel)) * 1.4826, 0.05)
        ww = w * w * np.minimum(1.0, HUBER * scale / np.maximum(rel, 1e-12))
    return best


def time_split(parts, table, base, resamples: int = SPLIT_RESAMPLES,
               seed: int = 0) -> Split | None:
    """Where the measured door-to-door time goes, by kind, in the shop's own
    units: x the shipped minutes for the cutting, minutes per operation,
    seconds per tool and per face region. Fitted straight to the measured
    times, each figure only kept from going negative: no prior, no range.

    The fits move settings that stand in for a kind of time, under priors
    and realistic ranges, so a kind of time no setting models is spread
    over the ones nearest it. This says, before anything is moved, which
    kind of time the measured times need more of -- and, from the spread
    over resampled parts, which ones they cannot tell apart."""
    parts = [p for p in parts if p.measured and p.measured > 0]
    if len(parts) < RANGE_MIN_PARTS:
        return None
    cols, y, w = _split_columns(parts, table, base)
    if not cols:
        return None
    X = np.column_stack([c[3] for c in cols])
    n = len(parts)

    def solve(X, y):
        """(terms, coef) for these columns, with ranges from resampling."""
        coef = _nnls_subsets(X, y, w)
        rng = np.random.default_rng(seed)
        boots = []
        for _b in range(resamples):
            i = rng.integers(0, n, n)
            boots.append(_nnls_subsets(X[i], y[i], w[i]))
        boots = np.array(boots).reshape(-1, X.shape[1])
        lo = np.percentile(boots, 5, axis=0) if len(boots) else coef
        hi = np.percentile(boots, 95, axis=0) if len(boots) else coef
        return coef, lo, hi

    def as_terms(cs, coef, lo, hi):
        # A count in seconds is carried as count / 60, so every figure comes
        # out in its own unit and minutes add up.
        return [SplitTerm(label, unit, shipped, float(c), float(a), float(b),
                          int((x > 0).sum()))
                for (label, unit, shipped, x), c, a, b in zip(cs, coef, lo, hi)]

    coef, lo, hi = solve(X, y)
    terms = as_terms(cols, coef, lo, hi)
    shipped_pred = X @ np.array([c[2] for c in cols])
    known = np.array([p.measured for p in parts]) - y

    # Time per tool and time per operation both come with each operation,
    # so few libraries can tell them apart: the split may put all of it in
    # either. Their sum is well set, so with the tool change held at what
    # the estimates use now, the per-operation figure carries the rest.
    held = None
    tool = next((j for j, c in enumerate(cols) if c[0] == SPLIT_TOOL_TERM), None)
    if tool is not None and X.shape[1] > 1:
        keep = [j for j in range(X.shape[1]) if j != tool]
        c2, l2, h2 = solve(X[:, keep], y - cols[tool][2] * X[:, tool])
        held = as_terms([cols[j] for j in keep], c2, l2, h2)

    def spread(pred):
        r = np.log(np.maximum(pred + known, 1e-9) / (y + known))
        return float(np.std(r - np.mean(r), ddof=1))

    return Split(terms, n, spread(shipped_pred), spread(X @ coef), held)


def _split_finding(split: Split) -> Finding:
    def val(t, v):
        return f"{v:.2f}x" if t.unit == "x" else f"{v:.2g} {t.unit}" if v < 10 else \
            f"{v:.0f} {t.unit}"

    lines = [f"Where your door-to-door time goes, fitted straight to the measured times "
             f"of {split.n} parts, each kind of time on its own, with no shipped value or "
             f"realistic range to hold it (90% range from resampling the parts; a wide "
             f"range means your parts cannot tell that kind of time from the others):"]
    for t in split.terms:
        lines.append(f"  {t.label}: shipped {val(t, t.shipped)}, your parts {val(t, t.fitted)} "
                     f"({val(t, t.low)} to {val(t, t.high)}), on {t.parts} parts")
    lines.append(f"Split this way the estimates scatter {split.sd_split:.2f} (log std dev, "
                 f"the mean miss taken out), against {split.sd_shipped:.2f} as shipped. "
                 f"Compare each figure with what you see at the machine: a per-operation "
                 f"time far above your load and unload is probing, cleaning, measuring or "
                 f"waiting; a per-tool time far above your tool change is approach, entry "
                 f"and retract; a per-face-region time is moves in and out of each feature.")
    if split_settings(split):
        per_op = ", ".join(f"{s.term} {s.value:g} {s.unit}" for s in split_settings(split))
        lines.append(f"Time per tool and time per operation both come with each operation, "
                     f"so your parts may not tell them apart; their sum is what they do "
                     f"pin down. With the tool change held at what the estimates use now "
                     f"(time it chip to chip and set it by hand), the rest comes out at "
                     f"{per_op}. Use split as hand settings... sets that as load/unload, "
                     f"held by every fit.")
    return Finding("pattern", "\n".join(lines))


#: The kinds of time in the split whose figure IS a shop-profile setting, in
#: that setting's own unit: the handling a fit would otherwise stretch other
#: settings to cover. The multipliers on cutting are left to the fits. The
#: tool change is not offered: the parts cannot tell it from the time per
#: operation (see time_split), so it is held as it is and timed by hand.
SPLIT_SETTINGS = {
    "Per operation, mill": "load_unload_base_min",
    "Per operation, lathe": "lathe_load_unload_min",
}


@dataclass
class SplitSetting:
    """A split figure offered as a hand-set value."""
    key: str
    label: str         # the setting's label
    term: str          # the split's kind of time
    unit: str
    current: float     # what the estimates use now
    value: float       # the split's figure, rounded
    low: float
    high: float
    parts: int


def split_settings(split: Split | None) -> list[SplitSetting]:
    """The split's handling figures as values to set by hand, from the fit
    with the tool change held as it is now. A figure of 0 is left out: no
    shop loads a part in no time, so it only means the parts put that time
    somewhere else."""
    if split is None:
        return []
    out = []
    for t in split.held if split.held is not None else split.terms:
        key = SPLIT_SETTINGS.get(t.label)
        if key is None:
            continue
        value = round(t.fitted, 1) if t.unit == "min" else float(round(t.fitted))
        if value <= 0:
            continue
        out.append(SplitSetting(key, knob_for(key).label, t.label, t.unit, t.shipped,
                                value, t.low, t.high, t.parts))
    return out


def shipped_findings(parts, table, base, split: Split | None = None) -> list[Finding]:
    """What the shipped settings miss, BEFORE any setting is moved.

    The patterns the deep tune reports are what is left after it: by then
    the fitted settings have absorbed what they could, a missing kind of time
    included, so its shape is gone. Judged at the shipped settings, the
    misses still show what they follow. Above all, whether the measured
    times span less (or more) than the estimates: if small parts run long
    and big ones short, no single kind of machining time is off -- something
    that does not grow with the part is missing, or the big parts' cutting
    is slower in the estimate than on the machine. Nothing models that, so a
    fit takes it up by pushing handling (load/unload, tool changes, deburr,
    hole cycles) up for the small parts and roughing faster for the big
    ones, often to the ends of their ranges."""
    parts = [p for p in parts if p.measured and p.measured > 0]
    if not parts:
        return []
    before = [estimate(p, table, base).door_to_door_minutes for p in parts]
    out: list[Finding] = []
    for p in parts:
        if p.spline_read:
            out.append(Finding("suspect", (
                f"{p.entry.part}: its STEP file was exported with every face as a spline, "
                f"and this record was captured before such faces were read as the planes "
                f"and cylinders they are. Its flat faces are priced as ball-nose surfacing "
                f"and its holes are not found. Select it and press Refresh geometry (it "
                f"needs the STEP file), or untick it."), part=p.entry.part))
    fit = range_slope(before, [p.measured for p in parts])
    if fit is not None:
        b, lo, hi = fit
        span = max(before) / min(before)
        if hi < 1.0 - RANGE_SLOPE_TOL or (b < 1.0 - RANGE_SLOPE_TOL and hi < 1.0):
            out.append(Finding("pattern", (
                f"At the shipped settings, your measured times span less than the estimates "
                f"do: across parts whose estimates differ {span:.0f}x, the measured times "
                f"differ about {span ** b:.0f}x (slope {b:.2f}, 90% range {lo:.2f} to "
                f"{hi:.2f}; 1 when they agree). Small parts run longer than estimated and "
                f"large ones shorter. That is not one kind of machining time being off. "
                f"Time that does not grow with the part is longer than the estimate has "
                f"it: handling set too short, or time the estimate does not model at all "
                f"(probing, measuring, clearing chips, the door, the program start). Or "
                f"large parts are cut faster than the estimate's 0.625 in rougher allows. "
                f"A fit takes either up by stretching load/unload, tool changes, deburr "
                f"and hole cycles for the small parts and speeding roughing up for the "
                f"large ones. If those come out at the ends of their ranges, this is why: "
                f"time them with a stopwatch and set them by hand (they are then held), "
                f"and what is left is the time the model is missing.")))
        elif lo > 1.0 + RANGE_SLOPE_TOL or (b > 1.0 + RANGE_SLOPE_TOL and lo > 1.0):
            out.append(Finding("pattern", (
                f"At the shipped settings, your measured times span more than the estimates "
                f"do: across parts whose estimates differ {span:.0f}x, the measured times "
                f"differ about {span ** b:.0f}x (slope {b:.2f}, 90% range {lo:.2f} to "
                f"{hi:.2f}; 1 when they agree). Large parts run longer than estimated and "
                f"small ones shorter: the cutting time (roughing above all) grows faster "
                f"on your machines than in the estimate, or the handling settings are "
                f"set too long.")))
    if split is None:
        split = time_split(parts, table, base)
    if split is not None:
        out.append(_split_finding(split))
    # Size itself is reported above: the same trend seen again in stock size,
    # material removed or finished area would only point at a single setting.
    sizes = ("estimated time",) + (("stock size", "material removed", "finished area",
                                    "edge length") if fit is not None and any(
                                        "span" in f.text for f in out) else ())
    results = [PartResult(p.entry, p.measured, b, b) for p, b in zip(parts, before)]
    for f in diagnose(parts, results, table, base):
        if f.kind == "pattern" and not any(f.text.startswith(f"The error follows {s}:")
                                           for s in sizes):
            out.append(Finding("pattern", "At the shipped settings: " + f.text))
    return out


def save_fit(result: Fit, folder: Path | None = None) -> Path:
    """Write the fitted values into shop_tuning.csv (replacing any earlier
    fit, keeping hand-set rows) and the summary beside it."""
    folder = Path(folder) if folder is not None else tuning_dir()
    overrides, _errors = read_overrides(folder)
    keep = {k: o for k, o in overrides.items() if o.source != "fit"}
    n = len(result.parts)
    day = result.when[:10] or date.today().isoformat()
    for k in result.knobs:
        if k.key in keep:       # a hand-set row wins; it was the fit's baseline
            continue
        keep[k.key] = Override(k.key, k.fitted, "fit",
                               f"fitted {day} to {n} parts; from {k.baseline:.4g}")
    path = write_overrides(keep, folder)
    summary = {
        "date": day, "parts": n,
        "median_error_pct": round(result.after.median_error_pct, 1),
        "median_error_before_pct": round(result.before.median_error_pct, 1),
        "cross_checked_error_pct": (round(result.cross_checked.median_error_pct, 1)
                                    if result.cross_checked else None),
        "std_dev": round(result.after.std_dev, 3),
        "cross_checked_std_dev": (round(result.cross_checked.std_dev, 3)
                                  if result.cross_checked else None),
        "values": {k.key: k.fitted for k in result.knobs},
        "tool_version": __version__,
    }
    if result.deep is not None:
        summary["deep"] = {"width": result.deep.width,
                           "selected": result.deep.selected,
                           "standard_std_dev": (round(result.deep.standard.std_dev, 3)
                                                if result.deep.standard else None)}
    (folder / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path


def clear_fit(folder: Path | None = None) -> None:
    """Back to the shipped values: drop the fitted rows, keep hand-set ones."""
    folder = Path(folder) if folder is not None else tuning_dir()
    overrides, _errors = read_overrides(folder)
    keep = {k: o for k, o in overrides.items() if o.source != "fit"}
    path = folder / TUNING_FILE
    if keep:
        write_overrides(keep, folder)
    elif path.exists():
        path.unlink()
    summary = folder / SUMMARY_FILE
    if summary.exists():
        summary.unlink()


# ---------------------------------------------------------------------------
# the whole round trip, for the command line
# ---------------------------------------------------------------------------


def prepare_library(library: Library, table, base, entries=None):
    """([Prepared], {id(entry): problem}) for the included entries that are
    captured and complete."""
    ready, skipped = [], {}
    for e in (entries if entries is not None else library.entries):
        if not e.include:
            continue
        issues = problems(e, table)
        if issues:
            skipped[id(e)] = ", ".join(issues)
            continue
        snap = library.load_snapshot(e)
        if snap is None:
            skipped[id(e)] = "captured geometry missing"
            continue
        try:
            ready.append(prepare(e, snap, base))
        except Exception as exc:  # noqa: BLE001 -- one bad row must not stop the fit
            skipped[id(e)] = f"{type(exc).__name__}: {exc}"
    return ready, skipped


def format_report(result: Fit) -> str:
    deep = result.deep
    head = "Deep tune" if deep else "Fitted to"
    lines = [f"{head} {len(result.parts)} part(s)"
             + (f", {deep.seconds:,.0f} s." if deep else "."), ""]
    lines.append(f"  Shipped values: {result.before.text()}")
    lines.append(f"  Tuned values:   {result.after.text()}")
    if result.cross_checked:
        what = ("the whole search repeated with each part left out"
                if deep else "parts the fit did not see")
        lines.append(f"  Unseen ({what}): {result.cross_checked.text()}")
    if deep and deep.standard and deep.standard.n:
        lines.append(f"  Standard settings, unseen: {deep.standard.text()}")
    if result.moves_text():
        lines.append(f"  Away from shipped: {result.moves_text()}")
    lines += ["", f"  {'setting':<34s} {'shipped':>10s} {'tuned':>10s}  {'± (1 sigma)':>12s}"]
    for k in result.knobs:
        note = "" if k.pinned or deep else "   (loosely set)"
        lines.append(f"  {k.label[:34]:<34s} {k.baseline:10.4g} {k.fitted:10.4g}  "
                     f"{k.spread_text():>12s}{note}")
    if deep:
        lines += ["", f"  Prior width chosen: x{deep.width:g} each setting's own "
                      f"(how far the parts may pull a setting from shipped).",
                  f"  Settings these parts could inform ({len(deep.candidates)}): "
                  + ", ".join(deep.candidates)]
        if deep.uninformed:
            lines.append(f"  Too few parts touch ({len(deep.uninformed)}): "
                         + ", ".join(deep.uninformed))
        lines += [f"  {s}" for s in deep.log]
    held = any(p.held_out for p in result.parts)
    lines += ["", f"  {'part':<28s} {'measured':>9s} {'shipped':>9s} {'tuned':>9s} {'error':>7s}"
              + (f" {'unseen':>7s}" if held else "")]
    for p in sorted(result.parts, key=lambda p: -abs(math.log(p.ratio_held_out
                                                              or p.ratio_after))):
        unseen = f" {p.ratio_held_out - 1:+7.0%}" if p.held_out else ""
        lines.append(f"  {p.entry.part[:28]:<28s} {p.measured:9.2f} {p.before:9.2f} "
                     f"{p.after:9.2f} {p.ratio_after - 1:+7.0%}{unseen}")
    if deep and deep.findings:
        lines.append("")
        marks = {"suspect": "? ", "pattern": "~ ", "note": "- "}
        lines += [f"  {marks.get(f.kind, '- ')}{f.text}" for f in deep.findings]
    if result.warnings:
        lines.append("")
        lines += [f"  ! {w}" for w in result.warnings]
    return "\n".join(lines)


def run_cli(args) -> int:
    """`part-estimator tune ...`"""
    from .geometry import rates

    folder = Path(args.dir) if getattr(args, "dir", None) else tuning_dir()
    lib = Library.load(folder)
    for err in lib.errors:
        print(f"warning: {LIBRARY_FILE} {err}", file=sys.stderr)

    if getattr(args, "import_from", None):
        try:
            res = import_library(args.import_from, lib)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(res.text())
        print(f"Library: {lib.folder}")
        return 0

    if getattr(args, "refresh", False):
        old = []
        for e in lib.entries:
            if is_outdated(lib.load_snapshot(e), e):
                old.append(e)
        if not old:
            print("Every part was captured by today's analysis; nothing to refresh.")
            return 0
        print(f"Capturing {len(old)} part(s) again from their STEP files…")
        done, skipped = refresh_entries(lib, old, workers=args.workers,
                                        progress=lambda d, n, m: print(f"  [{d}/{n}] {m}"))
        for name, why in skipped.items():
            print(f"  not refreshed: {name}: {why}")
        print(f"{len(done)} part(s) brought up to date.")
        return 0

    if args.add:
        from partestimator.__main__ import _expand

        if args.material and materials.density_lb_per_in3(args.material) is None:
            print(f"warning: {args.material!r} is not a material the tool knows", file=sys.stderr)
        paths = _expand(args.add)
        print(f"Capturing {len(paths)} file(s), {args.workers or default_workers()} at a time…")
        t0 = time.perf_counter()
        added, already, errors = add_files(
            lib, paths, material=args.material or "", finish_uin=args.finish,
            operations=args.operations, profile=fit_baseline(folder), workers=args.workers,
            progress=lambda d, n, m: print(f"  [{d}/{n}] {m}"))
        lib.save()
        for name in already:
            print(f"  already in the library: {name}")
        for path, err in errors.items():
            print(f"error: {path}: {err}", file=sys.stderr)
        print(f"\n{len(added)} part(s) added to {lib.csv_path} in "
              f"{time.perf_counter() - t0:.0f} s. The STEP files were not copied.\n"
              f"Fill in measured_min (and anything else that differs), then run "
              f"`tune` again.")
        return 1 if errors else 0

    if not lib.entries:
        lib.ensure()
        print(f"The library is empty: {lib.csv_path}\n"
              f"Add parts with `tune --add part.step ...` or from the Shop tuning window.")
        return 1

    table = rates.load_rates()
    base = fit_baseline(folder)
    ready, skipped = prepare_library(lib, table, base)
    for e in lib.entries:
        if id(e) in skipped:
            print(f"  skipped {e.part}: {skipped[id(e)]}")
    if not ready:
        print("\nNothing to fit yet.")
        return 1

    keys = args.fit.split(",") if args.fit else [k.key for k in KNOBS if k.default]
    unknown = [k for k in keys if k not in base.values and k not in KNOB_BY_KEY
               and not k.startswith("machinability_material_")]
    if unknown:
        print(f"error: not shop-profile settings: {', '.join(unknown)}", file=sys.stderr)
        return 2
    say = (lambda m: print(m, file=sys.stderr))
    held = hand_set_keys(folder)
    if held:
        print(f"Held as set by hand in {TUNING_FILE}: {', '.join(sorted(held))}",
              file=sys.stderr)
    if getattr(args, "deep", False):
        result = deep_fit(ready, table, base, seed_keys=keys, progress=say, held=held,
                          hold=getattr(args, "hold", None) or DEFAULT_HOLD)
    else:
        result = fit(ready, table, base, keys, progress=say, held=held,
                     hold=getattr(args, "hold", None) or DEFAULT_HOLD)
    print()
    print(format_report(result))
    if args.save:
        path = save_fit(result, folder)
        print(f"\nSaved to {path}. The window uses it the next time it starts.")
    else:
        print("\nNot saved. Run again with --save to use these values.")
    return 0
