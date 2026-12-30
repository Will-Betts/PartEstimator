"""User settings, kept in `settings.json` in the shop folder (shopdir.py).

- the sheet metal thickness cutoff;
- the press brake pairing rules (smt/tooling.py): how close a punch/die
  pair's radius must be to a bend's CAD radius to be picked automatically,
  the die V-opening range and preferred V as multiples of thickness, and
  springback: estimated per bend (smt/springback.py), the shop's measured
  springback by material, or one fixed margin on the die angle;
- the stock allowances: how much the recommended stock adds to the part
  on length, width, plate thickness and bar diameter before rounding up to
  the next 1/4 in (machining/geometry/stock.py);
- the tabbed-fixturing standard for milled plate parts: tab size and
  spacing, the channel-width table, the minimum frame, the vise's grip and
  clearance, and when a blank may stand on edge (machining/geometry/fixture.py);
- how to read a mesh file that carries no units.

Edit them from Settings... in the window, or in the file itself. A value
missing from the file, or out of range, falls back to the shipped default.
`PE_SETTINGS` names another file (the tests point it at one that does not
exist, so a developer's own settings cannot change what they check).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .classify import DEFAULT_CUTOFF_IN


def tool_dir() -> Path:
    """The PartEstimator folder (the one holding the launcher)."""
    return Path(__file__).resolve().parents[1]


def _default_path() -> Path:
    from .shopdir import shop_path

    return shop_path("settings.json")


SETTINGS_PATH = _default_path()


def settings_path() -> Path:
    """The file in use: PE_SETTINGS when set, else SETTINGS_PATH. Read at
    each call, so setting it after import still counts."""
    return Path(os.environ.get("PE_SETTINGS") or SETTINGS_PATH)


#: Settings field -> stock allowance name (stock.set_allowances).
ALLOWANCE_FIELDS = {
    "stock_length_pad_in": "length_in",
    "stock_width_pad_in": "width_in",
    "stock_thickness_pad_in": "thickness_in",
    "stock_diameter_pad_in": "diameter_in",
}
MAX_PAD_IN = 12.0

#: The allowed values of each text setting (the first is the default).
CHOICES = {
    "mesh_units": ("ask", "mm", "in", "cm", "m"),
    "default_units": ("in", "mm"),
    "radius_from": ("either", "die", "punch"),
}

#: Allowed range of each number in the file; anything else falls back.
RANGES = {
    "sheet_cutoff_in": (0.0, 2.0, False),          # (low, high, low allowed)
    "bend_radius_tol_in": (0.0, 1.0, True),
    "die_vt_min": (1.0, 50.0, True),
    "die_vt_max": (1.0, 50.0, True),
    "die_vt_pref": (1.0, 50.0, True),
    "springback_deg": (0.0, 30.0, True),
    "sharp_tip_t": (0.0, 5.0, True),
    "cut_clearance_t": (0.0, 20.0, True),
    "min_segment_v": (0.0, 20.0, True),
    "press_bed_length_in": (12.0, 1000.0, True),
    "press_housing_gap_in": (12.0, 1000.0, True),
    "press_throat_depth_in": (0.0, 100.0, True),
    "press_open_height_in": (2.0, 100.0, True),
    **{k: (0.0, MAX_PAD_IN, True) for k in ALLOWANCE_FIELDS},
    "tab_height_in": (0.0, 1.0, False),
    "tab_width_in": (0.0, 2.0, False),
    "tab_spacing_in": (0.5, 100.0, True),
    "min_tabs": (1, 50, True),
    "min_frame_in": (0.0, 6.0, True),
    "vise_grip_in": (0.0, 3.0, True),
    "vise_clearance_in": (0.0, 6.0, True),
    "vertical_min_thickness_in": (0.0, 12.0, True),
    "max_stickout_ratio": (0.0, 100.0, False),
    "channel_depth_1_in": (0.0, 12.0, False),
    "channel_width_1_in": (0.0, 2.0, False),
    "channel_depth_2_in": (0.0, 12.0, False),
    "channel_width_2_in": (0.0, 2.0, False),
    "channel_width_3_in": (0.0, 2.0, False),
}


@dataclass
class Settings:
    # Flat, uniform-thickness parts at or under this are sheet metal (inches).
    sheet_cutoff_in: float = DEFAULT_CUTOFF_IN
    # A bend is put on an in-house punch and die automatically only when the
    # pair's radius is within this of the CAD radius (inches). Any pair can
    # still be chosen by hand.
    bend_radius_tol_in: float = 0.030
    # Die V-opening as a multiple of the sheet thickness: the range a die must
    # fall in to be paired with a bend, and the one preferred on a tie.
    die_vt_min: float = 6.0
    die_vt_max: float = 12.0
    die_vt_pref: float = 8.0
    # Springback: estimated for each bend from its material, radius, angle,
    # method and grain (smt/springback.py) when on; the shop's measured
    # springback for a 90° bend, by material name, wins over the estimate;
    # with the estimate off, the die must be `springback_deg` tighter than
    # the bend's included angle.
    springback_auto: bool = True
    springback_measured: dict = field(default_factory=dict)
    springback_deg: float = 2.0
    # Air bending: a punch tip sharper than this many thicknesses creases the
    # bend -- never auto-picked, a caution if chosen.
    sharp_tip_t: float = 0.63
    # Air bending: what the auto-pick lets set the radius: "either", "die"
    # or "punch".
    radius_from: str = "either"
    # Sheet metal checks: keep cuts this many thicknesses plus the radius
    # clear of a bend zone; warn of a bend segment shorter than this many
    # V-openings.
    cut_clearance_t: float = 2.0
    min_segment_v: float = 1.0
    # Write the drawing layers (flange dimensions, setup sketches) into the
    # sheet metal DXF.
    dxf_drawing_layers: bool = True
    # The press brake, for the bend sequence's collision check (inches).
    press_bed_length_in: float = 120.0
    press_housing_gap_in: float = 100.0
    press_throat_depth_in: float = 10.0
    press_open_height_in: float = 15.0
    # Added to the part before rounding up, for the recommended stock (inches).
    # Length and width: work-holding. Thickness (plate over the sheet break)
    # and diameter (round bar): cleanup.
    stock_length_pad_in: float = 1.0
    stock_width_pad_in: float = 1.0
    stock_thickness_pad_in: float = 0.125
    stock_diameter_pad_in: float = 0.125
    # Tabbed fixturing for milled plate parts (geometry/fixture.py).
    fixture_enabled: bool = False
    tab_height_in: float = 0.060
    tab_width_in: float = 0.250
    tab_spacing_in: float = 4.0
    min_tabs: int = 3
    # Channel width by the depth cut from one side: up to depth 1, width 1;
    # up to depth 2, width 2; deeper, width 3.
    channel_depth_1_in: float = 0.50
    channel_width_1_in: float = 0.250
    channel_depth_2_in: float = 1.00
    channel_width_2_in: float = 0.375
    channel_width_3_in: float = 0.500
    min_frame_in: float = 0.250
    vise_grip_in: float = 0.188
    vise_clearance_in: float = 0.375
    vertical_min_thickness_in: float = 0.250
    max_stickout_ratio: float = 10.0
    # How to read a mesh file that carries no units (STL, OBJ, PLY, OFF):
    # "ask" each time, or always one of the units in MESH_UNITS.
    mesh_units: str = "ask"
    # The units both tabs open on, whatever unit the file was drawn in.
    # Each tab can still be switched for the part in hand.
    default_units: str = "in"

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or settings_path()
        s = cls()
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return s
        if not isinstance(data, dict):
            return s
        for f in fields(cls):
            if f.name not in data:
                continue
            raw = data[f.name]
            if f.name == "springback_measured":
                if isinstance(raw, dict):
                    good = {}
                    for k, v in raw.items():
                        try:
                            v = float(v)
                        except (TypeError, ValueError):
                            continue
                        if isinstance(k, str) and k and math.isfinite(v) \
                                and 0.0 <= v <= 30.0:
                            good[k] = v
                    s.springback_measured = good
                continue
            if f.type in (bool, "bool"):
                if isinstance(raw, bool):
                    setattr(s, f.name, raw)
                continue
            if f.type in (str, "str"):
                # Text: one of its choices, or (with none listed) any text.
                if isinstance(raw, str) and raw in CHOICES.get(f.name, (raw,)):
                    setattr(s, f.name, raw)
                continue
            try:
                v = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(v):
                continue
            lo, hi, lo_ok = RANGES.get(f.name, (0.0, MAX_PAD_IN, True))
            if (lo <= v if lo_ok else lo < v) and v <= hi:
                setattr(s, f.name, int(v) if f.type in (int, "int") else v)
        if s.channel_depth_2_in <= s.channel_depth_1_in:
            s.channel_depth_1_in, s.channel_depth_2_in = (cls.channel_depth_1_in,
                                                          cls.channel_depth_2_in)
        if not s.die_vt_min <= s.die_vt_pref <= s.die_vt_max:
            s.die_vt_min, s.die_vt_pref, s.die_vt_max = (
                cls.die_vt_min, cls.die_vt_pref, cls.die_vt_max)
        return s

    def tooling_rules(self) -> dict:
        """The pairing rules, as the sheet metal window takes them (mm)."""
        return {
            "tol_mm": self.bend_radius_tol_in * 25.4,
            "vt_min": self.die_vt_min, "vt_max": self.die_vt_max,
            "vt_pref": self.die_vt_pref, "springback_deg": self.springback_deg,
            "springback_auto": bool(self.springback_auto),
            "springback_measured": dict(self.springback_measured),
            "sharp_tip_t": self.sharp_tip_t,
            "radius_from": self.radius_from,
        }

    def check_rules(self) -> dict:
        """The manufacturability check settings, as the sheet window takes them."""
        return {"cut_clearance_t": self.cut_clearance_t,
                "min_segment_v": self.min_segment_v,
                "dxf_drawing_layers": bool(self.dxf_drawing_layers),
                "press_bed_length": self.press_bed_length_in * 25.4,
                "press_housing_gap": self.press_housing_gap_in * 25.4,
                "press_throat_depth": self.press_throat_depth_in * 25.4,
                "press_open_height": self.press_open_height_in * 25.4}

    def save(self, path: Path | None = None) -> None:
        path = path or settings_path()
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    def stock_allowances(self) -> dict:
        """The stock allowances, as stock.set_allowances takes them."""
        return {name: getattr(self, f) for f, name in ALLOWANCE_FIELDS.items()}

    def fixture(self):
        """The tabbed-fixturing standard, as geometry/fixture.py takes it."""
        from .machining.geometry.fixture import FixtureSettings

        return FixtureSettings(
            enabled=bool(self.fixture_enabled),
            tab_height_in=self.tab_height_in, tab_width_in=self.tab_width_in,
            tab_spacing_in=self.tab_spacing_in, min_tabs=int(self.min_tabs),
            channel_table=((self.channel_depth_1_in, self.channel_width_1_in),
                           (self.channel_depth_2_in, self.channel_width_2_in),
                           (math.inf, self.channel_width_3_in)),
            min_frame_in=self.min_frame_in, vise_grip_in=self.vise_grip_in,
            vise_clearance_in=self.vise_clearance_in,
            vertical_min_thickness_in=self.vertical_min_thickness_in,
            max_stickout_ratio=self.max_stickout_ratio)

    def apply(self) -> None:
        """Use these stock allowances and this fixturing standard in this
        process from now on (the analysis hands them on to its worker
        processes)."""
        from .machining.geometry import fixture, stock

        stock.set_allowances(**self.stock_allowances())
        fixture.set_standard(self.fixture())
