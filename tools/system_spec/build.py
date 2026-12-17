"""Build PartEstimator_System_Spec.pdf, in the tool's folder: the system
specification and executive summary that ships with the tool.

    .\\pe.ps1 py tools\\system_spec\\build.py            (or python tools/system_spec/build.py)

The PDF is a static document, committed and shipped; this script is how it
is kept true. The prose is here; every number that comes from the tool is
computed when the document is built -- the rates from data/machining_rates.csv,
the settings from data/shop_profile.csv, the worked examples by running the
real estimator on the test parts -- so it cannot drift from the code.
Rebuild it after changing either.

Everything is AS SHIPPED, whatever this PC has been set to: the shipped shop
profile (no shop tuning), the shipped stock allowances and fixturing
standard (not settings.json), and the built-in extrusion catalogue (no
custom library).

Rendered by Qt's rich-text engine straight to PDF: no package beyond what
the tool already installs.
"""
from __future__ import annotations

import contextlib
import html
import io
import math
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "PartEstimator_System_Spec.pdf"

MM = 25.4
MATERIAL = "Aluminum 6061-T6"


def esc(s) -> str:
    return html.escape(str(s))


# ---------------------------------------------------------------------------
# the live numbers
# ---------------------------------------------------------------------------

class Live:
    """Everything the document quotes from the tool, computed now."""

    def __init__(self):
        from unittest import mock

        from partestimator import __version__
        from partestimator.machining.geometry import (cycle_time as ct, derived, extrusions,
                                                       fixture, pipeline, rates, shop,
                                                       stock)
        from tests import occparts

        self.version = __version__
        self.ct = ct
        # As shipped: the data files themselves, not this PC's tuning,
        # settings or custom extrusions.
        self.table = rates.load_rates()
        self.profile = shop.load_profile()
        stock.set_allowances()
        fixture.set_standard(None)
        self.rate_rows = len(self.table.rows)
        self.rate_materials = len({r.material for r in self.table.rows})
        self.extrusions = len(extrusions.load_catalog()) + len(extrusions.load_standard())
        self.tests = self._count_tests()

        tmp = Path(tempfile.mkdtemp())
        no_custom = extrusions.CustomLibrary(Path(tmp) / "none.csv")
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(extrusions, "custom_library", return_value=no_custom):
            mill_path = occparts.hole_zoo(tmp)
            lathe_path = occparts.stepped_shaft(tmp)
            self.mill = self._estimate(pipeline, derived, mill_path, "mill")
            self.lathe = self._estimate(pipeline, derived, lathe_path, None)

    @staticmethod
    def _count_tests() -> int:
        import unittest

        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
        return suite.countTestCases()

    def _estimate(self, pipeline, derived, path, removal):
        res = pipeline.compute_analysis(str(path))
        feats = derived.compute_derived_features(res, material=MATERIAL)
        res["derived"] = feats
        if removal is None:
            removal, _why = self.ct.auto_removal_type(res, self.profile)
        est = self.ct.estimate_cycle_time(feats, res, self.table, MATERIAL, 63.0,
                                          removal_type=removal, profile=self.profile)
        return {"res": res, "feats": feats, "est": est, "removal": removal,
                "name": Path(path).stem}

    # -- the rate arithmetic, step by step, as the estimator does it --------
    def mill_rates(self) -> dict:
        ct, t, p = self.ct, self.table, self.profile
        v = lambda op: t.value(MATERIAL, "mill", op)  # noqa: E731
        sfm, ipt, up = v("rough_open_sfm"), v("rough_open_ipt"), v("unit_power")
        rpm_raw = ct.rpm_from_sfm(sfm, ct.ROUGH_TOOL_DIA_IN)
        rpm, clamped = ct.clamp_rpm(rpm_raw, p)
        feed = ct.clamp_feed(rpm * ct.ROUGH_TOOL_FLUTES * ipt, p)
        ae = ct.ROUGH_TOOL_DIA_IN * ct.ROUGH_RADIAL_FRACTION
        ap = ct.ROUGH_TOOL_DIA_IN * ct.ROUGH_AXIAL_FRACTION
        tool = ae * ap * feed
        hp = p.get("spindle_hp")
        eff = p.get("drive_efficiency")
        power = hp * eff / up
        duty = p.get("rough_open_duty")
        mrr_open = min(tool, power) * duty
        engagement = p.get("pocket_engagement")
        pocket = mrr_open * engagement * p.get("rough_pocket_duty") / duty
        fin63, _d = ct._finish_rate_analytic(t, MATERIAL, "mill", p, 63.0)
        fin125, _d = ct._finish_rate_analytic(t, MATERIAL, "mill", p, 125.0)
        steps = {ra: ct.scallop_stepover_in(ra) for ra in (125.0, 63.0, 32.0)}
        free63, _d = ct._finish_rate_freeform(t, MATERIAL, "mill", 63.0, p)
        return dict(sfm=sfm, ipt=ipt, unit_power=up, rpm_raw=rpm_raw, rpm=rpm,
                    clamped=clamped, feed=feed, ae=ae, ap=ap, tool=tool, hp=hp, eff=eff,
                    power=power, duty=duty, mrr_open=mrr_open, engagement=engagement,
                    pocket=pocket, fin63=fin63, fin125=fin125, steps=steps, free63=free63)


# ---------------------------------------------------------------------------
# html helpers
# ---------------------------------------------------------------------------

CSS = """
body { font-family: 'Segoe UI', 'Helvetica', 'Arial'; font-size: 9.5pt; color: #1f2933; }
h1 { font-size: 20pt; color: #0b3a82; margin-top: 0; margin-bottom: 4pt; }
h2 { font-size: 14pt; color: #0b3a82; margin-top: 16pt; margin-bottom: 4pt; }
h3 { font-size: 11pt; color: #1f2933; margin-top: 10pt; margin-bottom: 2pt; }
p { margin-top: 3pt; margin-bottom: 4pt; }
li { margin-bottom: 2pt; }
.small { font-size: 8pt; color: #52606d; }
.eq { font-family: 'Consolas', 'Courier New'; font-size: 8.8pt; background-color: #f2f5fa;
      margin-top: 3pt; margin-bottom: 5pt; }
.key { background-color: #fdf4e3; }
th { background-color: #dfe7f5; font-weight: 600; }
td, th { font-size: 8.5pt; }
"""


def table(header, rows, widths=None) -> str:
    out = ['<table border="1" cellspacing="0" cellpadding="3" width="100%" '
           'style="border-color:#b8c4d6; margin-top:4pt; margin-bottom:6pt;">']
    if header:
        out.append("<tr>")
        for i, h in enumerate(header):
            w = f' width="{widths[i]}%"' if widths else ""
            out.append(f"<th align=\"left\"{w}>{h}</th>")
        out.append("</tr>")
    for k, r in enumerate(rows):
        cells = []
        for i, c in enumerate(r):
            w = f' width="{widths[i]}%"' if widths and not header and k == 0 else ""
            cells.append(f"<td valign=\"top\"{w}>{c}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    out.append("</table>")
    return "".join(out)


def eq(text: str) -> str:
    return f'<pre class="eq">{esc(text)}</pre>'


def page_break() -> str:
    return '<p style="page-break-before: always; margin:0;"></p>'


def bullets(items) -> str:
    return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


# ---------------------------------------------------------------------------
# the document
# ---------------------------------------------------------------------------

def build_html(L: Live) -> str:
    ct = L.ct
    P = L.profile
    r = L.mill_rates()
    m_est, l_est = L.mill["est"], L.lathe["est"]
    today = date.today().strftime("%B %d, %Y").replace(" 0", " ")
    H = []
    add = H.append

    # -- cover / executive summary ----------------------------------------------
    add(f"<h1>Part Estimator — System Specification</h1>")
    add(f'<p class="small">Version {esc(L.version)} &nbsp;·&nbsp; {today} &nbsp;·&nbsp; '
        f"generated from the code and data by tools/system_spec/build.py</p>")
    add('<p class="small"><b>As shipped.</b> Every setting, rate and worked example in this '
        "document uses the tool's shipped parameters: the published rate table, the shipped "
        "shop profile with no shop tuning, the default Settings, and the built-in extrusion "
        "catalogue. A shop's own tuning and settings change the numbers, not the method.</p>")
    add("<h2>Executive summary</h2>")
    add("<p><b>Part Estimator</b> is a desktop tool that reads a 3D model of a part and "
        "tells you how it will be made and roughly how long it will take. It runs entirely "
        "on the user's PC, with no network connection and no licence server, and it keeps "
        "everything in its own folder.</p>")
    add(bullets([
        "<b>One window, two tools.</b> Open a file and the tool decides whether the part is "
        "<b>sheet metal</b> (bent or flat blank at gauge thickness) or <b>machined</b>, and "
        "opens it on the matching tab. The user can override the decision.",
        "<b>Sheet Metal tab:</b> recognises the bends, develops the flat pattern with "
        "K-factor bend allowances, sizes the sheet stock, and exports DXF, STEP and a "
        "report. <b>Machine flat</b> writes the flat as a STEP with an obround dogbone "
        "relief in every inside corner the minimum cut radius cannot reach, and opens it "
        "on the Machining tab.",
        "<b>Machining tab:</b> measures the part (volume, faces, holes, radii, walls, turned "
        "profile), sizes the stock (plate, bar or a standard extrusion), and builds a "
        "<b>door-to-door cycle-time estimate</b> term by term from published cutting data.",
        "<b>Tunable to the shop.</b> Every machine limit and overhead is a named setting. "
        "A library of the shop's own measured parts fits those settings so the estimate "
        "matches how the shop really runs.",
        "<b>Any common 3D file:</b> STEP, IGES and BREP (exact geometry), and STL, OBJ, PLY, "
        "OFF, 3MF and glTF meshes, whose faces and holes are recovered from the triangles. "
        "Anything opened can be saved as STEP. In a file of several bodies the user picks the "
        "one to estimate.",
    ]))
    add("<p><b>How the cycle time is reached, in one paragraph.</b> The part's geometry is "
        "turned into quantities a machinist would recognise: the volume of stock outside the "
        "part's convex envelope, the volume of its pockets, the area of its flat and round "
        "faces and of its freeform surfaces, and every hole with its diameter and depth. Each "
        "quantity is divided by a removal rate (cubic inches per minute, square inches per "
        "minute or inches per minute) worked out from the material's published surface speed, "
        "chip load and power, for an assumed tool, and clamped by the machine's spindle "
        "speed, feed and horsepower. Published rates are peak rates, so each is cut by a "
        "<i>duty factor</i> for the time a real toolpath spends entering, linking and "
        "retracting. Rapids, tool changes, 5-axis indexing, load and unload, deburring and "
        "extra setups are added. The result is a transparent table: every line shows its "
        "quantity, rate and arithmetic, so a wrong number can be traced to its cause. Turned "
        "parts are priced by a separate lathe model.</p>")
    add("<p><b>What it is and is not.</b> The estimate is a physically grounded starting "
        "point, not a quote engine trained on one shop's history. Out of the box it reflects "
        "catalogue data and typical overheads. Accuracy for a given shop comes from the "
        "shop tuning library (section 10). The document says where each number comes from "
        "and which assumptions are loosest.</p>")

    add("<h3>At a glance</h3>")
    add(table(None, [
        ["Runs on", "Windows (PowerShell launcher), Python 3.11–3.13, 64-bit. Offline after "
                    "the one-time install."],
        ["Geometry kernel", "OpenCascade 7.9 (via OCP), numpy, scipy. 3D view: VTK. "
                            "Window: Qt (PySide6)."],
        ["Materials", f"{L.rate_materials} materials with milling and turning rate data "
                      f"({L.rate_rows} rows in machining_rates.csv, each with its published "
                      f"value, derate and source URL)."],
        ["Shop settings", f"{len(P.values)} named settings in shop_profile.csv, each "
                          f"documented; any can be overridden by the shop's tuning."],
        ["Extrusions", f"{L.extrusions} standard profiles (angles, channels, tees, zees, "
                       f"bulb angles, tubes, bars) plus a user catalogue." if L.extrusions
         else "Standard aerospace and commercial profiles plus a user catalogue."],
        ["Checks", f"Machining self-test plus {L.tests} automated tests, run on every "
                   f"change; continuous integration on Windows and Linux, Python 3.11–3.13."],
    ], widths=[18, 82]))

    # -- workflow ------------------------------------------------------------------
    add(page_break())
    add("<h2>1. From file to estimate</h2>")
    add(table(["Step", "What happens", "Where"], [
        ["1. Open", "The file is read (STEP, IGES, BREP; or a mesh). A mesh without units "
                    "asks how to read its numbers. A file of several bodies lists them and "
                    "the user picks one (or all).", "cadio, ui_common, app"],
        ["2. Classify", "A background process fires rays through the material to measure "
                        "thickness, and looks for brake bends. The part opens on the Sheet "
                        "Metal or Machining tab, with the reason shown in a banner.",
         "classify.py"],
        ["3a. Sheet metal", "Bends recognised, flat pattern developed, DXF/STEP/report "
                            "exported.", "smt/"],
        ["3b. Machining analysis", "In a worker process: tessellation, faces, holes, "
                                   "bounding boxes and cylinder, stock, extrusion fit, "
                                   "turned profile, wall thickness, edges; then "
                                   f"{len(L.mill['feats'])} derived features.", "machining/geometry/pipeline.py"],
        ["4. Inputs", "Material, surface finish, operations, tolerance, tapped holes, stock "
                      "(recommended, minimum, custom or extrusion; plate or bar; its "
                      "orientation), mill or lathe, tabbed fixturing.", "machining/ui"],
        ["5. Estimate", "The cycle-time model prices the part with those inputs; it "
                        "re-runs instantly whenever an input changes.",
         "cycle_time.py, turn_time.py"],
        ["6. Export", "CSV/JSON rows (features + estimate) for records or regression; "
                      "fixture STEP; Export as STEP; the part added to the tuning library.",
         "export.py, tuning.py"],
    ], widths=[16, 62, 22]))
    add("<p>Heavy work always runs in a separate process. The CAD kernel does not release "
        "Python's interpreter lock, so a thread would freeze the window; a process keeps the "
        "window responsive, can be cancelled at once, and a crash inside the kernel takes "
        "down only the worker.</p>")

    # -- files -----------------------------------------------------------------------
    add("<h2>2. Opening files</h2>")
    add(table(["Kind", "Formats", "Result"], [
        ["Exact CAD", "STEP (.step .stp), IGES (.iges .igs), OpenCascade BREP",
         "Everything. IGES made of loose surfaces is stitched into a solid (0.01 mm "
         "tolerance)."],
        ["Mesh", "STL, OBJ, PLY, OFF, 3MF, glTF/GLB",
         "Viewed and estimated on the Machining tab; faces and holes recovered from the "
         "triangles (below)."],
    ], widths=[14, 36, 50]))
    add("<p><b>Native CAD files</b> (SolidWorks, CATIA, NX, Creo...) are closed formats "
        "nothing free can read; they are saved as STEP from the CAD system first.</p>")
    add("<p><b>Several bodies.</b> An assembly or multi-body export lists its bodies, named "
        "from the STEP assembly tree, with their sizes and volumes; the biggest is "
        "preselected. The chosen body is written to a STEP file of its own (in its assembly "
        "position) and that file is classified and analysed, so every later stage sees only "
        "that body. A selector beside the file name switches body without reopening. A "
        "mesh's separate pieces are its bodies. Beside the list, a 3D view shows every body "
        "where the file places it (a light mesh made while the file is read: one deflection "
        "for the whole file, vertex-clustered to about 60,000 triangles in all), the chosen "
        "body solid and the rest as glass; clicking a body chooses it.</p>")
    add("<p><b>Meshes.</b> The triangles are welded and the mass properties computed exactly "
        "from them (signed tetrahedra). The surface is then split at sharp edges (over 40°) "
        "into regions, and each region is fitted as a plane, cylinder, cone or surface of "
        "revolution. Radii come from the vertices, which lie on the true surface however "
        "coarse the mesh. Those faces go through the same hole builder as exact geometry, "
        "so holes, counterbores, countersinks, blind ends and fillets are found the same way; "
        "on the test parts every hole matches the STEP analysis to 0.02 mm. Not available for "
        "a mesh: the hole tool-access probe, the thin-wall scan, the edge-convexity measure, "
        "the fixture STEP export and sheet metal. STL, OBJ, PLY and OFF carry no units, so the "
        "user is asked (or a default is set in Settings).</p>")
    add("<p><b>Export as STEP.</b> Exact geometry is written as it is (AP214, mm). A mesh is "
        "written as AP242 tessellated geometry (about 80 bytes per triangle), or optionally "
        "as a solid of planar faces that any CAD system opens as a solid (about 5 kB per "
        "triangle; up to 50,000 triangles). The command line <tt>convert</tt> does the same "
        "in bulk.</p>")

    # -- classification ------------------------------------------------------------
    add("<h2>3. Sheet metal or machined</h2>")
    add(table(["The part is…", "It opens as…"], [
        ["Bent, uniform thickness", "Sheet metal, at any thickness"],
        ["Flat, uniform, at or under the cutoff (0.190\" by default)", "Sheet metal (a laser "
                                                                     "or punch blank)"],
        ["Flat and uniform but thicker than the cutoff", "Machined (plate)"],
        ["Not uniform (pockets, steps, spot faces)", "Machined"],
    ], widths=[60, 40]))
    add(f"<p>About {2500:,} sample points are spread over the faces in proportion to area; "
        f"from each a ray is fired straight through the material, and only rays that leave "
        f"through a face directly opposite (within 10°) count. The part is uniform when at "
        f"least 80% of the measured area lies within ±3% of one thickness and no more than "
        f"1% is thinner (a thinner region is a pocket or step). A bend is what the sheet "
        f"metal tool's own detector recognises, so classification and unfolding cannot "
        f"disagree. The scan has a 20-second budget.</p>")

    # -- machining analysis --------------------------------------------------------------
    add(page_break())
    add("<h2>4. Machining analysis: what is measured</h2>")
    add(table(["Stage", "Method", "Used for"], [
        ["Tessellation", "Triangulated at 0.2% of the part's diagonal; the exact B-rep "
                         "edges sampled for the view and for the fixturing outline.",
         "View, hull, boxes"],
        ["Mass properties", "Exact volume, area, centroid and inertia from the B-rep.",
         "Volumes, removal"],
        ["Face scan", "Every face classed by surface type (plane, cylinder, cone, sphere, "
                      "torus, freeform) with its area. Concave cylinders become bore "
                      "candidates; concave tori fillets.", "Finishing areas, radii"],
        ["Holes", "Coaxial cylinders merged into bores, then assembled with coaxial cones and "
                  "capping planes into whole holes: through or blind (flat or drill-point), "
                  "plain, counterbored, countersunk, internal grooves. Each is ray-probed to "
                  "confirm it is a real enclosed bore and to measure tool access from each "
                  "mouth (45 s budget).", "Hole and tapping time"],
        ["Bounding box", "The minimum-volume oriented box (rotating calipers on the hull); "
                         "on a prismatic part it lies flat on the part's faces. Changeable by "
                         "hand in the window.",
         "Plate stock size"],
        ["Enclosing cylinder", "Minimum-volume cylinder by direction search with exact "
                               "minimum enclosing circles.", "Bar stock, turning"],
        ["Convex hull", "Volume of the part's convex envelope.", "Outside vs pocket roughing"],
        ["Tool access", "End-mill simulation on height maps from the stock's top, bottom and "
                        "sides (6.3a): which faces the 1/2\", 1/4\" or 1/8\" end mill "
                        "finishes, which need a long reach, which go to the ball.",
         "Finishing split"],
        ["Turned profile", "Radius along the axis at 240 stations; faces classed as turned "
                           "OD, bore, face or other.", "Lathe estimate, mill/turn choice"],
        ["Wall thickness", "Quick scan on every load (one ray per face); thorough scan on "
                           "request. Area-weighted percentiles, corner and grazing hits "
                           "rejected; thin = under 1/16\".", "Thin-wall derate"],
        ["Edge convexity", "Convex, concave and tangent edge lengths; and the detail: sharp "
                           "edges and face regions (faces joined across tangent edges), "
                           "hole faces left out.", "Deburring, detail"],
        ["Envelope", "The part's box dimensions and turned (or enclosing) diameter, and the "
                     "area lying on each side of that envelope.", "Faces left as stock"],
        ["Derived features", f"{len(L.mill['feats'])} imperial features (volumes, areas by "
                             "type, hole statistics, axis orientations, radii, solidity, "
                             "aspect...)",
         "Estimate, CSV export"],
    ], widths=[16, 62, 22]))

    # -- stock ----------------------------------------------------------------------------
    add("<h2>5. Stock</h2>")
    add("<p>The <b>recommended</b> stock follows the shop's rules (allowances settable in "
        "Settings):</p>")
    add(eq("Plate:  thickness  = part ≤ 0.190\" → as-is (sheet, bought to gauge)\n"
           "                     part > 0.190\" → part + 0.125\", up to the next 1/4\"\n"
           "        width      = part + 1.00\", up to the next 1/4\"\n"
           "        length     = part + 1.00\", up to the next 1/4\"\n"
           "Bar:    diameter   = part + 0.125\", up to the next 1/4\"\n"
           "        length     = part + 1.00\", up to the next 1/4\""))
    add("<p>The user can choose <b>minimum</b> (the bare envelope), a <b>custom</b> size, plate "
        "or bar, and reorient the stock. A standard <b>extrusion</b> is chosen automatically "
        "when one holds the whole part, fills its outline (no more than 1/8\" or 10% short "
        "anywhere) and needs less material than the plate; never a hex bar, which a nearly "
        "square part fits with less material than plate but is not cut from (hex is chosen "
        "by hand). The stock volume feeds the "
        "roughing terms and the load/unload weight. With tabbed fixturing on, the plate "
        "grows wherever it must to leave a frame round the channel (section 9).</p>")
    add("<p><b>Extrusion sections and fit.</b> A profile's section is drawn with its root "
        "fillet in every inside corner between two square faces (the standards' r; the "
        "catalogue takes the wall thickness); toe radii are left out. Volume uses the "
        "standard's listed area when there is one, else the drawn section's. The profile "
        "is fitted on points spread over the part's surface. Along each axis of the part's "
        "box it is tried either side up, either way across the part, and square to the "
        "box and to the tightest rectangle round the section. Each way round it is slid to "
        "where it holds the most of the part: first by lining its flat faces up with the "
        "part's, then by a grid over every place it can sit, refined. It holds the part "
        "when 98% of the points lie inside. Of the ways that do, the shortest cut wins, "
        "then the one sharing most faces with the part; the user can step through the "
        "others (<i>Next fit</i>). If none holds the part, the nearest is drawn and "
        "flagged.</p>")
    add("<p><b>Custom sizes.</b> The user can also enter any size of a shape. It snaps "
        "first to the smallest that holds the part: each leg as long as the part reaches "
        "and each wall as thin as it allows (at least 1/32\"). Thickness and centring "
        "are solved per shape, e.g. a tee's stem centred on the part's stem and its "
        "flange symmetric about it. Every axis and way round is tried, and the least "
        "material wins. The size can be adjusted from there and saved to the custom "
        "library.</p>")
    add("<h3>Mill or lathe</h3>")
    add(f"<p>Round stock with at least {P.get('turn_auto_fraction'):.0%} of its surface "
        f"generated by turning (OD, bores and faces coaxial with the bar) opens as "
        f"<b>Lathe</b>; everything else as <b>Mill</b>. The user can switch.</p>")

    # -- cycle time: milling -------------------------------------------------------------
    add(page_break())
    add("<h2>6. Cycle time: milling</h2>")
    add("<p>The estimate is <b>door-to-door per part</b>: from the door opening on a finished "
        "part to the door opening on the next.</p>")
    add(eq("cut time       = sum of the cutting terms below\n"
           "machine cycle  = cut time + rapids + tool changes\n"
           "door-to-door   = (machine cycle + load/unload) + hand work at the door\n"
           "                 x calibrate_overall"))
    add("<h3>6.1 Where the rates come from</h3>")
    add("<p>Each material has, for milling, a published <b>surface speed</b> (sfm) and "
        "<b>chip load</b> (inch per tooth) for a carbide end mill, a <b>unit power</b> "
        "(horsepower per cubic inch per minute), and drilling speed and feed. Every row in "
        "machining_rates.csv carries its published value, a derate (0.80 on speeds and feeds, "
        "to move from catalogue to production) and the source URL. The tool set assumed is "
        f"a {ct.ROUGH_TOOL_DIA_IN:.3f}\" {ct.ROUGH_TOOL_FLUTES}-flute rougher at "
        f"{ct.ROUGH_RADIAL_FRACTION:.0%} radial and {ct.ROUGH_AXIAL_FRACTION:.0%} axial "
        f"engagement, a {ct.FINISH_TOOL_DIA_IN:.3f}\" finisher and a "
        f"{2 * ct.BALL_TOOL_RADIUS_IN:.3f}\" ball nose.</p>")
    add("<h3>6.2 The roughing rate: two bounds, then duty</h3>")
    add(eq("rpm         = 3.82 x sfm / tool diameter         (clamped to spindle_max_rpm)\n"
           "feed        = rpm x flutes x ipt                  (clamped to max_cutting_feed_ipm)\n"
           "tool bound  = ae x ap x feed                      in³/min\n"
           "power bound = spindle_hp x drive_efficiency / unit_power\n"
           "MRR_open    = min(tool bound, power bound) x rough_open_duty\n"
           "MRR_pocket  = MRR_open x pocket_engagement x (rough_pocket_duty / rough_open_duty)"))
    add(f"<p><b>Worked through for {MATERIAL}</b> with the shipped settings:</p>")
    add(table(["Quantity", "Value", "From"], [
        ["Surface speed, chip load", f"{r['sfm']:,.0f} sfm, {r['ipt']:.4f} ipt",
         "machining_rates.csv (after derate)"],
        ["Spindle speed", f"{r['rpm_raw']:,.0f} rpm"
                          + (f" → clamped to {r['rpm']:,.0f}" if r["clamped"] else ""),
         f"3.82 x {r['sfm']:,.0f} / {ct.ROUGH_TOOL_DIA_IN:.3f}"],
        ["Feed", f"{r['feed']:,.0f} in/min", f"rpm x {ct.ROUGH_TOOL_FLUTES} x ipt"],
        ["Tool bound", f"{r['tool']:,.1f} in³/min",
         f"{r['ae']:.3f}\" x {r['ap']:.3f}\" x feed"],
        ["Power bound", f"{r['power']:,.1f} in³/min",
         f"{r['hp']:.0f} hp x {r['eff']:.2f} / {r['unit_power']:.2f}"],
        ["Peak rate", f"{min(r['tool'], r['power']):,.1f} in³/min",
         f"{'tool' if r['tool'] <= r['power'] else 'power'}-limited"],
        ["<b>Open roughing</b>", f"<b>{r['mrr_open']:,.1f} in³/min</b>",
         f"x duty {r['duty']:.0%}"],
        ["<b>Pocket roughing</b>", f"<b>{r['pocket']:,.1f} in³/min</b>",
         f"x engagement {r['engagement']:.0%} x pocket duty "
         f"{P.get('rough_pocket_duty'):.0%}/{r['duty']:.0%}"],
    ], widths=[26, 30, 44]))
    add("<p>In aluminium the tool is the limit and horsepower is irrelevant; in titanium, "
        "Inconel and hard steels the two bounds converge and power starts to matter. Each "
        "term reports which bound won. The <b>duty factor</b> is the largest single "
        "correction in the model: a published rate is what a fully engaged tool sustains, "
        "while a real toolpath ramps in at every level, slows through corners, links between "
        "regions, retracts between stepdowns and finishes each level with a partial pass.</p>")

    add("<h3>6.3 The terms</h3>")
    term_rows = [
        ["Outside roughing", "(stock − hull) / MRR_open",
         "Stock outside the part's convex envelope: open air, full rate. With tabs, only the "
         "facing and what lies inside the channel."],
        ["Tab channel", "channel volume / (MRR_open x 0.35)",
         "Tabbed parts only: slotting the channel with a cutter as wide as it."],
        ["Pocket roughing", "(hull − part) / MRR_pocket",
         "Everything inside the envelope: pockets, bores, slots. Buried tool, poor chip "
         "evacuation."],
        ["Rest roughing", f"{P.get('rest_rough_fraction'):.0%} of pocket volume at "
                          f"{P.get('rest_rough_rate_fraction'):.0%} of the pocket rate",
         "Corners tighter than the rougher's radius, cleaned with a smaller tool."],
        ["Semi-finishing", "all faced area / (0.5\" x 40% stepover x feed x finish duty)",
         "The intermediate pass between roughing and finishing."],
        ["Finishing, planar", "flat-face area the 0.5\" finisher reaches / (stepover x feed x "
                              "finish duty / Ra factor)",
         "Floors and walls. 0.5\" flat end mill at 65% stepover, 125% of roughing sfm, "
         "60% of its chip load. No face mill or fly cutter is assumed."],
        ["Finishing, curved walls", "spindle-parallel curved area it reaches, at the same "
                                    "rate",
         "Corner radii, round bosses and pockets, drafted walls: profiled with the side of "
         "the end mill (6.3a)."],
        ["Finishing, small end mill", "area only a 1/4\" or 1/8\" end mill reaches, at that "
                                      "tool's rate",
         "Tight corners, narrow slots and pockets. Smaller stepover and clamped rpm."],
        ["Finishing, long reach", "area deeper than 3 cutter diameters below the top, at "
                                  f"{P.get('long_reach_rate_fraction'):.0%} of the rate",
         "A long tool deflects and runs lighter. Undercut flats are priced here too."],
        ["Finishing, curved", "(curved area − hole walls − end-mill walls) / (scallop "
                              "stepover x feed)",
         "Every other cylinder, cone, sphere and torus, with the 0.5\" ball. Hole walls are "
         "left to the hole term (6.5)."],
        ["Finishing, walls", "Σ wall length x step-downs / finisher feed",
         "Flat walls and curves along the spindle the standard end mill reaches, profiled "
         "with its side: each wall face's length (area / height) once per inch of height. "
         "wall_by_pass_enabled = 0 prices them by area instead."],
        ["Finishing, facing", "top and bottom area / (0.75 x face mill dia x feed)",
         "The machined top and bottom (not left as stock) with a face mill "
         "(face_mill_dia_in, face_mill_inserts at the finishing chip load): one more tool."],
        ["Finishing, fillets and rounds", "length of fillets and edge rounds up to 1/4\" "
                                          "radius / finisher feed",
         "Not profiled as walls: a fillet is left by the end mill's corner radius, a round "
         "takes one pass of a corner-rounding tool (one more tool). Length = area / "
         "(radius x π/2). Shop profile blend_by_edge_enabled = 0 scallops them instead."],
        ["Finishing, small ball", "concave radii under 1/4\" left to the ball, at a smaller "
                                  "ball's rate",
         "A ball no bigger than the radius: smaller stepover, chip load scaled to the "
         "diameter, and clamped rpm."],
        ["Finishing, freeform", "freeform area / (scallop stepover x feed)",
         "Ball nose; the stepover is set by the Ra target (6.4)."],
        ["Spring pass", "one repeat of planar and curved-wall finishing at or below "
                        f"{P.get('spring_pass_below_uin'):.0f} µin",
         "Flat walls and floors re-cut at nominal depth to take out deflection."],
        ["Finishing, detail", f"sharp edge x {P.get('detail_edge_s_per_in'):g} s/in + face "
                              f"regions x {P.get('detail_face_s'):g} s",
         "Small detail area misses: a face narrower than the stepover still takes a pass "
         "along its length and a move in and out. Holes left out; no rapid allowance. 0 as "
         "shipped; fitted by the shop tuning."],
        ["Holes", "per hole: depth / (ipr x rpm), +35% if deeper than 4 x D, plus cycle "
                  "overhead", "See 6.5."],
        ["Tapping", "per tapped hole: in and out at pitch x tap rpm + overhead",
         "Tapped holes inferred from tap-drill diameters; overridable."],
        ["5-axis indexing", f"(orientations − 1) x {P.get('index_time_s'):.0f} s",
         "Distinct hole-axis orientations at 5°."],
        ["Deburring (hand)", f"edge length / {P.get('deburr_rate_ipm'):.0f} in/min",
         f"Convex edges x {P.get('deburr_convex_fraction'):.2f} + concave x "
         f"{P.get('deburr_concave_fraction'):.2f}; tangent edges excluded. At the open door: "
         f"in door-to-door, not the machine cycle."],
        ["Tab break-off (hand)", f"tabs x {P.get('tab_breakoff_s'):.0f} s", "Tabbed parts."],
    ]
    add(table(["Term", "Formula", "Notes"], term_rows, widths=[19, 38, 43]))
    add("<h3>6.3a Tool access</h3>")
    add("<p>Which tool finishes a face is decided by simulating the cutter, the way a CAM "
        "z-map does. For each setup direction (the stock's top and bottom, then its four "
        "sides, used only for what top and bottom cannot reach) the part is projected onto "
        "a grid: the <b>height map</b>, the highest point of the part over each cell. A "
        "flat end mill of radius r cutting at level L can put its centre wherever no part "
        "stands above L within r, and it sweeps everything within r of those centres:</p>")
    add(eq("blocked = height map > L\n"
           "centres = distance to blocked  >  r\n"
           "swept   = distance to centres  <= r"))
    add("<p>Flat faces and curved faces whose axis runs along a setup direction are sampled; a "
        "sample is finished by a tool when the tool sweeps its open side at its own height, "
        "no deeper than 3 tool diameters below the top. The 1/2\" finisher is tried first, "
        "then 1/4\" and 1/8\"; what none reaches within its reach but one can reach is "
        "long-reach work; curved faces no end mill reaches go to the ball. Hole bores, "
        "counterbore floors and hole bottoms are left out (the hole term times them). A sharp "
        "inside corner drawn in the model is cut at the finisher's own radius (no tool cuts "
        "it sharp): on flat faces, a small missed patch opening onto swept ground is that "
        "residue, while a slot narrower than the tool leaves a long one and still needs the "
        "smaller tool. Under 0.1 in² for a smaller tool is not worth another tool either. Area reachable only from a side raises a warning: it "
        "needs a side setup. The simulation runs with every analysis on a grid of about "
        "0.4 mm; <b>Detailed cycle time</b> runs it again at about 0.15 mm. Meshes are "
        "split by surface type only.</p>")
    add("<p><b>Thin walls</b> slow every finishing term: with a share <i>f</i> of the area "
        f"thin and a feed derate <i>d</i> ({P.get('thin_wall_feed_derate'):.2f}), finishing "
        "time is multiplied by (1 − f) + f / d. Roughing is not derated: the wall is only "
        "thin once the last passes are taken.</p>")

    add("<h3>6.4 Surface finish</h3>")
    s = r["steps"]
    add("<p>On <b>curved and freeform</b> surfaces the Ra target sets a real geometric scallop. For a "
        "ball of radius R, the cusp between passes is h = R − √(R² − (ae/2)²); with the "
        "cusp taken as h ≈ 4 x Ra (a near-triangular profile), the stepover is "
        "ae = 2√(2Rh − h²). With the 1/4\" radius ball: "
        f"{s[125.0]:.4f}\" at 125 µin, {s[63.0]:.4f}\" at 63 µin, {s[32.0]:.4f}\" at 32 µin, "
        f"so halving Ra roughly divides the rate by √2. The 4 x Ra link is a rule of thumb "
        f"and the loosest assumption in the model.</p>")
    tiers = ", ".join(f"{int(ra)} µin x{P.get(f'finish_ra_factor_{int(ra)}uin'):.2f}"
                      for ra in ct.FINISH_TIERS_UIN)
    add(f"<p>On <b>flat</b> faces a flat tool leaves no cusp, so geometry says the "
        f"Ra target costs nothing; in practice a tight finish means lighter cuts, slower "
        f"feeds and sharper tools. That is an empirical factor, interpolated on log(Ra): "
        f"{tiers}. For {MATERIAL} the planar finishing rate is "
        f"{r['fin125']:,.1f} in²/min at 125 µin and {r['fin63']:,.1f} in²/min at 63 µin; "
        f"the ball nose on curved and freeform surface at 63 µin runs at "
        f"{r['free63']:,.2f} in²/min, about {r['fin63'] / r['free63']:.0f}x slower.</p>")

    add("<h3>6.5 Holes and tapping</h3>")
    add(eq("rpm  = 3.82 x drill_sfm / D (clamped)       feed = rpm x (ipr per inch of D) x D\n"
           "time = depth / feed  (x 1.35 when depth > 4 D: pecking)\n"
           "     + (position + approach + retract) x each tool that visits it\n"
           "     + spot drill and chamfer cycles                        per hole\n"
           f"       (({P.get('hole_position_s'):.1f} + {P.get('hole_approach_s'):.1f} + "
           f"{P.get('hole_retract_s'):.1f}) x 3 + {P.get('spot_drill_s'):.1f} + "
           f"{P.get('chamfer_s'):.1f} s with the shipped settings: drill, spot, chamfer)\n"
           "tap  = (depth x 0.75) / (tap_rpm x pitch) in, the same out, + overhead"))
    add("<p>Without the cycle overhead a 1/4\" hole half an inch deep would cost half a "
        "second; the real cycle is several seconds, and on a part with sixty holes that "
        "is minutes. Tapped holes are recognised from standard tap-drill diameters (inch "
        "and metric coarse) within 0.004\"; the count can be overridden per part. Hole and "
        "tap time already include their own positioning, so the rapid allowance is not "
        "charged on them again.</p>")

    add("<h3>6.6 Non-cutting time and operations</h3>")
    add(eq(f"rapids        = {P.get('rapid_fraction'):.0%} x (cut time − holes − tapping)\n"
           f"tool changes  = tools x {P.get('tool_change_s'):.0f} s   "
           "(rougher, finisher, ball, one drill per diameter, spot, chamfer,\n"
           "                 counterbore tool, tap, semi-finish and rest tools as used)\n"
           f"load/unload   = {P.get('load_unload_base_min'):.2f} min + "
           f"{P.get('load_unload_per_lb_min'):.2f} min per lb of stock\n"
           "operations N  : tool changes and load/unload x N; cutting is split, not repeated"))
    add("<p>A second setup is not a second part: the material only comes out once, but the "
        "fixed overheads repeat. Tabbed fixturing sets the operations from its procedure "
        "(one standing in the vise, two lying flat), adds the 180° turn between sides, and "
        "removes only the facing and the channel rather than the whole frame of stock.</p>")
    add("<h3>6.7 Calibration</h3>")
    add("<p>Four multipliers sit on top. <tt>calibrate_roughing</tt> scales every roughing "
        "term. <tt>calibrate_finishing</tt> scales <b>every finishing pass</b>: flat faces "
        "with the flat end mill, ball-nose finishing of curved and freeform area, fillets "
        "and rounds, the spring pass and the turned finish pass. (A separate ball-nose "
        "factor, calibrate_freeform, was retired: on a shop's real parts the two split each "
        "other's error, and one factor estimated better.) <tt>calibrate_holes</tt> scales "
        "drilling and tapping, and <tt>calibrate_overall</tt> is applied last, to "
        "door-to-door. They ship at 1.00 and are set by the shop tuning fit (section 10).</p>")
    add("<p>Three shop factors follow the published data where it cannot know the shop. "
        "<tt>machinability_&lt;family&gt;</tt> (aluminum, steel, stainless, titanium, "
        "superalloy, copper, plastic), times an optional per-material "
        "<tt>machinability_material_&lt;name&gt;</tt>, multiplies every cutting term "
        "(roughing, finishing, holes, tapping; milled and turned) but not handling, tool "
        "changes or hand work. <tt>tolerance_factor_002in</tt>, <tt>_001in</tt> and "
        "<tt>_0005in</tt> multiply the passes that hold size (finishing, the spring pass, "
        "holes, boring, finish turning) when the part's tightest tolerance is that tight. "
        "<tt>part_overhead_min</tt> adds fixed minutes once per part. All are neutral as "
        "shipped (1.0, 1.0, 0) and fitted by the deep tune.</p>")
    add("<p><b>Detail.</b> Finishing is priced by area / (stepover x feed), which assumes "
        "every pass sweeps a full stepover. A face narrower than that still takes a pass "
        "along its whole length, so a hundred 0.01\" steps cost far more than one 1\" "
        "step of the same area. The <i>Finishing, detail</i> term charges "
        "<tt>detail_edge_s_per_in</tt> per inch of sharp (non-tangent) edge and "
        "<tt>detail_face_s</tt> per face region, where faces joined across tangent edges "
        "(a wall and the fillets blending into it) count once. Hole faces and their edges "
        "are left to the hole term. It is finishing, so machinability and the tolerance "
        "tiers scale it, and it carries no rapid allowance (the seconds per region are "
        "the moves). Both rates are 0 as shipped and fitted by the shop tuning; parts "
        "captured before the detail was measured need their geometry refreshed.</p>")
    add("<p><b>Faces left as stock.</b> A face that is the stock's own surface is not cut: "
        "a part the thickness of its plate, sheet (bought to gauge), a ring with its bar's "
        "OD. The analysis records the part's envelope (box dimensions, turned diameter) and "
        "the area lying on each side of it; each estimate compares that with the stock "
        "chosen, and a side where the stock is no more than 0.005\" over the part is left "
        "as it came. That area comes off flat-tool finishing (standard reach first, then "
        "long reach), or for a bar's OD off the side-profiled walls and then the ball "
        "nose, and off semi-finishing; on the lathe, the stations of the turned profile at "
        "the bar's radius come off finish turning. The estimate shows it as <i>Left as "
        "stock</i>. Recommended stock carries cleanup on every side, so it changes nothing "
        "there. On an extrusion, the part's faces lying on the profile's own faces "
        "(within 0.005\", measured on the mesh where the profile is placed) are left as "
        "extruded; the tuning library keeps that area for each profile a part has been "
        "placed in. Roughing needed nothing new: it is priced on the volume removed. The "
        "enclosing cylinder's axis search now refines to 0.00001 rad, so a round part's "
        "minimum bar is its own diameter.</p>")

    # -- worked example (mill) ------------------------------------------------------------
    add(page_break())
    feats = L.mill["feats"]
    add(f"<h2>7. Worked example: a milled part</h2>")
    add(f"<p>The test part <i>{esc(L.mill['name'])}</i>: a 6 x 4 x 1\" plate in {MATERIAL} "
        f"with eight holes of every kind (through, drill-point blind, flat blind, "
        f"counterbored, countersunk, both, grooved) and a filleted boss. Finish 63 µin Ra, "
        f"one operation, recommended stock "
        f"{stock_text(L.mill['res']['stock'])}"
        f", shipped settings. These are the numbers the tool computes today.</p>")
    add(table(["Measured", "Value"], [
        ["Part volume / convex hull / stock",
         f"{feats.get('volume_in3', 0):.2f} / "
         f"{feats.get('volume_in3', 0) / feats['solidity'] if feats.get('solidity') else 0:.2f} / "
         f"{feats.get('stock_volume_in3', 0):.2f} in³"],
        ["Planar / curved / freeform area",
         f"{ct.finishing_areas(feats, L.mill['res']).planar:.2f} / "
         f"{ct.finishing_areas(feats, L.mill['res']).curved:.2f} / "
         f"{feats.get('area_freeform_in2', 0):.2f} in² (curved less "
         f"{ct.finishing_areas(feats, L.mill['res']).hole_walls:.2f} in² of hole walls)"],
        ["Holes", f"{feats.get('hole_count', 0)} ({feats.get('hole_through_count', 0)} "
                  f"through, {feats.get('hole_blind_count', 0)} blind, "
                  f"{feats.get('hole_counterbored_count', 0)} counterbored, "
                  f"{feats.get('hole_countersunk_count', 0)} countersunk), "
                  f"{feats.get('hole_total_depth_in', 0):.2f} in total depth"],
        ["Edges (convex / concave)", f"{feats.get('convex_edge_length_in', 0):.1f} / "
                                     f"{feats.get('concave_edge_length_in', 0):.1f} in"],
    ], widths=[35, 65]))
    add(estimate_table(m_est))
    add(f"<p>Of the door-to-door time, cutting is {m_est.cut_minutes:.1f} min "
        f"({m_est.cut_minutes / m_est.door_to_door_minutes:.0%}). Each line's detail in the "
        f"window shows its full arithmetic (tool, sfm, stepover, bound, duty).</p>")
    for w in m_est.warnings:
        add(f'<p class="small">Warning shown: {esc(w)}</p>')

    # -- turning ---------------------------------------------------------------------------
    add(page_break())
    add("<h2>8. Cycle time: turning</h2>")
    add("<p>A lathe removes material differently, so turned parts have their own model, "
        "from the <i>lathe</i> rows of the rate table (rough sfm, ipr and depth of cut, "
        "finish sfm and maximum feed) and the lathe settings of the shop profile.</p>")
    add(table(["Term", "Method"], [
        ["OD roughing", "Bar minus the turned profile, station by station along the axis "
                        "(240 stations). Each station takes ceil(radial stock / DOC) passes, "
                        "each at its OWN diameter: constant surface speed raises the rpm as "
                        "the diameter falls until the spindle ceiling "
                        f"({P.get('lathe_max_rpm'):,.0f} rpm) clamps it. Power also caps rpm: "
                        "π D x DOC x ipr x rpm ≤ hp_eff / unit power. Divided by turn duty "
                        f"({P.get('turn_rough_duty'):.0%})."],
        ["Facing", "Both ends to the centre: ∫ dr / (ipr x rpm(r)), with the same "
                   "constant-speed-then-clamp behaviour toward the centre."],
        ["ID boring", f"Axial holes over {P.get('turn_bore_above_in'):.2f}\" drilled to that "
                      "size, then bored out pass by pass."],
        ["Finish turning", "Turned area (OD, bores, faces) at the feed the Ra target allows: "
                           "Ra = f² / (32 r_nose), with r_nose = 1/32\" and the theoretical Ra "
                           f"taken {P.get('turn_ra_practical_factor'):.1f}x finer than the "
                           "target; capped at the catalogue finishing feed; rate 12 x sfm x f "
                           "in²/min."],
        ["Live-tool milling", "What the turned envelope holds that the part does not (flats, "
                              f"slots, cross features), at the live tool's "
                              f"{P.get('live_tool_hp'):.0f} hp and "
                              f"{P.get('live_tool_max_rpm'):,.0f} rpm ceiling; plus finishing "
                              "the non-turned area."],
        ["Holes", "Axial holes on the turret with the part spinning (lathe rpm ceiling); "
                  "off-axis holes on the live tool."],
        ["Other", f"Grooves ({P.get('turn_groove_s'):.0f} s each), part-off, C-axis "
                  f"indexing ({P.get('c_axis_index_s'):.0f} s), turret indexing "
                  f"({P.get('turret_index_s'):.1f} s per tool), rapids "
                  f"({P.get('turn_rapid_fraction'):.0%}), load/unload "
                  f"({P.get('lathe_load_unload_min'):.2f} min), deburring "
                  f"({P.get('turn_deburr_fraction'):.0%} of convex edges)."],
    ], widths=[18, 82]))
    lf = L.lathe["feats"]
    add(f"<h3>Worked example: <i>{esc(L.lathe['name'])}</i>, {MATERIAL}, 63 µin</h3>")
    add(f"<p>A stepped shaft with a bore, a cross hole and a milled flat: "
        f"{lf.get('turned_area_fraction', 0):.0%} of its surface is turned, so it opens as "
        f"<b>{esc(L.lathe['removal'].title())}</b>.</p>")
    add(estimate_table(l_est))

    # -- fixturing -------------------------------------------------------------------------
    add(page_break())
    add("<h2>9. Tabbed fixturing</h2>")
    add("<p>An optional shop standard for milled plate parts: the part is cut out of its "
        "plate with a channel round its outline and held to the frame of left-over stock by "
        "small tabs, broken out by hand at the end, so most parts need no fixture of their "
        "own.</p>")
    add(bullets([
        "<b>Procedure.</b> Thick enough plate stands on edge in a 5-axis vise and is done in "
        "one operation (side 1, turn 180°, side 2; the two channel cuts meet). Plate thinner "
        "than 1/4\", or sticking out of the jaws more than 10x its thickness, lies flat for two "
        "operations; sheet at the part's thickness is one operation with the channel cut "
        "through onto a spoilboard.",
        "<b>Channel.</b> Width from the depth cut per side (1/4\", 3/8\" or 1/2\"). Its outer "
        "edge is the part's projected outline offset by exactly the channel width, within "
        "0.0005\", arcs from the part's own curved edges.",
        "<b>Tabs.</b> 0.060\" x 0.250\", one per 4\" of outline (at least three), placed on "
        "straight walls away from corners, each at the height where the part's wall actually "
        "meets the outline, and only where it connects to solid material.",
        "<b>Stock.</b> The part is centred; the plate grows to the next 1/4\" to leave at "
        "least a 1/4\" frame, plus the vise grip and clearance on the clamped edge.",
        "<b>Estimate.</b> Only the facing, the channel (at 35% of the open rate) and what lies "
        "inside it are removed; operations come from the procedure; the 180° turn and the "
        "tab break-off are charged.",
        "<b>Export.</b> One STEP file with the stock, the part after each side, and the part, "
        "overlaid, origin at the stock corner.",
    ]))

    # -- tuning -----------------------------------------------------------------------------
    add("<h2>10. Making it the shop's number</h2>")
    add("<p>No catalogue knows a shop's machines, fixtures and programmers. The <b>shop "
        "tuning library</b> closes the gap. Parts the shop has run are added (their geometry "
        "is analysed once and captured as a few kilobytes; the CAD files are not kept) with "
        "the inputs they were run with and the <b>measured door-to-door minutes</b>. The fit "
        "then adjusts a chosen set of shop settings. The library lives in the tool's "
        "folder (nothing is written outside it); a new copy of the tool finds the library of "
        "an older copy unzipped beside it and offers to import it, any library can be merged "
        "in, and parts captured by an older analysis are captured again from their STEP files "
        "with everything entered kept.</p>")
    add("<p>The part data is not a set of extra inputs to the fit; it is already inside every "
        "estimate the fit compares. Each step re-runs the full estimator (section 6) on each "
        "part's captured geometry: hull and pocket volume, planar, curved and freeform area, every "
        "hole's diameter, depth and axis, edge lengths, thin walls, the turning profile and "
        "the tab layout. The fit also measures how far each setting moves each part's "
        "estimate, so the parts decide which setting they inform: hole-heavy parts move the "
        "hole multiplier, deep pockets the roughing multiplier, curved and contoured parts the "
        "ball-nose multiplier. A setting no part relies on stays at its shipped value, and "
        "the report says so.</p>")
    add(eq("minimise  Σ parts    ρ( ln(estimate / measured) / 0.25 )²\n"
           "        + Σ settings ( ln(value / shipped) / σ )²     σ = ln 1.5 (Normal), "
           "ln 3 (Loose), ln 1.2 (Firm)"))
    add(bullets([
        "Errors are ratios, so a 2-minute part counts as much as a 2-hour one.",
        "ρ is a Huber-like loss (linear past 1.5σ): one bad record cannot drag the fit.",
        "The second sum keeps each setting near its published value unless the parts give a "
        "reason to move it; a setting the parts say nothing about stays put. Each setting "
        "pays for its own move, squared, whichever way: two settings pulled to opposite "
        "ends both pay, and a change spreads over several small moves rather than one "
        "setting at its limit. Hold near shipped sets σ: a 1.5x move (Normal, the default), "
        "3x (Loose, the only level before) or 1.2x (Firm) costs what one part 25% off does "
        "(settings fitted in their own units from 0 keep their own width). "
        "The report gives the set's distance from shipped, direction ignored: the root mean "
        "square of |ln(value / shipped)| over the fitted multipliers, and the largest. Each setting "
        "stays within 10x of shipped, and inside a realistic range of its own value (tool "
        "change 3-30 s, mill load/unload 0.2-3 min, per-part overhead 0-5 min, the whole-"
        "estimate factor 0.67-1.5, cutting multipliers 0.33-3). Without the ranges, parts "
        "running longer than the model drag the handling settings to values no machine "
        "takes; a setting that ends at its range is flagged instead, as a sign to check the "
        "records.",
        "Solved by Levenberg–Marquardt on the log of each setting. With six or more parts it "
        "also reports a cross-validated error: each part estimated by a fit that never saw it, "
        "the honest figure for a new part.",
        "Default knobs: the roughing, finishing and hole multipliers. Optional: tool-change "
        "time, mill and lathe load/unload (better timed and set by hand), deburr rate, "
        "turret index, 5-axis index, the finish factors.",
        "The result is saved as shop_tuning.csv over the shipped profile; the shop can add its "
        "own manual overrides for any setting. A manual row is held by the fit, which fits "
        "the others around it. Meshes are not accepted into the library.",
    ]))
    add("<h3>10.1 The deep tune</h3>")
    add("<p>With 30-odd parts and some 40 settings that could move, ticking more is not "
        "simply better: each setting fitted freely is another way to chase noise in a few "
        "parts, and the estimate of the next part gets worse while the fitted parts look "
        "better. The deep tune lets parts it has not seen decide:</p>")
    add(bullets([
        "Every setting is a candidate (the standard ones, material machinability by family "
        "and by material, tolerance tiers, pocket roughing, rest roughing, per-hole and "
        "per-tapped-hole seconds, load/unload per lb, rapids, spring "
        "pass, finish tiers, lathe and tabbing settings). One is fitted when at least 3 "
        "parts' estimates move 5% for a one-sigma change; one identical in effect to "
        "another is dropped.",
        "All of those are fitted together, and what is chosen is the width of their prior: "
        "how far the parts may pull them from shipped (1/8 of the Hold near shipped width "
        "up to that width, never looser: given up to 4x, it chose 4x on a shop's 40 parts "
        "and lost to the standard fit).",
        "The whole-estimate multiplier is not a candidate. A blanket factor takes up a miss "
        "before the setting for the time that is really off can: on a synthetic shop whose "
        "roughing ran 1.8x, it took 1.18x and left roughing at 1.2x, and unseen parts were "
        "estimated worse. Without it the miss has to land on a kind of time.",
        "The material factors are tied (σ = 0.05 in ln units) so they say only what tells "
        "materials apart: the family with the most parts is held at 1 and the others are "
        "measured against it, and within a family its most common material likewise. A "
        "slowdown common to every material then goes to roughing, finishing or holes rather "
        "than being spread over every material's machinability. The tie is a prior, so the "
        "hat-matrix leave-one-out stays exact. The finish and tolerance tiers are tied the "
        "same way: the most common tier stays as shipped, so a library of 63 µin parts "
        "moves finishing, not the 63 µin factor.",
        "Per-part overhead is not a candidate either: minutes added to every part alike "
        "pad the small ones and hide which kind of time is off.",
        "The width is chosen by leave-one-out cross-validation on the estimate linearised at "
        "the current answer, where it is exact and costs one small solve: e₋ᵢ = eᵢ / (1 − hᵢᵢ), "
        "h the weighted ridge hat matrix. The full nonlinear fit follows, the estimate is "
        "linearised again, and that repeats until the width settles.",
        "The whole search is then repeated with each part left out and that part estimated "
        "by the result: the honest error for a new part. The standard settings are checked "
        "the same way and shown beside it; if the deep tune does not beat them, it says to "
        "use the standard fit.",
        "The unseen errors are then examined. Patterns come first, over every part: group "
        "medians by material, process, operations, finish, tolerance, stock, fixturing, "
        "tapping and surface (Welch t ≥ 2.5 and at least 15%), and rank correlation with "
        "size, removal, hole count, area, edge length and time. Each is named with the "
        "setting that could absorb it. Then records to check: parts at least 3 robust "
        "sigmas and 50% off even against their pattern group, with where their estimate's "
        "minutes go.",
        "The same patterns are looked for at the shipped settings, before any setting "
        "moves, since a fitted setting absorbs a missing kind of time and hides its shape. "
        "With them, the Theil-Sen slope of ln measured on ln estimate (Sen's 90% "
        "interval; at least 8 parts whose estimates span 3x). Below 0.85, small parts run "
        "long and large ones short: time that does not grow with the part is longer than "
        "the estimate has it, which a fit can only absorb by stretching handling and "
        "speeding roughing. Above 1.15, cutting grows faster than the estimate.",
        "Alongside, the door-to-door time is split by kind, fitted straight to the measured "
        "times with each figure only kept non-negative (no prior, no range): milled and "
        "turned cutting and rapids, holes and tapping, and deburr as multipliers of their "
        "shipped minutes; minutes per operation; seconds per tool and per face region. "
        "Every subset of terms is solved and the best non-negative one kept, with two "
        "Huber reweightings on the relative error; 200 resamples of the parts give each "
        "figure a 90% range, which is wide where two kinds of time cannot be told apart.",
        "The time between milled operations (between_operations_min: turning the part over, "
        "clearing chips, re-clamping; once per operation after the first, 0 as shipped) is "
        "set by hand and never fitted, like every value typed into the In use column of "
        "the Shop tuning window, which writes a manual row to shop_tuning.csv.",
        "Thin milled parts take extra time per operation (thin_part_op_min, 0 as shipped, "
        "fitted): scaled by the thin area fraction, the share of the scanned surface under "
        "1/16 in (0 below 1%). On a real library the misses followed wall "
        "thickness more than anything else, and fixed time per operation explained them "
        "better on parts left out than slower cutting did. calibrate_turning (Turned cutting "
        "x) multiplies every cutting term of a turned part and only lathe parts move it, so "
        "the lathe's speed does not pull the milled roughing factor with it.",
        "STEP files written with every face as a B-spline are read as the planes, "
        "cylinders, cones, spheres and tori they are (OCCT GeomConvert_SurfToAnaSurf, "
        "0.001 mm), with neighbouring patches merged (ShapeUpgrade_UnifySameDomain); a "
        "rebuilt shape that is less valid or changes volume by more than 0.1% is dropped "
        "for the original. Records captured before this (analysis 7) whose surface is "
        "mostly spline are flagged for Refresh geometry.",
    ]))
    add("<p>On a synthetic shop with known settings, lognormal scatter of 0.2 and two bad "
        "records, fitting 35 parts and holding back 300 (8 draws), the log std dev on "
        "held-back parts was 0.33 for the standard fit and 0.25 for the deep tune, against "
        "0.23 for fitting exactly the true settings and a floor of 0.20. Choosing settings "
        "one at a time (stepwise on the same cross-validation) gave 0.28, a separate width "
        "per group of settings 0.27 (it overfits the cross-validation), and averaging over "
        "resamplings gained little and biased estimates low. Where the standard settings "
        "already described the shop, the deep tune matched them.</p>")
    add("<p>The std dev of estimate/measured is reported with its value relative to the "
        "average ratio, because an estimate that runs 40% low has its std dev shrunk by "
        "40% too and would otherwise look tighter than a tuned one.</p>")
    add("<p>An older route, <tt>calibrate</tt>, fits roughing, finishing and hole factors "
        "(measured ≈ a·roughing + b·finishing + c·holes + d) from an exported CSV with "
        "measured times filled in. It fits one finishing factor and prints it for both "
        "finishing settings; the tuning library fits them apart.</p>")

    # -- sheet metal --------------------------------------------------------------------------
    add(page_break())
    add("<h2>11. Sheet metal</h2>")
    add("<p>A <b>bend</b> is a pair of coaxial cylindrical faces whose radii differ by the "
        "thickness, tangent to the flanges they join, with the axis perpendicular to those "
        "flanges' normals, tested locally against each bend's own neighbours. Coaxial pieces "
        "split by a hole are merged first. Every other face gets a role: hole, countersink, "
        "chamfer, slot end, corner radius, cut edge, or formed (the only kind warned about, "
        "since it has no flat development).</p>")
    add(eq("BA   = θ (R + K t)            bend allowance\n"
           "OSSB = (R + t) tan(θ/2)        outside setback\n"
           "BD   = 2 OSSB − BA             bend deduction\n"
           "flat = Σ legs to tangent + Σ BA = Σ outside dimensions − Σ BD   (checked equal)"))
    add("<p><b>K is not a constant.</b> It is interpolated from the material's K-factor curve "
        "against R/t (about 0.33 at a tight radius toward a ceiling of 0.5), shifted for "
        "bottoming or coining, and can be overridden. Each bend contributes a rigid transform "
        "(translate by BA, rotate by −θ about the bend axis); both rotation signs are tried and "
        "the one that lands the child flange parallel to its parent is kept, so it cannot be "
        "backwards. The blank is turned square to its tightest bounding rectangle before "
        "anything is drawn, so preview, DXF and solid agree. A pure bend conserves volume, so "
        "the flat solid's volume is checked against the part. Outputs: DXF flat pattern, flat "
        "STEP, bend table and report.</p>")
    add("<h3>Inputs</h3>")
    add(table(["Input", "What it does"], [
        ["Units", "Millimetres or inches, for every number shown and exported (the geometry "
                  "is always held in millimetres)."],
        ["Material", "From the shared material library: density, tensile strength, minimum "
                     "bend radii (across and with the grain), the natural air-bend radius "
                     "and the K-factor curve."],
        ["K-factor", "Auto (from the curve at each bend's R/t and the method) or a fixed value; "
                     "changing it re-develops the pattern instantly."],
        ["Thickness", "Auto (measured from the part) or typed in."],
        ["Pick the sheet face", "Choose the face the pattern is developed from, when the "
                                "automatic choice is not the one wanted."],
        ["Method", "Air bending, bottoming or coining (bottoming and coining shift K up)."],
        ["Blank placement", "How the blank is oriented in the flat: square to its tightest "
                            "rectangle, long side along X, by default."],
        ["V-die", f"Auto (about 8 t under 3 mm, 10 t to 10 mm, 12 t above, snapped up to a "
                  f"standard die) or chosen."],
        ["Grain", "Grain direction, for the minimum-radius check and the blank orientation."],
        ["Press capacity", "Tonnage of the press brake, checked against each bend."],
        ["Cost per kg", "Prices the blank: blank weight x cost per kg."],
    ], widths=[20, 80]))
    add("<h3>Checks on every part</h3>")
    add(bullets([
        "<b>Minimum inside radius</b>, across and with the grain, from the material: below it "
        "the outside of the bend cracks.",
        "<b>Natural air-bend radius.</b> In air bending the die opening, not the punch, sets "
        "the radius (about 20% of the V opening, by material). When the model's radius differs "
        "by more than 25%, the warning gives the flat-length error it causes per bend and for "
        "the whole part.",
        "<b>Tonnage</b> F = 1.33 x UTS x L x t² / V per bend, using the material length of the "
        "bend line (cut-outs reduce it), against the press capacity.",
        "<b>Minimum flange</b> for the die: a flange too short falls into the V.",
        "<b>Holes near bends</b>: a hole within R + 1.5 t of a bend distorts into an oval.",
    ]))

    # -- architecture -------------------------------------------------------------------------
    add("<h2>12. Architecture and operation</h2>")
    add(table(["Area", "Design"], [
        ["Packages", "cadio (reading and writing files), classify, machining/geometry (analysis "
                     "and estimate: kernel and numpy only, no Qt), machining/ui and smt/gui "
                     "(windows), smt (sheet metal: numpy core, kernel in smt/occ)."],
        ["Processes", "Classification, analysis, re-measuring, exports and the tuning capture "
                      "run in worker processes; the window stays responsive and can cancel."],
        ["Data", "machining_rates.csv (published, sourced, derated), shop_profile.csv (shop "
                 "limits and overheads, each with its reason), materials.csv (density, sheet "
                 "properties, K curves), extrusion catalogues, settings.json (stock "
                 "allowances, fixturing standard, sheet cutoff, mesh units)."],
        ["Privacy", "No network connection after install; nothing written outside the tool's "
                    "folder except the per-user cache of extracted bodies; logs record "
                    "operations and counts, never file paths or content. The tuning library "
                    "is excluded from version control."],
        ["Quality", f"Machining self-test plus {L.tests} automated tests (geometry, estimate, "
                    "windows driven offscreen, every file format written and read back), about "
                    "98% of lines exercised; continuous integration on Windows and Linux."],
        ["Launcher", "pe.ps1: setup (pinned environment in the tool's folder), gui, classify, "
                     "sheet, convert, calibrate, tune, test."],
    ], widths=[14, 86]))

    # -- settings and commands --------------------------------------------------------------
    from partestimator.settings import Settings

    S = Settings()
    add("<h2>13. Settings and commands (as shipped)</h2>")
    add("<p><b>Settings...</b> holds what a shop sets once; saved to settings.json beside "
        "the launcher. The shipped values:</p>")
    add(table(["Setting", "Shipped", "Meaning"], [
        ["Flat sheet metal cutoff", f"{S.sheet_cutoff_in:.3f}\"",
         "A flat, uniform part at or under this is sheet metal; thicker is machined plate."],
        ["Stock allowance: length, width", f"{S.stock_length_pad_in:.3f}\", "
                                           f"{S.stock_width_pad_in:.3f}\"",
         "Added for work-holding before rounding up to the next 1/4\"."],
        ["Stock allowance: plate thickness, bar diameter",
         f"{S.stock_thickness_pad_in:.3f}\", {S.stock_diameter_pad_in:.3f}\"",
         "Added for cleanup before rounding up."],
        ["Tab milled plate parts", "On" if S.fixture_enabled else "Off",
         "Tabbed fixturing by default (each part can still be switched)."],
        ["Tabs", f"{S.tab_height_in:.3f}\" x {S.tab_width_in:.3f}\", one per "
                 f"{S.tab_spacing_in:g}\", at least {S.min_tabs}", "Tab size and spacing."],
        ["Channel width", f"{S.channel_width_1_in:.3f}\" to {S.channel_depth_1_in:g}\" deep, "
                          f"{S.channel_width_2_in:.3f}\" to {S.channel_depth_2_in:g}\", "
                          f"{S.channel_width_3_in:.3f}\" deeper", "By depth cut from one side."],
        ["Frame, vise", f"frame {S.min_frame_in:.3f}\"; grip {S.vise_grip_in:.3f}\", "
                        f"clearance {S.vise_clearance_in:.3f}\"",
         "Stock left round the channel; the clamped edge."],
        ["Stand on edge", f"from {S.vertical_min_thickness_in:.3f}\", stick-out up to "
                          f"{S.max_stickout_ratio:g}x thickness",
         "When a tabbed blank is done vertically in one operation."],
        ["Mesh units", {"ask": "Ask each time"}.get(S.mesh_units, S.mesh_units),
         "How STL, OBJ, PLY and OFF numbers are read."],
    ], widths=[30, 30, 40]))
    add("<p>The <b>Machining tab</b> inputs, per part: material, surface finish (µin Ra), "
        "tightest tolerance (recorded), operations, tapped holes (detected, editable), mill or "
        "lathe (automatic, editable), the stock (recommended, minimum, custom or extrusion; "
        "plate or bar; squared to a face or to the bar), the thin-wall threshold and scan, and "
        "the tabbed-fixturing controls (flip sides, clamped edge, channel width, tab count). "
        "Units switch between mm and inches. Results export as CSV or JSON rows.</p>")
    add(table(["Command (.\\pe.ps1 ...)", "What it does"], [
        ["gui [file]", "Open the window (optionally on a file); --gl software for PCs "
                       "without OpenGL 3.2."],
        ["classify files... [--json]", "Sheet metal or machined, with the reason."],
        ["sheet file [options]", "Flat pattern, DXF, STEP and report from the command line."],
        ["convert files... [-o out]", "Save any file the tool opens as STEP (--units, "
                                      "--faceted for meshes)."],
        ["tune [--add files] [--deep] [--save]",
         "Shop tuning: add measured parts, fit (or deep tune), save."],
        ["calibrate table.csv", "Fit the calibrate_* factors to an exported CSV."],
        ["test [-Full]", "The fast checks, or the machining self-test plus the full suite."],
        ["setup / reset", "Create, update or delete the tool's own Python environment."],
    ], widths=[30, 70]))

    # -- limitations ---------------------------------------------------------------------------
    add("<h2>14. Assumptions and limits</h2>")
    add(bullets([
        "Rates are catalogue data, derated and duty-corrected. The shipped estimate is a "
        "starting point; the tuning library makes it a shop's number.",
        "One tool set is assumed (5/8\" rougher, 1/2\" finisher, 1/2\" ball). Strategy "
        "differences (high-efficiency roughing, special tools) show up as calibration.",
        "The cusp ≈ 4 x Ra link for ball-nose finishing and the planar finish factors are "
        "rules of thumb, the loosest parts of the model.",
        "Tapped holes are inferred from diameter; a clearance hole at a tap-drill size is "
        "counted (the count is editable).",
        "Fixturing beyond the vise or tabs (special fixtures, soft jaws), and setup time, are "
        "outside the per-part figure.",
        "Meshes: faces and holes are recovered approximately; where tangent curved faces of "
        "different axes blend, some area is counted as freeform.",
        "Native CAD formats must be saved as STEP first.",
    ]))

    # -- appendix: shop profile --------------------------------------------------------------
    add(page_break())
    add("<h2>Appendix A. Shop profile (shipped values)</h2>")
    add('<p class="small">data/shop_profile.csv. Each setting can be overridden by the shop '
        'tuning. Notes shortened; the file has them in full.</p>')
    rows = []
    for key, value in L.profile.values.items():
        note = L.profile.notes.get(key, "")
        rows.append([f"<tt>{esc(key)}</tt>", f"{value:g}", esc(short_note(note))])
    add(table(["Setting", "Value", "Meaning"], rows, widths=[30, 9, 61]))

    add("<h2>Appendix B. Rate data for the worked examples</h2>")
    rrows = [[esc(row.removal_type), esc(row.operation), f"{row.published_value:g}",
              f"{row.derate:g}", f"{row.effective_value:g}", esc(row.units)]
             for row in L.table.rows if row.material == MATERIAL]
    add(f"<p>{MATERIAL}, from data/machining_rates.csv:</p>")
    add(table(["Process", "Operation", "Published", "Derate", "Used", "Units"], rrows,
              widths=[10, 30, 14, 10, 12, 24]))
    return "<html><head><style>" + CSS + "</style></head><body>" + "".join(H) + "</body></html>"


L_HAND = ("Deburring", "Tab break-off")


def num(v: float) -> str:
    """2 for a whole number, else 2 decimals."""
    return f"{int(round(v)):,}" if abs(v - round(v)) < 1e-9 else f"{v:,.2f}"


def short_note(note: str, at_least: int = 60, at_most: int = 230) -> str:
    """Whole sentences of `note`: enough to say something (a first sentence
    like "THE BIG ONE." does not), no more than about `at_most` characters."""
    out = ""
    for s in note.replace("\n", " ").split(". "):
        s = s.strip().rstrip(".")
        if not s:
            continue
        nxt = f"{out} {s}." if out else f"{s}."
        if out and len(nxt) > at_most:
            break
        out = nxt
        if len(out) >= at_least:
            break
    return out


def stock_text(s) -> str:
    """Plate T x W x L, or bar D x L, in inches."""
    if s is None:
        return ""
    if s.width_in is None:
        return f"{s.thickness_or_diameter_in:.3f}\" dia x {s.length_in:.2f}\" bar"
    return f"{s.thickness_or_diameter_in:.3f} x {s.width_in:.2f} x {s.length_in:.2f}\" plate"


def estimate_table(est) -> str:
    rows = []
    for t in est.terms:
        if t.name in L_HAND:
            continue                    # hand work: shown below, not in the cut time
        q = (f"{num(t.quantity)} {esc(t.quantity_units)}" if t.quantity else "")
        rate = (f"{t.rate:,.2f} {esc(t.rate_units)}" if t.rate else "")
        if t.limited_by:
            rate += f" ({esc(t.limited_by)})"
        rows.append([esc(t.name), q, rate, f"{t.minutes:,.2f}"])
    bold = lambda s: f"<b>{s}</b>"  # noqa: E731
    rows += [
        [bold("Cut time"), "", "", bold(f"{est.cut_minutes:,.2f}")],
        ["Rapids", "", f"{est.rapid_fraction:.0%} of cut (holes excluded)",
         f"{est.rapid_minutes:,.2f}"],
        ["Tool changes", f"{est.tool_count} tools", "", f"{est.tool_change_minutes:,.2f}"],
        [bold("Machine cycle"), "", "", bold(f"{est.machine_cycle_minutes:,.2f}")],
        ["Load / unload", f"{est.operations} operation(s)", "", f"{est.load_unload_minutes:,.2f}"],
        ["Hand work at the door", " + ".join(t.name.lower() for t in est.terms
                                             if t.name in L_HAND and t.minutes > 0),
         "", f"{est.deburr_minutes:,.2f}"],
        [bold("Door to door"), "", "", bold(f"{est.door_to_door_minutes:,.2f} min")],
    ]
    return table(["Term", "Quantity", "Rate", "Minutes"], rows, widths=[28, 22, 36, 14])


def qt_app():
    """A Qt application with real fonts. On Windows the normal platform
    (no window is shown); elsewhere without a display, offscreen, pointed at
    the system fonts -- the offscreen platform has none of its own and would
    print every glyph as a box."""
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        for d in ("/usr/share/fonts", "/usr/local/share/fonts"):
            if Path(d).is_dir():
                os.environ.setdefault("QT_QPA_FONTDIR", d)
                break
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication(sys.argv[:1])


DPI = 144
PAGE_IN = (8.5, 11.0)                  # US Letter
MARGIN_IN = (0.63, 0.55)               # left/right, top/bottom
FOOTER_IN = 0.30


def body_px() -> tuple[int, int]:
    """The text area of a page, in device pixels at DPI (footer excluded)."""
    w = (PAGE_IN[0] - 2 * MARGIN_IN[0]) * DPI
    h = (PAGE_IN[1] - 2 * MARGIN_IN[1] - FOOTER_IN) * DPI
    return int(w), int(h)


def paginate(html_text: str, device):
    """The document laid out for `device` (the PDF writer, or an image of
    the same resolution for a preview): fonts measured on the device itself,
    so what is previewed is what is printed. Returns the QTextDocument."""
    from PySide6.QtCore import QSizeF
    from PySide6.QtGui import QTextDocument

    doc = QTextDocument()
    doc.documentLayout().setPaintDevice(device)
    doc.setDocumentMargin(0)
    doc.setHtml(html_text)
    doc.setPageSize(QSizeF(*body_px()))
    return doc


def draw_page(painter, doc, i: int) -> None:
    """Page i (0-based) at the painter's origin, with its footer."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont

    w, h = body_px()
    painter.save()
    painter.translate(0, -i * h)
    doc.drawContents(painter, QRectF(0, i * h, w, h))
    painter.restore()
    font = QFont("Segoe UI")
    font.setPointSizeF(7.5)
    painter.setFont(font)
    painter.setPen(QColor("#7b8794"))
    foot = QRectF(0, h, w, FOOTER_IN * DPI)
    painter.drawText(foot, Qt.AlignLeft | Qt.AlignBottom,
                     "Part Estimator — System Specification")
    painter.drawText(foot, Qt.AlignRight | Qt.AlignBottom, f"{i + 1} / {doc.pageCount()}")


def render(html_text: str, out: Path) -> None:
    from PySide6.QtCore import QMarginsF, QSizeF
    from PySide6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter

    app = qt_app()
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = QPdfWriter(str(out))
    writer.setPageSize(QPageSize(QSizeF(*PAGE_IN), QPageSize.Inch))
    writer.setPageMargins(QMarginsF(MARGIN_IN[0] * 25.4, MARGIN_IN[1] * 25.4,
                                    MARGIN_IN[0] * 25.4, MARGIN_IN[1] * 25.4),
                          QPageLayout.Millimeter)
    writer.setResolution(DPI)
    writer.setTitle("Part Estimator - System Specification")
    writer.setCreator("tools/system_spec/build.py")
    doc = paginate(html_text, writer)
    painter = QPainter(writer)
    for i in range(doc.pageCount()):
        if i:
            writer.newPage()
        draw_page(painter, doc, i)
    painter.end()
    del app


def main() -> int:
    live = Live()
    render(build_html(live), OUT)
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
