# Part Estimator

One window for both kinds of part. Open a 3D file (STEP, IGES, STL, OBJ, ...;
see *Opening other 3D files*) and it is
classified automatically:

- **Sheet metal** opens in the sheet metal tool (formerly **SMTv13**), which
  gives you the flat pattern, bend table and DXF/STEP/report export.
- **Machined** opens in the machining estimator (formerly **STEP Estimator
  v2.5**), which gives you geometry features, stock size, cycle-time estimate
  and CSV/JSON rows.

The two tools appear as **Sheet Metal** and **Machining** tabs in one window,
with the same light theme, the same 3D viewer and the same layout (settings and
results on the left, model on the right). Every feature of both tools is still
there. Clicking the other tab while a part is open overrides the detection and
opens the same file there.

**System specification:** [PartEstimator_System_Spec.pdf](PartEstimator_System_Spec.pdf),
in this folder and under *Help* in the window, is the executive summary: what the tool does, how each stage works, and how the
cycle time is calculated, with worked examples, all with the as-shipped parameters. Its numbers are computed from
the code and data when it is built, so rebuild it after changing either:
`.\pe.ps1 py tools\system_spec\build.py`.

## What's new in 1.1

- **Material library: 59 materials**, one list shared by both tabs: aerospace
  aluminum (2024, 2219, 3003, 5052, 6061, 6063, 7050, 7075, 7475, A356), carbon,
  alloy and tool steels, 300/400-series and PH stainless, A-286, Inconel
  625/718, Hastelloy X, titanium, copper alloys and eight engineering plastics.
  See *Material library* below.
- **Turning is now priced as turning.** Before, "Lathe" only swapped in the
  lathe's horsepower and kept the milling model. See *Mill vs turn* below.
- **Round parts open as Lathe automatically**, and you can still change it.
- **One look for both tabs:** light theme, the machining tab's VTK 3D viewer
  in the Sheet Metal tab too, panels on the left, and the same view buttons
  (Iso / Top / Front / Right / Fit) and mouse controls on both.

The tool runs entirely on your computer. After the one-time install it makes
no network connection, and it writes nothing outside this folder.

---

## Getting started

Everything runs from PowerShell through one script, `pe.ps1`. It works in
Windows PowerShell 5.1 and in PowerShell 7.

1. Clone or unzip to a folder with a **short path**, such as
   `C:\Tools\PartEstimator`. The CAD kernel has deeply nested files, and
   Windows rejects paths longer than 260 characters.
2. Make sure **Python 3.12 (64-bit)** is installed. 3.11 and 3.13 also work.
3. Allow local scripts once, if you have not already:

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```

   (Or run it without changing policy:
   `powershell -ExecutionPolicy Bypass -File .\pe.ps1 ...`)
4. Set up and check:

   ```powershell
   .\pe.ps1 setup -Dev     # .venv in this folder, pinned packages, pytest
   .\pe.ps1 test -Full     # every check (about 460); expect PASS / PASS
   .\pe.ps1 gui            # open the window
   ```

   The first `setup` needs internet **once** and takes several minutes.
   After that nothing makes a network connection.

## Commands

```text
.\pe.ps1 gui [file.step] [-Wait]   open the window (detached; -Wait streams the log here; --gl)
.\pe.ps1 classify <step...>        sheet metal or machined?   --json  --cutoff IN
.\pe.ps1 sheet <step> [options]    flat pattern: DXF, STEP, report   (sheet --help)
.\pe.ps1 convert <file...> [-o out] save any 3D file the tool opens as STEP   --units  --faceted
.\pe.ps1 calibrate <csv>           fit calibration factors to measured times
.\pe.ps1 tune [--add ...] [--save]  shop tuning: fit the estimate to your measured parts
.\pe.ps1 test [pytest args]        fast tests: timing model and CLI (seconds)
.\pe.ps1 test -Full                machining self-test plus the full suite
.\pe.ps1 setup [-Dev] [-Force]     create/update .venv; -Force rebuilds from scratch
.\pe.ps1 reset                     delete .venv
.\pe.ps1 py [args]                 the venv's Python, e.g. .\pe.ps1 py -m pip list
.\pe.ps1 help
```

- Any command except `setup`, `reset` and `help` sets `.venv` up first if it is
  missing, or updates it if `requirements.txt` has changed.
- Arguments after the command go to Python untouched, and **exit codes are
  passed through**, so the script works in other scripts and CI.
- Relative paths are taken from your current directory.
- Output can be piped:

  ```powershell
  (.\pe.ps1 classify .\parts\*.step --json | ConvertFrom-Json) |
      Where-Object kind -eq machined | Select-Object file, reason
  .\pe.ps1 sheet bracket.step --material AL5052 -o out -q
  ```

  `classify` expands wildcards itself, because PowerShell passes `*.step`
  through to a native program unexpanded. Keep the parentheses around
  `... | ConvertFrom-Json`: Windows PowerShell 5.1 otherwise passes the whole
  array down the pipe as one object.

**Working inside the venv.** `setup` installs this package in editable mode,
so code changes take effect without reinstalling. It also puts a
`part-estimator` command in the venv:

```powershell
.\.venv\Scripts\Activate.ps1
part-estimator --help
part-estimator classify bracket.step --json
python -m partestimator gui bracket.step    # the same CLI
```

**Virtual machines and remote desktops.** The 3D viewer needs OpenGL 3.2.
A VM without a GPU (Hyper-V, most VDI) offers only Windows' built-in
OpenGL 1.1, which used to crash the window silently at startup. `gui` now
checks the driver first (about 0.2 s). If it is too old, the window uses the
software renderer that PySide6 already ships (`opengl32sw.dll`, Mesa
llvmpipe, OpenGL 3.3), so nothing extra is downloaded. It draws on the CPU,
so very large parts rotate less smoothly. The log says which one is in use
(`3D viewer: ...`). Override it with:

```powershell
.\pe.ps1 gui --gl software    # force the software renderer
.\pe.ps1 gui --gl hardware    # always use the graphics driver
```

**Choosing the Python.** `setup` tries `py -3.12`, then `-3.13`, then
`-3.11`, then `python` on `PATH`, and accepts only 64-bit 3.11 to 3.13. To
override it, set `$env:PE_PYTHON` or put the full path to `python.exe` in
`python-path.txt` beside `pe.ps1`.

| File | What it is |
|---|---|
| `pe.ps1` | The entry point (see above). The `PIP_*` settings it applies last only while it runs; your shell is left as it was. |
| `installed-lock.txt` | Written by the first `setup`: the exact package set that resolved. Later setups install from it. It is discarded when `requirements.txt` changes. |
| `shop\` | **Everything that is your shop's own**, in one folder: `settings.json`, the tuning library (`shop\tuning\`), the press brake punches and dies, and your custom extrusions. See *The shop folder* below. |
| `part_estimator.log` | Log of the last run (operations and counts only, no file paths). |
| `last_error.log` | Written only if the app fails to start. |

To uninstall, delete this folder.

### The shop folder

Everything the tool keeps that is yours lives in `shop\` beside the launcher:

```text
shop\
    settings.json           Settings... (units, cutoffs, allowances, fixturing,
                            press brake pairing rules)
    custom_extrusions.csv   your own extrusion profiles
    punches.csv             press brake punches  (Sheet Metal > Bends > Tooling...)
    dies.csv                press brake dies
    tuning\                 the shop tuning library (parts.csv, captured\, ...)
```

**To update, or to move to another PC, copy that one folder** into the new
copy of the tool. Nothing else the tool writes is yours: logs, scratch files
and `.venv` are rebuilt. **Settings...** shows the folder and has an **Open
folder** button. It is in `.gitignore`, so your shop's data never goes into
the repository.

**`shop_template\` in the repository** is a reference copy you can look at
(the program never reads it): header-only `punches.csv` and `dies.csv`,
`punches_example.csv` and `dies_example.csv` with filled-in rows (a straight
and a gooseneck punch, inch and metric dies), an empty `tuning\`, and a
README explaining every column. Copy it to `shop\` only for a new install
that has no shop folder yet. A test keeps its headers in step with what the
program reads.

`PE_SHOP_DIR` points the tool at a shop folder somewhere else (a network share,
say). The older `PE_SETTINGS` and `PE_TUNING_DIR` still override their own
file or folder.

**Coming from an older version.** These used to sit loose beside the launcher:
`settings.json`, `custom_extrusions.csv` and `tuning\`. The first start after
the update moves them into `shop\` and leaves `MOVED TO shop.txt` saying what
went where. Nothing is overwritten: anything already in `shop\` is kept, and
the old copy left where it was. If your tuning library had ended up one level
down (`tuning\tuning\parts.csv`, as unzipping a copied tuning folder into
`tuning\` does), that inner folder is the one moved, and a folder holding only
a `shop_start.csv` (such as `tuning\ideal_start\`) becomes the library's
starting values.

---

## How a part is classified

| The part is… | It opens as… |
|---|---|
| **Bent**, with uniform thickness | **Sheet metal**, at any thickness |
| **Flat**, with uniform thickness **at or under 0.190"** | **Sheet metal** (a laser or punch blank) |
| Flat and uniform but **thicker than 0.190"** | **Machined** (plate) |
| **Not uniform thickness** (pockets, steps, spot faces, blocks) | **Machined** |
| Several bodies in one file | You choose the body (below); the whole file is judged by its largest body |

0.190" matches the machining tool's own rule ("sheet bought to gauge, never
faced"). To change the cutoff, use **Settings…**.

**Units.** Both tabs open in the **Default units** set in *Settings… >
General*: inches as shipped, or millimeters. This applies whatever unit the
file was drawn in, so a part drawn in mm still shows in inches. Each tab can
still be switched for the part in hand: *Units* in the Sheet Metal tab's Part
Inputs (where "auto (from file)" follows the file), or the unit box on the
Machining tab.

**How uniform thickness is measured:** rays are fired straight through the
material from points spread across every face, in proportion to each face's
area. Each ray records how far it travels before leaving the part, and only
rays that leave through a face directly opposite are counted. For a part to
count as uniform:

- at least 80% of the measured area must be within ±3% of one thickness, and
- no more than 1% of it may be *thinner*.

A thinner region is a pocket, step or spot face, which marks a machined part.
Cut edges and hole walls (faces only one thickness tall) are set aside.
"Bent" means the sheet metal tool's own bend detector found a brake bend, so
detection and unfolding can't disagree.

**Files of several bodies.** An assembly exported to STEP, or a multi-body
part, holds the part you want and the bolts, fixtures and other parts round
it. Opening one lists its bodies by name (from the STEP assembly tree, so
"Bracket" and "Bolt (2)", or "Body 3" where it has none), size and volume.
Pick one to classify and estimate it on its own, as sheet metal or machined;
the biggest is preselected. Or pick *All bodies* for the whole file. A
selector beside the file name switches to another body later without
reopening. The body chosen is written to a STEP file of its own (kept in
`%LOCALAPPDATA%\PartEstimator\bodies`), so everything else (the flat
pattern, the machining analysis and Export as STEP) works on that body alone.
A mesh's separate pieces are its bodies.

The list sits beside a **3D view of every body where the file places it**, so
the part can be told from the bolts and fixtures round it by eye, not only by
size. The chosen body is solid blue and the rest are faint glass. *All bodies*
shows each in its own color, matching the swatch beside its name. Drag to turn,
wheel to zoom, and click a body to choose it. The view uses a light mesh made
while the file is read, so nothing is analyzed until you press OK.
Classification runs in a background process and usually takes well under a
second. The banner states the reason in plain words, for example *"Thickness is
not uniform: 28% of the surface is thinner than the main 0.500" wall"*.

---

## Opening other 3D files

**Open...** (or drag a file onto the window) takes two kinds of file:

| Kind | Formats | What you get |
|---|---|---|
| **Exact CAD** | STEP (`.step` `.stp`), IGES (`.iges` `.igs`), OpenCascade BREP (`.brep`) | Everything, as for STEP. An IGES of loose surfaces is stitched into a solid. |
| **Mesh** | STL, OBJ, PLY, OFF, 3MF, glTF / GLB | Viewed and estimated on the Machining tab, with faces and holes recovered approximately (below). |

A CAD system's own files (SolidWorks `.sldprt`, CATIA `.CATPart`, NX, Creo, ...)
are closed formats that nothing free can read: save them as STEP from the CAD
system first.

**Exporting.** *File > Export as STEP...* saves the open part as STEP,
whatever it was opened from. STEP is the only format written. Exact geometry
is written as it is. A mesh has no exact surfaces to give, so it is written
as AP242 *tessellated* STEP: compact (about 80 bytes a triangle), and current
CAD systems open it as a mesh or graphics body. From the command line,
`convert` does the same for many files at once. Its `--faceted` option writes
a mesh as a solid of flat faces, one per triangle, which any CAD system opens
as a solid. That costs about 5 kB a triangle, so it is limited to 50,000
triangles.

```powershell
.\pe.ps1 convert scan.stl                  # scan.step beside it
.\pe.ps1 convert parts\*.igs -o step\      # a folder of IGES to STEP
.\pe.ps1 convert old.stl --units in --faceted
```

### Mesh files

A mesh is triangles only. Size, volume, surface area, the bounding boxes,
stock, extrusion fit and tabbed fixturing are computed exactly as for STEP,
since they always came from the triangles. What needs faces is **recovered
from the triangles, approximately**:

- **Faces.** The triangles are split at sharp edges and each piece is fitted
  as a plane, cylinder, cone or round (a surface of revolution). Radii come
  from the vertices, which lie on the true surface however coarse the mesh,
  so a 24-sided hole still measures its real diameter.
- **Holes.** They go through the same hole builder as STEP: through and
  blind, flat-bottomed, counterbored, countersunk, grooves and fillets.
- **Turning.** The turned, faced and bored area for the lathe estimate, also
  about a bar axis you change.
- **Edges** for the viewer: the sharp ones.

On the test parts, every hole, its type and its diameter (within 0.02 mm)
match the STEP analysis, on fine and coarse meshes alike. Where tangent
curved faces of different axes run together (a round blending into a curved
end), part of the area is counted as freeform.

**Not available for a mesh**, since they need the exact solid: the hole
tool-access probe, the thin-wall scan, the edge-convexity measure, the fixture
STEP export, sheet metal, and the tuning library. The tuning library takes
exact files only, because it is fitted on holes and faces.

**Units.** STL, OBJ, PLY and OFF carry no units. The first time you open one,
you are asked how to read it, with the part's size shown both ways. Tick
*Always* or set *Settings > General > Mesh files* to stop being asked. 3MF and
glTF declare their own units and are not asked about.

**Size.** A mesh is analyzed at full resolution. A 450,000-triangle STL
(23 MB) takes about 10 seconds, and the window stays usable while it runs.
Compressed glTF (Draco, meshopt) is not read: export it uncompressed.

---

## Material library

Both tabs read one file, `partestimator/data/materials.csv`, so a material
has the same name and density everywhere. Machining speeds and feeds are in
`machining/data/machining_rates.csv` under the same names: ten values per
material, five for milling and five for turning.

**Picking a material.** Both tabs use the same single dropdown. Click its
arrow for a menu of **families** (Aluminum, Steel, Stainless, ...); each
opens a submenu of its **alloys**, so no list is longer than about fifteen
entries. The current alloy is ticked and its family shown in bold. Or just
type into the box (or start typing while the menu is open): matches drop
down as you type. Every word must match the name, family, ISO group or old
short key, so `7075`, `stainless 304`, `inconel 718` and `CRS` all work.
Press Enter to take the first match, or Esc to put the old value back.

| Family | Materials |
|---|---|
| Aluminum | 2024-T3, 2024-O\*, 2219-T87, 3003-H14, 5052-H32, 6061-T6, 6061-O\*, 6063-T5, 7050-T7451, 7075-T6, 7075-O\*, 7475-T7351, A356-T6 cast |
| Steel | 1008/1010 CRS, A36 HRS, galvanized\*, 1018, 1045, 12L14, 4130, 4140 annealed, 4140 pre-hard, 4340, 8620, A2, D2, H13 |
| Stainless | 301 ¼ hard\*, 303, 304, 316, 321, 410, 440C, 15-5PH H1025, 17-4PH H1150 and H900, 17-7PH Cond A\* |
| Superalloy | A-286, Inconel 625, Inconel 718 (annealed and aged), Hastelloy X |
| Titanium | CP Grade 2, Ti-6Al-4V |
| Copper | C110, C260 brass\*, C360 brass, C932 bearing bronze, C954 aluminum bronze, C172 beryllium copper |
| Plastic | Delrin, Nylon 6/6, PEEK, Ultem 1000, UHMW-PE, PTFE, polycarbonate, acrylic |

\* sheet metal only. 34 materials are available as sheet: each carries a
minimum bend radius (across and with the grain), tensile strength for press
tonnage, the natural air-bend radius coefficient and a K-factor curve.

**Where the numbers come from.** Every machining row names its source and
URL:

- Kyocera and Haas turning tables
- milling and turning speed bands and cutting-force values (*Kc*) per material
  group from a published reference table, with a separate table for nickel
  alloys
- drill-maker charts
- Boedeker for plastics
- WIDIA cutting-force data

Where I had to **derive** a value instead of reading it directly (for
example, annealed tool steel between two published bands), the row's note
starts with **DERIVED** and says how. Bend radii come from the Aircraft Spruce
aluminum tables and the ESI material guides where available; the rest are
marked *typical, verify*. Properties not checked against a specific source are
marked *typical handbook value*.

The ten SMTv13 sheet materials and the twelve v2.5 machining materials keep
their exact previous values. Old names still work everywhere: `CRS`,
`AL5052` and `Aluminum 6061` resolve to the new names in old CSV exports, the
deductions file and the command line.

---

## Mill vs turn

**What changed.** In v2.5, choosing "Lathe" only swapped in the lathe's
horsepower; the part was still priced like an end mill clearing volume. Now
the Lathe setting prices the part as a **turn-mill with live tooling** would
make it:

| Term | How it's calculated |
|---|---|
| **OD roughing** | Stock bar minus the **turned profile**, station by station along the axis. Each station gets one pass per depth of cut, and each pass runs at its own diameter at constant surface speed. As the diameter shrinks the rpm rises until it hits `lathe_max_rpm` (default 4000); below that, surface speed falls. That is why small turned parts take longer per cubic inch. Horsepower also caps the rpm. |
| **Facing** | One pass across each end, integrated from the outside in, with the same rpm limit near the center. |
| **ID boring** | Axial holes over 0.75" are drilled to 0.75" and then bored out pass by pass. |
| **Finish turning** | All turned area (OD, bores, faces) at the feed the Ra target allows: *Ra = f² / (32 × nose radius)*, with a practical factor of 1.5, capped at the catalog finishing feed. Tighter finish means slower feed. |
| **Live-tool milling** | Whatever sits inside the turned profile but isn't part of the part (flats, slots, cross features), milled by the 8 hp live tool at up to 6000 rpm, plus finishing of the non-turned faces. |
| **Holes** | Holes on the turning axis are drilled from the turret with the part spinning. Off-axis holes use the live tool. |
| Also charged | Internal grooves, part-off, C-axis indexing, turret indexing (1.5 s per tool, against 12 s for a mill tool change), lathe rapids and lathe load/unload. |

**How the turned profile is measured.** The part's largest radius is measured
at every station along the axis from the mesh, and the axis is snapped to the
real cylinder faces. On a test shaft the profile volume is within 0.05% of the
exact figure. A face counts as turned if it is a surface of revolution about
that axis, or a flat face square to it.

**Automatic choice.** A part opens as **Lathe** when its stock is round and at
least 50% of its surface is turned (`turn_auto_fraction`). The reason shows
under the Removal type box, and you can change the setting at any time.

**Example.** On a stepped test shaft (2.000" and 1.250" diameters, 3.5" long,
with a bore, a flat and a cross hole):

| Material | Turned | Milled |
|---|---|---|
| 6061 | 4.0 min | 13.7 min |
| 304 | 8.8 min | 58.8 min |

**Settings.** All lathe settings are new rows in `shop_profile.csv`: lathe and
live-tool horsepower and rpm limits, duty factors, nose radius, Ra practical
factor, bore threshold, part-off, turret and C-axis times, and lathe
load/unload. The training CSV gains turning columns
(`turned_area_fraction`, `turn_envelope_volume_in3`, …). Older rows stay
aligned, because columns are matched by name.

---

## Choosing the stock

The stock the part is cut from drives both roughing time and stock weight,
and the NC programmer may not use what the rules recommend. **Stock** in the
machining tab's **Part Inputs** sets it. The cycle time, stock weight, 3D
overlay, feature row and export all follow it at once.

| Stock type | What you set |
|---|---|
| **Plate / block** | Thickness, width, length |
| **Round bar** | Diameter, length (needs the part's cylinder fit) |
| **Extrusion profile** | A profile from the list or a size you enter, and its length |

- A new part opens on the **recommended** stock: round bar for round work,
  otherwise plate, unless an extrusion profile holds the whole part with
  less material than that plate, in which case it opens on the profile.
  The part must also reach across the profile's whole outline (within
  1/8", or 10% on a large profile, in both directions): a flat part that
  only fills one leg of an angle stays on plate. **Hex bar is never picked
  on its own**: a nearly square part fits a hex bar with less material than
  plate (plate carries a side allowance, the bar is only just big enough),
  but nobody turns a square block from hex. Choose it by hand; switching to
  Extrusion offers hex only when nothing else holds the part.
  Hover over the stock table for the rule behind the size.
- **Snap to minimum** gives the part's own bounding box, with no cleanup or
  work-holding allowance. **Snap to recommended** goes back to the rules.
- **Stock allowances** are in **Settings…**: what the recommended stock
  adds to the part before rounding up to the next 1/4".

  | Allowance | Shipped | Applies to |
  |---|---|---|
  | Length | 1.000" | Plate, round bar and extrusion length (work-holding) |
  | Width | 1.000" | Plate width (work-holding) |
  | Thickness | 0.125" | Plate thickness over the 0.190" sheet break (cleanup) |
  | Bar diameter | 0.125" | Round bar diameter (cleanup) |

  Changing one resizes the open part's stock if it was the recommended one
  (a size you typed is kept), and every part opened afterwards. Parts
  already in the tuning library keep the stock they were saved with.
- Typing any size makes it **custom**. Typing the recommended or minimum
  numbers back in is recognized as such.
- A stock too small to enclose the part is flagged in red.
- The export records which was used, in `stock_basis` (`recommended`,
  `minimum`, `custom` or `extrusion`) and `stock_profile`.
- Roughing only ever removes what the stock holds (stock − part). For
  stock that encloses the part's convex hull, which includes every
  recommended size, the estimate is exactly as before.
- With **Lathe** selected, turning is priced from a round bar: choose
  **Round bar** to set its size. Other stock types show a warning.

**Extrusions.** The profile is one dropdown, like the material. Open it for
a menu of shapes (angle, channel, I-beam, tee, rectangular or round tube,
hex bar) and aerospace standards (AND10133 to AND10141), each with its sizes
or dash numbers in a submenu. Or type into it, e.g. `angle 2 x 2` or
`AND10134-1205`. When you switch to Extrusion, the tool suggests the profile
that holds the part with the least material, from both lists (one the part
reaches across if there is one, by the same rule). Flat and
square bar are not listed: that is plate stock, so use **Plate / block**.

**Custom size.** Set **Profile** to **Custom size** to enter any size of a
shape, rather than pick one from a list. Choose the shape. Every dimension
then snaps to the smallest that holds the part: each leg as long as the
part reaches, and each wall as thin as the part allows (at least 1/32").
Adjust any dimension from there to a size you can buy. The fit, the stock
weight and the estimate follow as you type.

- On an off-center part, the snap centers the profile where it has to be.
  A tee whose flange runs 1.2" one side of the stem and 0.8" the other
  snaps to a 2.4" flange, because the die's flange is symmetric about its
  stem.
- **Snap to minimum** snaps the shape again after you have adjusted it.
- The root fillet starts at the wall thickness, up to 1/4". A rectangular
  tube's inside corners start sharp.
- An impossible size, such as a wall thicker than its flange, is flagged in
  red and not used.
- **Save to library…** keeps the size in your custom library under a name,
  to pick for other parts.
- In the tuning library, a custom size is written as its dimensions, e.g.
  `extrusion tee a=2.4 b=1.5 t=0.25 t2=0.25 fillet=0.25 @ 7`.

**Part orientation in stock.** For plate and extrusion stock, the part opens
in the smallest-volume box that fits it. On a prismatic part that box lies
flat on the part's own faces. When that is not how it will be held, press **Change part orientation…**. A small window
opens beside the 3D view:

- **Make two faces parallel.** Click a flat face of the part (it turns
  green; curved faces are refused), then the face of the stock it should lie
  against. The stock is refitted as tight as that allows, and you can click
  another pair straight away. **Start over** forgets a half-made pair.
- **Rotate part.** X, Y and Z turn the part, in degrees, about the stock's
  length, width and thickness axes (right-hand rule). The part stays put on
  screen and the stock turns round it.
- The stock's faces are named by size, so if the part is longest in the
  direction you picked, the window says the face ended up on the stock's end
  or side rather than its top.
- **Automatic** goes back to the smallest-volume box. A new part always opens on it.
  While the orientation is set by hand, *set by hand* shows beside the
  button; hover over it for what was done.
- Stock size, bounding box, weight, features and cycle time all follow the
  orientation. A custom size you typed is kept.

**Round bar orientation.** On **Round bar**, the same button sets which way
the bar runs. The automatic bar is the smallest cylinder round the part.
Click a flat face of the part, and the bar's axis is set square to it, so
that face lies parallel to the bar's ends. The bar is refitted as tight as
that allows. You can click another face straight away, and **Automatic**
goes back to the smallest bar.

- The lathe estimate is built from the profile turned about the bar's axis,
  so that profile is measured again about the new axis. This takes a few
  seconds in the background (the status bar says so), and the cycle time
  updates when it is done.
- Plate and bar keep their own orientation, so switching the stock type
  doesn't lose either one.

**AND / AMS standard extrusions.** The library holds 456 dies from the
nine Army-Navy aeronautical standards for extruded aluminum shapes. SAE's
AMS101xx standards replaced them with the same dash numbers, so the search
finds a die by either number: `AMS10134-1205` is `AND10134-1205`.

| Standard | Shape | Dies |
|---|---|---|
| AND10133 / AMS10133 | Angle, equal leg | 34 |
| AND10134 / AMS10134 | Angle, unequal leg | 57 |
| AND10135 / AMS10135 | Angle, bulb section | 17 |
| AND10136 / AMS10136 | Tee | 62 |
| AND10137 / AMS10137 | Channel | 107 |
| AND10138 / AMS10138 | Zee, equal leg | 70 |
| AND10139 / AMS10139 | Zee, unequal leg | 72 |
| AND10140 / AMS10140 | I-section | 30 |
| AND10141 / AMS10141 | Tee, bulb section | 7 |

Stock volume and weight use the area the standard lists, which includes
the radii. The drawn section includes the standard's root fillet in every
inside corner. Toe radii are left out, which costs a few thousandths of an
inch at the corners. Each row was checked
against the AND drawings posted on everyspec.com. AND10141's table is not
posted, so its seven dies come from the Aircraft Extrusion Co. catalog
(aircraftextrusion.com), with areas computed from the section. The AND
drawings are canceled: check a die against the current AMS revision before
ordering.

**Your own profiles (custom library).** Dies your shop or supplier makes
that are in neither list go in `custom_extrusions.csv`, in the shop folder.
With Extrusion selected, **Edit custom library** creates the file (with
instructions and two example rows) and opens it in your editor for .csv
files. Save it, then press **Reload**. The profiles appear first in the
picker, under *Custom library*, and the search and the suggested profile use
them too.

- One row per profile: a name, a shape and its dimensions in inches. The
  shapes and columns are those of the built-in lists, explained at the top
  of the file.
- `fillet_in` is the root fillet in the inside corners (a rectangular
  tube's inside corner radius). On shapes without a bulb, `r_in` is read as
  the fillet too. A file from an older version gains the column the first
  time you save a size to it.
- `area_in2` is optional. Give the drawing's area and stock weight uses it;
  leave it blank and the drawn section is used, fillets included.
- A row that cannot be used is skipped, and the panel says which line and
  why. A typo never stops the tool. A name that is already a built-in
  profile is refused, so a part number always means one die.
- The file is yours. It is not overwritten, is kept out of git, and like
  everything else the tool keeps, it lives in the tool folder. Copy it
  between installs to share a library.

- The profile is fitted to the part using points spread over the part's
  surface. Along each axis of the part's box, the tool tries the profile
  every way round:
  - either side up;
  - either way across the part, so the part's longer side can run along the
    profile's shorter one;
  - square to the part's box, and square to the tightest rectangle round
    the part's section.
- Each way round, the profile is slid to where it holds the most of the
  part. First the profile's flat faces are lined up with the part's flat
  faces, so an off-center tee lines its stem up with the part's stem. If
  that doesn't hold the part, a grid over every place the section can sit
  is tried, then refined.
- It counts as holding the part when 98% of the points lie inside its
  section, and the 3D view draws it in that pose.
- Of the ways that hold the part, the shortest cut wins (least material),
  then the one sharing the most faces with the part. If none holds it, the
  way that comes nearest is drawn and flagged.
- **Next fit ▸** appears when there is more than one way to hold the part.
  It steps through them, for when the programmer would hold the stock
  another way.
- **Faces left as extruded.** The part's faces that lie on the profile's
  own faces (within 0.005") come as extruded and are not finished. The
  estimate's **Left as stock** line shows their area. A face counts only
  where the whole face lies on the profile. A part with a sharp inside
  corner cut from a filleted die is machined across the fillet, so those
  faces are still finished.
- **Minimum length** is the part's length along the profile.
  **Recommended length** is that plus the length allowance (1.00" as
  shipped), rounded up to the next 1/4" (the same rule as L for plate).
- The length is editable, and the two snap buttons set it to the minimum or
  the recommended length.

The profiles are in `partestimator/machining/data/extrusions.csv`: one row
per size, with the shape and its nominal dimensions in inches (`a_in`,
`b_in`, `t_in`, `t2_in`; the file's module docstring says which is which
for each shape), plus `fillet_in`, the root fillet. Add the sizes your
suppliers stock. A row with impossible dimensions stops the tool loading
the file, so a typo cannot go unnoticed. The shipped sizes take the root
fillet as the wall thickness, which is typical of structural shapes. Check
them against your supplier's catalog.

---

## Tabbed fixturing

A shop standard for milled plate parts, so most of them need no fixture of
their own. The part is cut out of its plate with a channel round its outline
and held to the frame of left-over stock by small tabs, which are broken out
at the end.

**Two procedures**, chosen per part:

- **Vertical, one operation (3+2 machine).** The blank stands on one edge in a
  5-axis vise. Side 1 is faced down to the part, the channel is cut round the
  outline to just past the middle, and the side-1 features are machined. The
  blank turns 180° and side 2 gets the same. The two channel cuts meet,
  leaving the tabs holding the part.
- **Flat, two operations.** For plate under the minimum thickness, or sticking
  out of the jaws more than the set multiple of its thickness (tall, thin
  plate chatters on edge). Op 1 faces the top, cuts the channel down to the
  part's bottom and machines the top; the layer under the part stays as a
  floor. Op 2 is flipped and faces the floor off; the tabs hold the part.
  Sheet bought at the part's thickness has no floor,
  so it is one operation with the channel cut through (on a spoilboard).

The channel's outer edge is the part's outline seen from above, offset by the
channel width: straight edges stay straight, arcs stay true arcs (from the
part's own curved edges, not the display mesh), and outside corners are
rounded at the channel width. It is within 0.0005" of the exact offset.

The part is centered in its stock. The recommended plate grows, to the next
1/4", wherever it has to so a frame of at least the set width stands outside
the channel; standing in the vise, the clamped edge also gets the vise's grip
plus clearance for the holder. A size you type is kept, with a warning if
its frame is too thin.

**Tabs** go one per tab spacing of outline (at least the minimum), spread
evenly round it and kept clear of sharp corners; curved edges take tabs as
well as flat ones. Each tab finds its own height. The part is probed from
the channel at a stack of heights and across the tab's width, and the tab
goes in the middle of the longest stretch where the part's wall reaches the
outline. On a contoured edge that is wherever the part is widest; past a
groove or a hole drilled into the edge, it moves above or below it. Where
the wall never quite reaches the outline, the tab reaches in to the nearest
surface (up to 0.5"). Its end must always sit in solid part, never in a hole
or a pocket. Spots needing less reach are preferred. The channel width (the
profiling cutter) comes from a table by the depth cut from one side.

**In the Machining tab**, Part Inputs > **Fixturing** shows the procedure and
why, and draws the channel and tabs in orange with the stock. A part can be
taken off tabs there, its sides flipped, the vise put on another edge (a
long edge keeps the stick-out lowest), and the channel width or tab count
set by hand. Unchecked, only the checkbox shows; for lathe work, round bar
and extrusions, which are never tabbed, the section is hidden. A tabbed
part's **Operations** start at its procedure's count (one standing in the
vise, two flat, filled in again when the procedure changes) and can be
changed like any other part's.

**Export fixture STEP…** writes one STEP file holding, overlaid:

| Body | Vertical | Flat |
|---|---|---|
| `Stock` | the blank | the blank |
| `After side 1` / `After op 1` | side 1 faced, channel to the middle, side-1 half machined | top faced, channel to the part's bottom, floor still on |
| `After side 2` / `After op 2` | the part held in its frame by the tabs | the same, floor faced off |
| `Part` | the finished part | the finished part |

They are in millimeters, in the stock's frame: origin at the stock corner on
the clamped edge (flat: the bottom front-left corner), X along the clamped
edge, Y up out of the jaws, Z out of side 1. Each body is named and
colored. If a tab does not join the part, the export says which.

**The estimate** follows the procedure:
- roughing is only the facing, the channel and what lies inside it (the
  frame stays on);
- the channel ring is charged at `fixture_channel_mrr_fraction` of the open
  rate (a slotting cutter);
- breaking out each tab costs `tab_breakoff_s` of hand work;
- the vertical procedure adds a `fixture_turn_s` turn between sides.

All three are rows in `shop_profile.csv`, and the tuning library records
each part's layout so its estimate matches the window's.

**Settings… > Tabbed fixturing** holds the standard:

| Setting | Shipped |
|---|---|
| Tab milled plate parts by default (each part can still be ticked or unticked) | off |
| Tab height / width | 0.060" / 0.250" |
| One tab per / at least | 4" of outline / 3 |
| Channel width, cut from one side up to 0.50" / 1.00" / deeper | 0.250" / 0.375" / 0.500" |
| Frame outside the channel, at least | 0.250" |
| Vise grip / clearance above the jaws | 0.188" / 0.375" |
| Stand on edge from (thickness) | 0.250" |
| Stick-out above the jaws, at most | 10 x thickness |

## Shop tuning: fitting the estimate to your own parts

The cycle-time estimate is built from published cutting data, so out of the
box it is not your shop's number. Shop tuning closes the gap: keep a library
of parts you have run and timed, and the tool fits a few shop settings until
its estimates match them.

**What is kept: the geometry the estimate uses, not the STEP files.** When a
part is added, it is analyzed once and everything the cycle-time estimate
reads from it is captured: the feature vector (volumes, areas by surface
type, edge lengths, radii, thin-wall share and so on), every hole (diameter,
depth, axis) and, for round parts, the turning profile. That is about 12 KB of
JSON per part. The library never needs the model again, so the STEP file can
move or be deleted. Its path is noted only so **Open in Machining tab** can
show the part again while the file is still there.

The part's inputs stay editable after capture: material, process, finish,
operations, tapped holes and the stock. They are applied to the captured
geometry on every estimate, and give the same number the Machining tab
shows.

**Where it lives.** In the shop folder, in `shop\tuning\` (the tool writes
nothing outside its folder). It is in `.gitignore`, so your shop's data never
goes into the repository:

```text
shop\tuning\
    parts.csv          the library: one row per part (edit it in Excel too)
    captured\<id>.json each part's captured geometry
    shop_tuning.csv    the adjustments in use, laid over shop_profile.csv
    shop_start.csv     your starting values, in place of the shipped ones
    last_fit.json      a summary of that fit
    README.txt         what every column means
```

**Moving to a new version.** Unzip the new version beside the old one (for
example, both in the same Downloads or Tools folder) and open Shop tuning.
While its library is empty, the Parts tab finds the older copy's library and
offers it: click **Import it**. A library kept anywhere else comes in with
**Import library…** (pick its `tuning` folder), or
`.\pe.ps1 tune --import <folder>`.
- Each part comes with its inputs, measured time and captured geometry.
- A part you already have (the same STEP file) is kept as yours is, so
  importing again, or a colleague's library, merges.
- The tuning comes too when yours has none, so estimates carry on where they
  were. Otherwise only its hand-set rows come across: fitted values belong to
  the library they were fitted on, so fit again after merging.

**Parts captured by an older version.** A part's captured geometry is what
the analysis read when it was added. When the analysis learns something new
(tool access, the planar and curved split, small detail, faces left as stock),
older records still estimate,
but not the way a part added today would.
- The Parts tab marks them "captured by an older version".
- **Refresh geometry** (or `.\pe.ps1 tune --refresh`) captures them again
  from their STEP files with today's analysis. It keeps everything you
  entered: material, stock, operations and measured time.
- With rows selected, it refreshes just those.
- A part whose STEP file has gone or changed is left as it was, and the
  window says which.

To share one library between the people in a shop, set the environment
variable `PE_TUNING_DIR` to a shared folder.

**Copying out.** Every table in Shop tuning copies like a spreadsheet:
- drag across cells, Shift-click or Ctrl-click to select them;
- press Ctrl+C, or right-click for **Copy**, **Copy with headers** or
  **Select all**;
- the block pastes into Excel as the same block of cells. For example, the
  Estimate column, or part names, measured times and estimates side by side.

**Building the library (about 50 parts is a good target).** There are three
ways, and you can mix them:

1. **One at a time, set up properly.** Open the part, set the material,
   finish, operations, tapped holes and the stock (orientation and extrusions
   included) as it was really run. Then choose
   **Cycle Time > Shop tuning > Save this part to the tuning library…** and
   type the measured time.
2. **A batch.** Open **File > Shop tuning…** (or the same menu) and use
   **Add STEP files…**. The files are analyzed in the background, a few at a
   time, and captured. Each one starts with the material, finish and
   operations now set in the Machining tab and the stock the Machining tab
   would choose. Fill in the measured time and anything that differs in the
   table.
3. **In Excel.** Edit `parts.csv` and press **Reload**. Leave the `id`
   column alone, because it links the row to its captured geometry.

Stock is edited in the table or the CSV. Sizes are in inches, and fractions
like `1-1/4` are fine:

```text
plate 1 x 4 x 6                     thickness x width x length
round 2 x 6                         diameter x length
extrusion AND10133-2004 @ 6.5       profile @ length (or e.g. Angle 2 x 2 x 1/4 @ 12)
extrusion tee a=2.4 b=1.5 t=0.25 t2=0.25 fillet=0.25 @ 7     a size entered by hand
```

**What to enter as the measured time:** door-to-door minutes **per part**,
covering every operation, load/unload and deburring at the machine. Leave out
the batch setup (divide it out, or leave it off).

**Fitting.** The **Tune** tab lists the settings that can be fitted. Ticked
by default are the cutting multipliers: roughing, finishing and hole time.
**Finishing** is one factor for every finishing pass: flat floors and walls
with the 1/2" end mill, ball-nose finishing of curved and freeform faces,
fillets and rounds, the spring pass. (Flat-tool and ball-nose finishing were
once fitted apart; on real parts they split each other's error, and one
factor estimated better.) Handling (tool change, load/unload) can be ticked,
but is better timed at the machine and set by hand: fitted, it takes up
whatever else the parts miss. Each fit step re-runs the full estimate on every
part's captured geometry, so a setting is set by the parts that use it:
hole-heavy parts move the hole multiplier.
Hole walls are timed by the hole term, not finished as curved surface.

**Tool access.** Every analysis simulates the end mills from the stock's top
and bottom (and its sides, for what those cannot reach) on a height map of the
part, about 0.4 mm a cell. It decides which tool finishes each face: the 1/2"
finisher, a 1/4" or 1/8" end mill where it does not fit (tight corners,
narrow slots), a long-reach tool deeper than 3 diameters, or the ball nose.
Curved faces whose axis runs along the spindle (corner radii, round bosses and
pockets) are profiled with the end mill like straight walls; only the other
curved faces go to the ball. A sharp inside corner drawn in the model is taken
as cut at the finisher's own radius, not as small-tool work; a radius the model
does draw, tighter than the tool, needs the smaller tool. Area reachable only from a side of the stock
raises a warning (it needs a side setup).

**Walls, floors and facing.** Flat-tool finishing is priced three ways,
from the tool-access simulation:
- **Walls** (flat ones, and curves along the spindle) are profiled with the
  side of the 1/2" end mill: one pass along each wall's length per inch of its
  height, at the finisher's feed (Finishing, walls). Priced by area at a
  floor's stepover, a 2" wall was charged six passes where it takes two, and a
  0.1" one a third of the one it takes; larger parts, with taller walls, came
  out too long.
- **The top and bottom**, where machined (not left as stock), with a 2" face
  mill (`face_mill_dia_in`, `face_mill_inserts`), which adds one tool
  (Finishing, facing).
- **Other floors** by area at the end mill's stepover, as before.

Set `wall_by_pass_enabled` to 0 to price it all by area again, or
`face_mill_dia_in` to 0 to finish the top and bottom with the end mill. Parts
in the tuning library need **Refresh geometry** to measure walls and facing.

**Holes**: every tool that visits a hole (the drill, the spot drill, the
chamfer tool) makes its own move to it, down to the clearance plane and back
out, and is charged for it; it used to be once per hole.

**Fillets and edge rounds** up to 1/4" radius that no end mill profiles as a
wall are edges, not surfaces. A fillet between a floor and a wall is left by
the corner radius of the end mill in the same passes, and an edge round takes
one pass of a corner-rounding tool, which adds one tool. Each is priced as one
pass along its length at the finisher's feed, under flat-tool finishing. They
used to be scalloped with a small ball over their whole area, which cost
minutes per part on nearly every part. Set `blend_by_edge_enabled` to 0 in
the shop profile to price them that way again. Parts in the tuning library
need **Refresh geometry** to measure them. **Detailed cycle time**, under the
breakdown, runs the simulation again on a finer grid (about 0.15 mm); turning
the part in its stock runs it again too. Mesh files are split by surface type
only.
**Hold near shipped** (beside Fit; `tune --hold`) sets how firmly every
setting is held to its shipped value. A move of 1.5x (Normal, the default),
3x (Loose) or 1.2x (Firm) costs as much as one part being 25% off. Each
setting pays for its own move whichever way it goes, squared, so two
settings pulled to opposite ends both pay, and a change is spread over
several small moves rather than one setting run to its limit. Loose was the
only level before: on 40 parts a slight preference in the data was enough to
run paired settings to opposite ends of their ranges. Firmer holds give up a
little fit for settings that stay near shipped; with noise-free parts, a
tool change truly 2x the shipped one comes out about 1.4x at Normal.
Settings fitted in their own units from 0 (the detail seconds) keep their
own width at every level: a ratio says nothing about them.

Press **Fit** to see:

- the error before (shipped values) and after (tuned);
- **away from shipped**: how far the fitted multipliers moved, direction
  ignored (0.5x and 2x both count as 2x): typically (root mean square) and
  at most, with which setting;
- the error **on parts the fit did not see**. Each part is estimated by a fit
  that left it out, which is the honest figure for a new part;
- each setting's fitted value and how tightly your parts pin it;
- the parts still far off, which usually means a wrong input or a measured
  time that included setup.

Press **Save tuning** to use the values. Every estimate then uses them, and
the Cycle Time panel says so. **Back to shipped values** undoes it. The fit
always starts from the shipped values, so re-fitting after adding parts gives
a fresh answer rather than compounding the last one.

**Make these the starting values** moves the saved tuning into
`shop_start.csv`, in your tuning folder. Estimates do not change, but from
then on every fit holds each setting near your shop's value instead of the
published one, and the table's Shipped column becomes Start. Use it once a
fit is one you trust: a shop that roughs 1.5x slower than the published
rates no longer has a firm hold pulling it back toward 1.0 on every fit.
Starting values are not hand-set: the fits still move them, only near
where they start. On a real library of 37 parts, a firm fit from the
starting values moved no setting more than 1.05x, with the same 17%
typical error on unseen parts as the fit they came from. The shipped
values themselves stay as published. **Back to shipped values** asks
whether to forget the starting values too.

**Load starting values...** takes the starting values from a file made
elsewhere: another machine's `shop_start.csv`, or values worked out from a
library. The file is `key,value` rows (`source` and `notes` columns
optional), one per shop_profile setting; an unknown setting or a value out
of range refuses the whole file. Loading replaces the starting values and
clears the saved fit, which was fitted from the old ones. If any of the
file's settings are also set by hand, you are asked whether the file's
values replace them (a hand-set value would otherwise win).

How the fit works:

- It compares estimate and measured time as ratios, so a 2-minute part counts
  as much as a 2-hour one.
- It uses a soft loss, so one bad record cannot drag it.
- It keeps each setting near its shipped value unless your parts give a reason
  to move it. A setting your parts say nothing about (lathe settings with no
  lathe parts) stays put.
- It keeps every setting inside a realistic range: tool change 3 to 30 s,
  mill load/unload 0.2 to 3 min, per-part overhead up to 5 min, Whole
  estimate × 0.67 to 1.5, the cutting multipliers 0.33 to 3, and so on (the
  setting's tooltip in the Tune tab gives its range). Parts that run longer
  than the model says otherwise push the handling settings and the whole-estimate
  factor to values no machine takes. A setting that ends at the edge of its
  range is marked in amber, and the report warns: the parts need time the
  settings cannot honestly explain, so check the measured times (per part,
  batch setup left out) and the parts furthest off.
- A setting you have timed yourself: double-click its **In use** cell in the
  Shop tuning window and type the value (clear the cell to take it away). It
  goes in `shop_tuning.csv` with the source `manual`
  (`tool_change_s,8,manual,timed at the VF-2`), which you can also edit by
  hand. The fit holds it at that value and fits the others around it.

**Deep tune.** With 30-odd parts, ticking more settings in Fit does not simply
help: each one fitted freely is another way to chase the noise in a few parts,
and the next part's estimate gets worse even as the fitted parts look better.
**Deep tune** settles this by how well the result estimates parts it has not
seen:

1. It fits every setting your parts can inform, meaning settings that move at
   least 3 parts' estimates by 5% or more. Beyond the standard ones, these
   include:
   - machinability per material family, and per material once it has 3 parts;
   - tolerance factors;
   - pocket against open roughing;
   - per-hole positioning and per tapped hole;
   - load/unload by weight, rapids, spring pass, the finish tiers and more.
2. It chooses how firmly to hold them to their shipped values (the width of
   the prior) by leave-one-out cross-validation on a linearized estimate,
   from 1/8 of the Hold near shipped width up to that width, never looser
   (it once chose 4x looser, next to no hold, and lost to the standard Fit).
   The cross-validation is exact on that model and cheap, so every width can
   be tried.

   It never fits **Whole estimate ×**. A blanket factor takes up a miss
   before the setting for the time that is really off can, so it hides where
   the error is. On a test shop whose roughing ran 1.8× slow, a blanket factor
   took 1.18× and left roughing at only 1.2×, and parts the fit had not seen
   were estimated worse. Without it, the miss has to land on a kind of time:
   roughing, finishing, holes, tool changes, a material.

   The material factors are kept to what tells materials apart. Your most
   common material family is the reference, held at 1, and the others are
   measured against it (within a family, likewise its most common material).
   A slowdown shared by every material then shows up as roughing or
   finishing time, not as every material being "harder".

   The finish and tolerance tiers work the same way. When most of your parts
   are 63 µin, the 63 µin factor stays as shipped and finishing carries the
   level; the 32 and 16 µin factors say what a finer finish adds.

   It never fits **Per-part overhead** either: minutes added to every part
   alike pad the small parts and hide which kind of time is off. If your
   shop has a real fixed overhead (inspection, marking), time it and set it
   by hand in `shop_tuning.csv`.
3. It repeats the whole search 35 times, each time with one part left out,
   and estimates that part with the result. The standard settings get the
   same check, and the window shows both figures side by side. If the deep
   tune did not beat the standard settings, it says to use Fit.
4. It reports what is still off:
   - **at the shipped settings**, before any setting moves: whether the
     measured times span less or more than the estimates (the slope of
     ln measured on ln estimate, 1 when they agree). Below 1, small parts
     run long and large ones short: time that does not grow with the part
     (handling, or something not modeled) is longer than the estimate
     has it, or large parts cut faster. No setting models that, so the
     fit stretches load/unload, tool changes, deburr and hole cycles to
     the tops of their ranges and speeds roughing up. Time the handling
     with a stopwatch and set it by hand; what is left is what is missing.
     The other patterns are checked here too, before the fit hides them.
     Then **where the door-to-door time goes**: each kind of time fitted
     straight to the measured times with no shipped value or range to hold
     it (milled and turned cutting x, holes x, deburr x, minutes per
     operation, seconds per tool and per face region), each with a 90%
     range from resampling the parts. A per-operation time far above your
     load and unload is probing, cleaning, measuring or waiting; a per-tool
     time far above your tool change is approach, entry and retract. A wide
     range means the parts cannot tell that kind of time from the others;
     time per tool and time per operation are rarely told apart (both
     come with each operation), so the split is refit with the tool
     change held as it is. **Use split as hand settings...** sets that
     per-operation time as load/unload, mill and lathe, by hand (you tick
     which); every fit then holds it. Time the tool change first;
   - **records to check**: parts far outside the rest even against similar
     parts, with where their estimate's minutes go and what to look at;
   - **patterns**: errors that follow material, tolerance, operations,
     finish, size, hole count and so on, with the setting that would absorb
     each one, or a note that nothing models it yet.

It takes a few minutes for 35 parts. On a synthetic shop with known settings,
noise and bad records (35 parts fitted, 300 held back), it cut the log std dev
on held-back parts from 0.33 (standard Fit) to 0.25:
- fitting exactly the true settings gave 0.23;
- the noise floor was 0.20;
- where the standard settings already described the shop, it matched them.

**Material and tolerance.** `machinability_<family>` in `shop_profile.csv`
multiplies every cutting term (roughing, finishing, holes, tapping; milled and
turned) for that family. Handling, tool changes and hand work are not scaled.
It is 1.0 as shipped, and the deep tune fits it. `tolerance_factor_002in`,
`_001in` and `_0005in` multiply finishing, the spring pass and holes for parts
whose tightest tolerance is that tight or tighter. They need the tolerance
filled in: the **Tol. in** column in the Parts tab, and **Tightest
tolerance** in the Machining tab. `part_overhead_min` adds fixed minutes per
part (inspection, marking) once, whatever the operation count.

**Between operations.** `between_operations_min` (Between operations, mill)
is the time at the machine between one milled operation and the next,
beyond load/unload: turning the part over, blowing out the chips,
re-clamping, re-indicating. It is charged once per operation after the
first, so a one-op part gets none and a three-op part gets it twice. It is
0 as shipped. Set it by hand from your own practice; the deep tune never
fits it. Left at 0 when your measured times include it, the fits take it up
as slow tool changes and load/unload (a two-op part has twice of both) and
quick cutting, and the time split shows a large per-tool time.

**Load / unload** (`load_unload_base_min` for the mill, per operation, and
`lathe_load_unload_min`) is set by hand only, like the time between
operations: double-click its In use cell. Neither Fit nor Deep tune moves
it, and it cannot be ticked. Fitted, it took up whatever time does not grow
with the part, whichever kind it really was.

**Thin parts.** `thin_part_op_min` (Thin part, per operation) is the extra
time a milled part with thin walls or floors takes in each operation: soft
jaws or a vacuum plate, light step-downs, chatter, checking it has not
moved. It is scaled by the part's thin area fraction, the share of the
scanned surface under 1/16" that the part diagnostic reports: none below
1%, so a part the diagnostic shows no thin area for is never charged, and
a part with 40% of its area thin gets 40% of the figure. It is 0 as shipped and
ticked for the standard Fit. On a real library of 30 milled parts the
misses followed wall thickness more than anything else (parts under 0.2"
ran 1.5 to 2.8 times their estimate), and fixed time per operation
explained it better on parts left out than slower cutting did.

**Turned cutting.** `calibrate_turning` (Turned cutting x) multiplies every
cutting term of a turned part: turning, live-tool work, holes, grooves and
part-off, but not deburring or load/unload. Only lathe parts can move it,
so a lathe that runs slower than the published rates no longer pulls
Roughing time x up for the milled parts too. Ticked for the standard Fit.

**Spline-only STEP files.** Some CAD systems, and some export settings,
write every face as a B-spline, the flat ones included. Read as they are,
such a part has no planar faces and no holes: its whole surface is priced
as ball-nose surfacing. Each spline face is now tested against the planes,
cylinders, cones, spheres and tori; one that matches to within 0.001 mm is
read as that surface, and neighboring patches of the same surface are
merged. A file with no spline faces is untouched, and a real freeform face
stays freeform. Library records captured before this (analysis version 7)
whose surface is mostly spline are marked in the Parts tab and flagged by
the deep tune: select them and press Refresh geometry.

**Small detail.** Finishing is priced by area, which assumes every pass
sweeps a full stepover. A face narrower than that still takes a pass along
its whole length and a move in and out. So a hundred 0.01" steps cost far
more than one 1" step of the same area. The **Finishing, detail** term
charges for it:
- `detail_edge_s_per_in`: seconds per inch of sharp edge. Tangent edges
  don't count, since there is no corner to trace.
- `detail_face_s`: seconds per face region. Faces joined across tangent
  edges, such as a wall and the fillets blending into it, count as one.
- Hole faces and their edges are left out, because the hole term already
  times them.

Both rates are 0 as shipped. The deep tune fits them when your detailed
parts run long. It can only learn them from parts captured by this version,
so press **Refresh geometry** on the library first.

**Faces left as stock.** A face that is the stock's own surface isn't cut,
so it gets no finishing:
- a part the same thickness as the plate it is cut from (top and bottom);
- sheet, which is bought to gauge;
- a ring or shaft with the same OD as its bar.

A side counts when the stock is no more than 0.005" over the part there.
On an extrusion, the faces the part shares with the profile count (see
*Faces left as extruded* under Stock).
This works with a **Minimum** or **Custom** stock size. The **Recommended**
stock adds cleanup on every side, so with it every face is still finished.
The estimate shows a **Left as stock** line with the area it skipped.
Roughing already took no time there, since nothing is removed. Edges still
count for deburring.

On the lathe this works for parts already in your library. Milled parts in
the library need **Refresh geometry** first, because the analysis now records
where the part's outer faces lie. A part on an extrusion shows as captured by
an older version until it is refreshed, which measures its faces in its own
profile.

**Reading the std dev.** The std dev of estimate/measured shrinks when the
estimate runs low. An estimate 40% low has its std dev cut by 40% along with
it, so it can look tighter than a tuned one. The window therefore also gives
it **relative** to the average (std dev ÷ average estimate/measured).
Compare that figure, or the error on unseen parts, between fits.

**From the command line:**

```powershell
.\pe.ps1 tune --add .\jobs\*.step --material "Aluminum 6061-T6" --operations 2
# ...fill in measured_min in shop\tuning\parts.csv...
.\pe.ps1 tune            # fit and report (nothing saved)
.\pe.ps1 tune --save     # the same, and use the result
.\pe.ps1 tune --deep --save   # the deep tune, and use the result
```

`shop_tuning.csv` also takes your own rows for any `shop_profile.csv` key,
such as `spindle_hp` or `operations`. Mark them `manual`. They survive tool
updates, unlike edits to the shipped file, and the fit is done on top of them.

---

## Sheet metal: stock and machining the flat

**Stock.** The Sheet Metal tab shows stock the way the Machining tab does.
*Part Inputs* has the sheet's OD/ST, W and L (inches), opening on the
recommended size, with **Snap to recommended**, **Snap to minimum**, or any
size typed in. The recommended sheet is the flat blank plus the work-holding
allowances on W and L (Settings…), rounded up to the next 1/4", at the
sheet's own thickness. The **Stock Size** box under the flat pattern is a
table: select the cells and press Ctrl+C, or use **Copy row** / **Copy with
header**, to paste into Excel as three cells. The stock volume and weight
are shown below it. In the 3D view the flat sits in its stock, a translucent
blue sheet centered on the blank and labeled with its size. That is on by
default. As on the Machining tab, the ticks under the view switch **Stock
size** and **Bounding box** (the blank's own box, gray) on and off.

**Machine flat…** (next to Export) makes the flat pattern a part to machine.
Give it the **minimum cut radius** (the radius of the smallest cutter, 1/16"
for a 1/8" end mill) and where to save the STEP. Every inside corner that
cutter cannot reach gets an **obround dogbone relief cut into the part**:
the cutter runs on along the corner's bisector until its edge touches the
corner, so the corner is cut clean and the extra cut lies inside the flat,
where nothing mates with it. The relief is the slot the cutter sweeps, one
cutter wide; the sharper the corner, the longer the slot. Inside fillets
smaller than the cutter are relieved the same way. A slot or notch narrower
than the cutter can't be relieved and is listed in the Log, and holes
smaller than the cutter are left to be drilled. The file then opens on the
**Machining** tab, in the same material.

## Sheet metal DXF: what changed

The DXF contains **the flat pattern, the bend lines, one note per bend line
and the drawing layers**, and it is **always in inches**.

| Layer | Contents | Line type |
|---|---|---|
| `OUTLINE` | Outer profile | Continuous |
| `HOLES` | Every internal cutout | Continuous |
| `BEND` | Every bend centerline | **Up = `DASHED`, Down = `PHANTOM`** |
| `BEND_NOTES` | One `TEXT` per bend line, e.g. `UP 90° R0.062 [P-1/16 / V0.50]` | -- |
| `FLANGE_DIMS` | True `DIMENSION` entities. Bends square to the blank's sides: a chain, edge to bend line to bend line to edge, square to them, plus the overall length; each end is the edge of the flange across from the outermost bend. Bends at any other angle: one dimension each, from the bend line to the nearest parallel edge on the flange's side, beside that flange. Rows are spaced for the text, and a value too wide for its gap moves out a row | -- |
| `TOOL_SECTIONS` | A to-scale side view of each press brake setup (die, sheet at the formed angle, punch), under the flat, with its setup letter, punch, die and bends | Continuous |

The note gives the direction, the angle, the inside radius the bend is formed
at and the tool that forms it (`[CAD]` at the modeled radius, `[MANUAL]` for
a radius typed in by hand); see *Sheet metal: bend tooling* below. Every
layer past `BEND` is its own layer, so a nesting package (or you, in CAD) can
drop it without touching the profile or the bend lines. **Settings > Sheet
metal DXF** turns the two drawing layers off for a file that goes straight to
nesting software that imports every layer. Lines and arcs are written as true
`LINE` / `ARC` / `CIRCLE` entities.

**About the oversized DXFs.** The geometry numbers in the old files were
correct: on test parts the outline read back at exactly the blank size. What
was wrong was the file *around* the geometry:

- It was created by `ezdxf` as a **meters** drawing, with metric text styles,
  dimension styles, line types and paper layout. Only afterwards was the unit
  header switched to inches.
- Its header extents were left at the ±1e20 placeholders.
- It carried text notes.

That mismatch is the most likely reason SolidWorks and eDrawings scaled it
wrongly. The file is now built as an inch drawing from the start, with real
extents and nothing else in it.

I could not open a file in SolidWorks from here. **Please check the first DXF
you export.** In eDrawings, use Measure on a known edge.

`tests/test_dxf_scale.py` reopens every exported DXF and checks it against
the developed blank:

- units are inches
- the outline extents match the blank to 0.0001"
- hole diameters and positions are correct
- bend line lengths are correct
- up and down bends use different line types
- the only text is one bend note per bend line, on `BEND_NOTES`

`tests/test_drawing.py` checks the drawing layers: the chain dimensions add
up to the overall length, which is the blank length, and the profile's
extents are unchanged by them.

## Sheet metal: bend tooling

Each bend can be formed at the radius your own tooling gives, not just the
radius in the model. The **Bends** tab has a **Tooling** and an **Actual R**
column for every bend.

- **Punches and dies are kept separately**, because a punch is not tied to
  one die: the program pairs them for each bend. Both files are in the shop
  folder and start empty; edit them in Excel or with **Tooling...** on the
  Bends tab.

  | File | Columns |
  |---|---|
  | `shop\punches.csv` | `name, tip_radius, angle, max_tons_per_ft, units, notes, height, style, relief, sections, horn` |
  | `shop\dies.csv` | `name, v_opening, angle, max_tons_per_ft, units, notes, width, height, sections` |

  `units` (`in` or `mm`) covers that row's lengths and its rating: tons per
  foot on an inch row, metric tons per meter on a millimeter row. A blank `angle`
  is 88°; a blank `max_tons_per_ft` is not checked. The last columns are the
  tools' shape, for the bend sequence's collision check, and may be left
  blank: punch `height` (tip to holder, 4 in standard), `style` (`straight`
  or `gooseneck`) and `relief` (how far a gooseneck's neck is set back from
  the tip line, 2 in standard); die `width` (standard: V + 1 in, at least
  1.6 V) and `height` (2.5 in standard). Files from before these columns load
  as they are.
- **Sections: the lengths on your rack.** `sections` lists the pieces of
  that punch or die you own, in the row's units, separated by spaces: a
  length, `xN` for N of them, and `L` / `R` for a horn (ear) piece at the
  operator's left / right end of a punch -- for example
  `25x2 30 35 40 45 50 100 100L 100R 200 300 500`. A solid tool is one
  length (`48`); blank means it can be made up to any length. A punch's
  `horn` is how far a horn piece's nose reaches past its body (40 mm when
  blank). The bend sequence builds every setup from these pieces -- see
  *Setups on the bed* below.
- **The radius a pair forms** is worked out, not typed in. Air bending gives
  the larger of the punch tip radius and the material's natural air-bend
  radius for the die's V-opening; bottoming and coining give the punch
  radius. So the same pair forms a different radius in a different material.
- **A pair suits a bend** when the punch angle is no more than the die angle;
  the V-opening is 6t to 12t for the sheet thickness; the die is tighter
  than the bend's included angle by at least the bend's springback (see
  *Springback* below); the force per foot is
  within the punch's and the die's ratings, where given; and each flange is
  long enough to still sit on the die shoulders at the bottom of the stroke:
  0.65 x V for a square bend, more for a sharper one, since each flange leans
  further into the V (0.65 V x sin 45° / sin(included / 2): 0.92 V at 60°
  included, 1.78 V at 30°). The V range, the preferred V (8t)
  and springback are in **Settings**.
- **Pairs that form a bend but should not be chosen** are never picked
  automatically, and are a caution on the Notes tab if you pick one:
  - **a sharp tip** in air bending: a punch tip under 0.63 x t (**Settings >
    Sharpest punch tip**) creases the inside of the bend instead of letting
    the radius form, so the radius and angle vary;
  - **acute tooling** (a 30°, 45° or 60° punch or die) on a bend that
    standard 75-90° tooling can reach. Acute tooling is picked for bends
    sharper than that.

  They stay in the Tooling list, marked "(sharp tip)" or "(acute)".
- **When a part opens,** each bend is put on the best pair within the match
  tolerance of its CAD radius (**Settings > Bend radius match tolerance**,
  0.030 in by default), that forms the radius the way **Settings > Radius
  from** asks (below), judged in this order:
  1. the closest radius;
  2. **the fewest risks:** a bend needing over 80% of the press capacity in
     that V (**Settings > Press capacity**) takes a wider V; a flange within
     25% of the shortest the V takes, a narrower one;
  3. **the tip closest to the die's natural radius**, either way. In air
     bending a much sharper tip forms the same radius on paper (the die sets
     it) but less consistently; a much bigger tip makes the sheet wrap it, in
     a narrower V that needs more force;
  4. **the punch angle that fits the bend** -- 88° for a 90° bend, not 30°;
  5. the pair another bend already uses (one setup fewer);
  6. the V nearest 8t.

  **Radius from** (air bending): *Die or punch* (the default) lets either
  set it, preferring a tip close to the die's natural radius; *Die* takes
  only pairs whose tip is no bigger than the V's natural radius (about
  0.16 V in mild steel) -- a wider V, less force and longer flanges, with a
  radius that moves a little with the material; *Punch* takes only pairs
  where the sheet wraps the tip -- a narrower V, more force and shorter
  flanges, with a steadier radius.

  For example, 0.060 in mild steel, 90° bends: R0.078 takes a 0.062 tip in a
  0.500 V 88° die; R0.062 takes the 0.062 tip in a 0.375 V. A bend with
  nothing in range stays at its CAD radius and gets a warning on the Notes
  tab. Choices are not saved: the auto-pick runs again each time a
  file is opened.
- **By hand,** the Tooling list offers the suitable pairs (in range first),
  **Other punch/die...** to put any punch with any die -- it says what is
  wrong with an unsuitable one, and that is also warned on the Notes tab --
  **Manual radius** to type a radius in, and **CAD radius**. **Re-match**
  reruns the auto-pick. Clicking a bend on the formed part or on the flat
  selects its row.
- **Recommended tooling.** When no pair in the library suits a bend within
  the match tolerance, the program says what to buy or make -- in the bend's
  warning on the Notes tab and as **Recommended** entries in its Tooling
  list:
  - **the mate for a tool you have**, where one works: a die (V-opening and
    angle) for one of your punches, or a punch (tip radius and angle) for one
    of your dies;
  - otherwise **a whole pair**.

  Each passes the same rules as a library pair and forms the CAD radius
  within the tolerance; the closest radius wins, then a tool other bends
  already use, then the V nearest 8t. Sizes come from common catalog
  series (inch or metric, as the tool you have, or the part) -- a
  specification, not a vendor part number. Choosing one shows the flat with
  it, and the bend is flagged as formed with tooling not in the library
  until you add it with **Tooling...**.
- **Best choice...** on the Bends tab lists the ideal punch and die for
  every bend, from the standard sizes, by the same rules and order as the
  auto-pick with the library set aside: punch, die, the radius it forms,
  V/t, the bending force, and the library pair that matches it (V within 2%,
  tip within 10%, angles within 3°) -- or "buy or make". **Use those in the
  library** puts the matching bends on their library pair; **Use all** also
  puts the rest on the ideal tooling, flagged as not in the library.
- **The flat follows straight away.** The formed part's outside dimensions
  are held: K, the bend allowance and the bend deduction are worked out at
  the actual radius, and each flange's flat length moves by the change in
  bend deduction. The blank size, report and DXF update, and the 3D flat is
  redrawn in the background.
- **A bend with tooling uses its die's V-opening** for tonnage, minimum
  flange length and the measured-deduction lookup. The Advanced V-die setting
  applies only to bends at a CAD or manual radius.
- **Setups:** the Flat Pattern panel and the report count the distinct tool
  setups (one per punch/die pair; bends with no tooling count once per
  distinct radius). The report's bend table shows CAD R, actual R, the pair
  and its V-opening, and the DXF bend note names the pair:
  `UP 90° R0.062 [PUNCH / DIE]`.

### Springback

When the punch lifts, every bend opens a little and its radius grows. How
much is worked out for each bend from:

- **the material**: its strength over its stiffness. Aluminum, at a third of
  steel's stiffness, and high-strength alloys spring back most. Every sheet
  material in the library carries a yield strength and a Young's modulus
  for this (typical handbook values);
- **inside radius over thickness**, the biggest single factor: a gentle
  radius stays more elastic;
- **the bend angle**, in proportion;
- **the method**: air bending springs back fully, bottoming about a third
  as much, coining hardly at all;
- **the grain**: a little more (6%) with the bend line along the grain.

The estimate is the pure-bending result for the bend zone plus an
allowance for the flanges, which air bending also loads elastically. It
lands in the ranges shops publish for a 90° air bend at R about t: mild
steel 1-2°, 5052 2-3°, 304 2-3°, 6061-T6 3-5°, titanium 6-8°. It is used
for **the die**: a die must be tighter than the bend's included angle by at
least its springback, so an 88° die is turned down for a stainless or 6061
bend that needs 85°. **The setup sheet** gives each step's **OVERBEND**
angle. A bend whose radius opens noticeably (over 10%, or over the radius
match tolerance) is a caution, and one so gentle it would spring back flat
is an error.

**Settings > Springback**: *Estimate for each bend* (on by default; off,
every bend uses one fixed margin, 2° by default), and **Measured by
material...**, a table of every sheet material with its estimate at R 1.5t
beside a column for **your own measured springback** for a 90° bend. A value
there wins over the estimate, scaled by the bend angle. Coil-to-coil yield
alone moves real springback about a degree, so measure where it matters.

## Sheet metal: manufacturing instructions

The Sheet Metal tab now carries what the shop needs to cut and form the part,
not just the blank.

**On the flat** (the **Drawing** box under the view turns it on; it starts
off, for a clean view):
the bend lines (red up, blue down), the flange dimensions, each bend's number,
setup letter, punch / die, direction, angle and radius, and a to-scale sketch
of each press brake setup under the blank. The same content is in the DXF
(see above) and on the setup sheet. The grain arrow (when a grain is set)
and the warnings are shown whether the drawing is on or not.

**Setup sheet...** writes a PDF (US Letter, landscape). Page 1:

- the flat to fit the page, holes, numbered bend lines, the flange
  dimensions and a grain arrow when a grain is set;
- the bend table **in forming order**: step (with FLIP / TURN where the
  part is turned over or round first), bend number, direction, angle, actual
  radius, setup letter, punch / die, V-opening and back gauge, flagged rows
  tinted;
- a side view of each setup, to scale within its sketch;
- the warnings, errors first -- as many as fit, then "... and N more: the
  full list is on sheet N";
- a title block: part number, revision, description and quantity (asked for
  when you click the button; the part number defaults to the file name),
  material, thickness, grain and blank size.

Then the **bend sequence** pages, three steps a page, a row per step:

- **the step's data, stacked**, under STEP n BEND n: the **setup and
  station** it is made at (see *Setups on the bed*), angle, **OVERBEND** --
  the angle to bend to so it springs back to its own, with the springback
  -- **back gauge** (with its unit), the **estimated force** for that bend (air
  bending, in tons for inch parts or metric tons (t) for metric, from the V
  it is formed in -- check it against your press's chart), **LOAD** -- how
  the part lies: *drawing face UP* or *DOWN*, the drawing face being the side
  seen in the flat pattern on sheet 1 -- and **HANDLE**, what to do to it
  first (flip over, turn round). In a press brake the flange always rises to
  the punch, so a bend UP on the drawing is made drawing face up and a bend
  DOWN drawing face down; the sheet gives that, not a direction to undo.
  Then the punch / die, the **pieces** that make up the punch and the die at
  that station (for example *100L + 300 + 100R*), **PLACE** when the bend
  sits off the middle of the station, and, for a step that collides, what it
  hits (the row tinted red);
- **PLAN VIEW (as loaded)**: the part on the die seen from above, drawn like
  a projection on a drawing. The flat sheet is one outline -- flanges joined
  by bends not yet made merge with their bend zones -- and walls already
  formed are thin outlines of their thickness, **solid when bent up, dashed
  when bent down** (hidden under the part). The flange about to fold and its
  bend zone are tinted yellow, the bend is an orange center line, the punch
  is drawn as long as it is set up, and the back gauge finger line is at the
  top with its distance;
- **AFTER THE BEND**: the part just after the step, as it sits in the press,
  seen from the operator's side and above -- a solid with the sheet's
  thickness, every bend made swept as a real arc. The bend just made and the
  flange it folded are highlighted.

Every plan view of the sheet is at one scale, and every 3D view at another,
so the steps compare.

Then the **setups on the bed** pages, three setups a page: each setup's
stations along the bed to scale, as the operator sees them, with the gaps
between them, and a table of each station's steps, punch and die with the
pieces of each, and where its middle is from the bed's center.

Last, when the warnings do not all fit on page 1, the **warnings** pages:
the whole list, numbered, errors first.

**Every page carries FOR REFERENCE ONLY** in a band across the top and the
bottom: the sheet is a recommended manufacturing plan, and the engineering
drawing governs. Lengths on the sheet carry their unit (the bend table's
columns give it in the heading).

**Drawings show at most 3 decimal places** -- the flat on screen, the setup
sheet and the DXF. The flat's dimension values read along their lines on the
setup sheet; on screen they stay level, and dimension rows running up the
screen are spaced for the values' width.

### Bend sequence

The order the bends are made in, **checked in 3D**. For every step the part
is folded to that point from its own faces -- the bends already made formed,
the rest flat -- and put in the press with the bend line under the punch, in
both ways round (front and back swapped). It is tested as it is loaded (on
the die, the ram fully up) and at the bottom of the stroke against the punch
(its tip, angle, height, and gooseneck relief), the die (V, angle, width,
height), the ram and punch holder, the bed and die holder, the side frames
behind the throat, and the open height.

The order is searched for, best first: **fewest setups** (bends whose
punch and die add up to the same height can share one, staged side by
side; when the bed cannot hold that, the order that keeps each pair's bends
together is tried too, and the one with fewer setups kept), then the
**fewest times the part is handled**
(turned over -- the next bend goes the other way -- or turned round end for
end or 90°), weighed together with **the simpler side to the gauge** (see
below). If no collision-free order exists, or none is found within a few
seconds, the best order found is shown and the steps that hit are errors on
the Notes tab, naming what they hit -- and, where one exists, the least
tooling change that would clear the step where it stands: a taller straight
punch, a gooseneck (smallest relief first), a narrower die or a taller die.

**On the Bends tab**, **Step** (with "flip over" / "turn round") and **Back
gauge** -- from the die's center line to the part edge on the gauge fingers,
as loaded -- sit next to the bend number. **Move up** / **Move down** move
the selected bend one step; the order is then yours and is checked as it
stands, each step put in the way round that hits least. **Re-sequence** goes
back to the worked-out order. The order is not saved with the part.

**The press** is in **Settings > Press brake**: bed length, distance between
the side frames, throat depth and open height (10 ft, 100 in, 10 in and 15 in
by default).

Not checked: the part's path during the stroke (only the start and the end),
the back gauge fingers themselves, and the floor. **When something stands
near the ends of the bend** -- the walls of a box already bent up over the
punch, or hanging down beside the die -- the tool must stop short of it,
and must still cover the bend to within one thickness at each end;
otherwise it is a hit. A punch with horn pieces on the rack does not hit
where horns at its ends would clear: a horn's nose (taken as half the
punch's height) passes under a return flange that its body would meet. The
die holder and bed run the press's length, so a wall hanging lower than the
die still hits them (the step then suggests a taller die).

**Setups on the bed.** For each step and tool the sequence works out the
shortest length -- the whole bend line where nothing is in the way, or down
to the bend less one thickness each end where something is -- and the
longest. **There is a longest only when the part closes in on both ends**;
with one end free, the part simply sits off the middle of the station and
the tool runs on past that end. From those windows and the **sections on
your rack** (*Sections* above) it lays out each setup:

1. **fewest setups**: the steps are taken in order, each joining the setup
   in hand if its tooling can be added -- the same total punch + die height
   (within 0.05 mm, so one stroke forms every station), the pieces still on
   the racks, and the bed long enough;
2. **fewest pieces**: a station is a punch and a die length made up from the
   rack that suit as many of that pair's steps as possible, a single 500
   beating 200 + 300;
3. **least excess**: the shortest of those past the bend lines.

Two stations of one setup draw on the same racks, so they cannot both use a
punch's only 500. Between stations there is room for the part: while it is
formed at one station nothing of it may be inside the next station's tools
(ram down and up both checked), plus 10 mm; the stations are tried in every
order for the shortest bed. A setup the racks cannot make, or that is longer
than the bed, is an error on the Notes tab. A punch or die with no sections
listed is made up to whatever length the step needs. Not checked: the part
against the side frames when a station is far off the bed's center.

**The gauge side.** Of the two ways round, the one with less of the part
behind the die is preferred: the simpler side goes to the back gauge and the
operator holds the bigger one. It outweighs turning the part round (so it
is turned to get it) but not turning it over. Where the library has no shape for a tool, standard shapes are
used -- fill in the shape columns for real answers, gooseneck punches above
all.

### Warnings

Every check now has a severity: **ERROR** (it cannot be made as drawn, or will
crack, tear or not fit the tooling) or **CAUTION** (it can be made, but check
it). They are hard to miss:

- a red (errors) or amber (cautions only) **banner** over the view with the
  counts; click it for the list;
- the **Notes** tab lists them errors first, colored, and its tab title
  carries the counts; click one to select its bend and ring it on the flat;
- on the **flat**, a flagged bend's zone is outlined in the warning color and
  each problem at one place gets a ring; on the **formed part** the flagged
  bends are colored;
- on the **Bends** tab a flagged bend has a warning sign and a tinted row,
  with its warnings as the tooltip.

What is checked:

| Check | Severity |
|---|---|
| No punch and die within the match tolerance of the CAD radius | CAUTION |
| Formed radius more than the match tolerance from the CAD radius (a pair or a typed radius) | CAUTION |
| Hand-picked punch and die that does not suit the bend | ERROR |
| Inside radius below the material minimum | ERROR |
| Bend line **with the grain** below the with-grain minimum radius (grain set) | ERROR |
| The same, grain not set | CAUTION |
| Radius far from what the V-die naturally air bends | CAUTION |
| A bend so gentle it springs back flat | ERROR |
| A bend whose radius opens noticeably as it springs back (with the angle to overbend to) | CAUTION |
| Over the press capacity | ERROR |
| **Flange too short for the V-die** to sit on its shoulders | ERROR |
| Hole inside a bend's deformation zone | CAUTION |
| **Hole or cut running into the bend zone** | ERROR |
| **Bend ending in solid material with no relief**, or a relief that stops right at the bend zone | ERROR |
| Bend relief shallower than 1 x t past the bend zone | CAUTION |
| *(Reliefs are judged against the zone the bend really forms. Formed at a bigger radius than the CAD's -- tooling to hand -- its tangent lines are further out by (R formed - R CAD) x tan(angle / 2), so a relief cut for the CAD radius may no longer clear it; the warning says by how much)* | -- |
| *(Not flagged: a chamfered, filleted or skewed bend end, or a flange that only flares a little past the bend -- material beside the bend end counts only if it runs on along the bend line for R + 2t)* | -- |
| **Two bends meeting at a corner with no corner relief** | ERROR |
| **Interrupted bend**: a cut-out across the whole bend zone splits it into segments | CAUTION |
| **Bend segment shorter than 1 x V** (Settings) | CAUTION |
| **Notch or cut edge within 2t + R of a bend zone** (Settings) | CAUTION |
| Bend formed with recommended tooling that is not in the library | CAUTION |
| **A bend sequence step hits the tooling or the press** (with the least punch or die change that clears it: a taller or gooseneck punch, a narrower or taller die) | ERROR |
| A setup the sections on the rack cannot make, or longer than the press bed | ERROR |
| No collision-free order found within the search time | CAUTION |

The geometric checks (from a hole in the deformation zone to a notch near
a bend zone) probe the flat for material around each
bend zone, so they work on any outline the unfold produces. **Settings** has
the cut clearance (x t + R) and the shortest bend segment (x V).

**Grain.** Advanced > Grain is the sheet's rolling direction on the flat as
shown and exported: 0 along X (the blank's long side), 90 along Y, and **45**
for a part with bends both ways -- every bend line then crosses the grain at
45°, the blank stays square to the drawing and is nested at 45° on the
sheet, which the material estimate allows for. The grain is drawn as an
arrow off the flat's corner in the viewer. Grain does not change the bend
allowance enough to model; it adds a little to springback (above), and it
matters most for **cracking**, which is why a tight bend with the grain is
an error. If your
parts need tighter than that, measured deductions per direction are the way,
not a formula.

---

## Bugs found and fixed while merging

Building real test parts and running both tools against a live CAD kernel
turned up bugs in the originals. These fixes are included.

**Machining estimator. Some of these change your numbers.**

- **Edge convexity was wrong on every part.** Half of a plain box's edges were
  counted as inside corners, because the face orientation was flipped twice.
  **Deburr time is driven by this**, so deburr estimates will change. Hole
  edges are now correctly counted as outside corners (where burrs form).
- **The thin-wall scan rejected every real wall.** It tested for the opposite
  normal direction, so it found nothing. **The thin-wall finishing derate now
  actually applies** to thin-walled parts.
- **Moment of inertia was shifted twice**, which made it negative for any part
  not centered on the origin.
- **Normals ignored part placement.** Faces carrying a placement transform
  (common in STEP exports and instanced bodies) used unrotated normals.
- Two stale self-test expectations were corrected. One claimed hole edges are
  inside corners; the other checked for a weight column removed in Rev 2.0.

➜ Because deburr and thin-wall terms now work, **re-run `.\pe.ps1 calibrate`** if you calibrated against v2.5.

**Sheet metal tool**

- **The window updated itself from a background thread.** On a real display
  this crashed when opening a file. Results are now passed back to the
  window's own thread.
- **The bounding-box drawing function was missing**, so the flat view's
  painting stopped part-way through. The box and its L/W/T labels now draw.
- **The "move the real material" solid unfold never ran.** An unsupported call
  crashed it every time, so it silently fell back to the extruded blank. It
  now runs, but on test parts it produced several loose pieces. A strict check
  now accepts it only when it yields **one solid, one sheet thick, within 1%
  volume**. Otherwise the extruded blank is used as before, so exports are
  what you got before. Dimensions were never affected.
- An edge with no 3D curve could hang the DXF writer in an endless loop.

---

## Things you should know

- **The mouse wheel never changes an input**, anywhere in the tool: both
  tabs, Shop tuning, Settings and every dialog, including table cells and
  inputs added after a window opens. Over a dropdown, number box, slider or
  tab bar it scrolls the panel instead, so scrolling down the settings cannot
  change a value by accident. Change inputs by clicking, typing or with the
  arrow keys. An open dropdown list still scrolls.
- **Each tab keeps everything you enter in one place**, under *Part Inputs*
  at the top of the left panel, with the results below it. In the machining
  tab, the 3D display toggles moved to the bar under the viewer. When a new
  part opens, its stock goes back to the recommended size and *Tapped holes*
  goes back to *auto*. Material, finish, tolerance and operations carry
  over.

- **The machining tool still uses its separate analysis process** for loading
  (so a big part can't freeze the window, and Cancel works). The sheet metal
  tool works as before.
- **Both tabs now share one look and one viewer.** The Sheet Metal tab's own
  software renderer was replaced by the machining tab's VTK viewer, so mouse
  controls changed there to left-drag rotate, middle-drag pan, wheel zoom.
  "Pick the sheet face…" is now a plain click (no drag) on the face.
- pyvista brings `requests` / `pooch` into the environment for its optional
  example datasets. Nothing in this tool imports them, and
  `tests/test_offline_all.py` fails if anything ever does.
- **Not yet verified on Windows.** Everything was built and tested on Linux
  with Python 3.12 and the exact pinned packages. Every pin was confirmed to
  have a Windows wheel for Python 3.11–3.13. `.\pe.ps1 test -Full` is the
  check on your machine.
- **Not verified against your real parts.** No production STEP files were
  available, so all testing used parts built in the kernel with known
  dimensions: L-bracket, Z-section, U-channel, countersunk bracket, flat
  blanks from 0.075" to 0.250", pocketed plates, a spot-faced plate, a block
  and a turned part. If a real part is classified wrongly, click the other tab,
  and send me the banner text.

## Reference

- `PartEstimator_System_Spec.pdf`: the current system specification for the
  whole tool (built by `tools/system_spec/build.py`).
- `partestimator/machining/step_estimator_system_spec.pdf`: the original
  machining estimator spec (Rev 2.5), kept for history; superseded by the above.
- `partestimator/smt/SYSTEM_SPECS_SMTv13.md`: the sheet metal tool spec.
- `partestimator/data/materials.csv`: the shared material library.
- `partestimator/machining/data/machining_rates.csv`: every speed and feed,
  each row with its source URL.
- `partestimator/machining/data/extrusions.csv`: the extrusion profiles
  offered as stock (see *Choosing the stock*).
- `partestimator/machining/data/standard_extrusions.csv`: the AND / AMS
  standard extrusions, one row per dash number, with each row's source.
- `shop\custom_extrusions.csv` (created on first use): your own extrusion
  profiles.
- `partestimator/machining/data/shop_profile.csv`: machine limits, duty
  factors and calibration, including the new lathe settings.
- `.\pe.ps1 classify a.step b.step` prints the classification from the
  command line (`--json` for every measurement).
- `.\pe.ps1 sheet part.step -o out` runs the full SMTv13 command line, with
  every option (`.\pe.ps1 sheet --help`).
- The older `python -m partestimator --classify ...` / `--sheet-cli ...`
  forms still work.

## Development: unit tests

The timing model (`machining/geometry/cycle_time.py`, `turn_time.py`, the rate
and shop-profile loaders, and `calibrate.py`) has its own unit tests in
`tests/timing/`. They need only Python and numpy, with no CAD kernel and no Qt,
so they run in seconds. GitHub Actions runs them on every push and pull
request (`.github/workflows/tests.yml`, Windows and Linux, Python 3.11 to 3.13).

Run them, from this folder:

```powershell
.\pe.ps1 test                      # timing model + CLI tests (installs pytest on first use)
.\pe.ps1 test -k turn -x           # any pytest arguments pass through
.\pe.ps1 test tests/test_cli.py    # a single file
```

CI uses a separate, minimal environment with no CAD kernel and no Qt. To
reproduce it locally:

```powershell
python -m venv .venv-test
.venv-test\Scripts\python -m pip install -r requirements-dev.txt
.venv-test\Scripts\python -m pytest
```

The arithmetic tests use a small synthetic rate table and shop profile
(`tests/timing/support.py`), so retuning `machining_rates.csv` or
`shop_profile.csv` does not break them. The shipped data files are checked
separately for completeness and for sensible behavior, such as harder
materials taking longer, but no exact minutes are pinned against them.

**Test coverage.** `tools/linecov/report.py` runs the full suite (the same run
as `.\pe.ps1 test -Full`) and reports, per file and in total, how many lines of
`partestimator` it executed, including inside the worker processes. It uses
only the standard library (Python 3.12+), so nothing is downloaded.

```powershell
.venv\Scripts\python tools\linecov\report.py                  # run, then report
.venv\Scripts\python tools\linecov\report.py --no-run         # report the last run
.venv\Scripts\python tools\linecov\report.py --missing app.py # ...and list its unrun lines
```

The full suite, including the CAD-kernel and GUI tests, runs through
`.\pe.ps1 test -Full`, which also picks up `tests/timing/`. It makes the same
OpenGL choice as `gui`, so the GUI tests also run on a VM without a GPU.
Running pytest over `tests/` directly skips that choice, so there the GUI
tests need a real OpenGL 3.2 display. To leave them out:

```powershell
.\pe.ps1 test tests --ignore=tests/test_gui_smoke.py --ignore=tests/test_unified_window.py
```
