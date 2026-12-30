"""The press brake setups: which tool pieces go where on the bed.

Sectioned tooling comes in pieces (tooling.Piece), so a punch or die is only
the lengths the rack can make up. A setup is the bed as tooled for a run of
steps: one or more STATIONS side by side (stage bending), each a punch and a
die made up of pieces, concentric. The part moves from station to station.

THE WINDOW OF EACH STEP
-----------------------
For each step and tool (sequence.Check):

    half     half the bend line
    need     the least the tool must cover each side of the middle: the bend
             less one thickness, when something stands in the way
    lim      how far each way from the middle the tool can reach before it
             meets the part (infinite when nothing is in the way)

The tool must span the whole bend line on a side where nothing stops it, and
at least `need` on a side where something does; and it must stop short of
`lim` on both. So there is a shortest length (the bend line, or less where it
must be) and, ONLY when the part closes in on both ends, a longest. With one
side free the part simply sits off the middle of the station: the tool runs
on past that end.

A punch's horn pieces (L at the operator's left end, R at the right) carry
the tip a horn's length past the body, so an end with a horn can reach
further where the part is in the way only higher up (a return flange over
the punch body): that end may run to the tip's limit, or the body's limit
plus the horn, whichever is less.

CHOOSING THE PIECES
-------------------
Every length the rack can make up is listed, with the fewest pieces for each
(and whether it ends in horns). A station is a punch length and a die length
that both suit as many of the setup's steps for that pair as possible, with
the part placed on the station so both tools fit; ties go to fewer pieces,
then less tool past the bend line. Stations of one setup draw on the same
racks, so two stations with the same punch cannot both use its only 500.

THE SETUPS
----------
The steps are taken in order; each joins the setup in hand when its tooling
can be added to it -- the same total height (punch + die, within
HEIGHT_TOL: one ram stroke forms every station), the pieces still on the
racks, and the bed long enough for every station with the gaps between them.
Otherwise a new setup starts. In order of importance, this minimizes

    1. setups
    2. pieces per setup
    3. tool length past the bend lines

THE GAPS
--------
Between two stations, room for the part: while it is formed at one station,
no part of it may be inside the tools of the next (each tool as tall as it
stands, punch down and ram up both checked), plus GAP_CLEAR. Stations are
tried in every order (up to 6 of them) and the shortest bed is kept.

Not checked: the part against the side frames when the stations are far off
the middle of the bed.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

INF = math.inf
#: Stations of one setup must be this close in total height (mm).
HEIGHT_TOL = 0.05
#: Clear space added to the gap the part needs between stations (mm).
GAP_CLEAR = 10.0
#: Combinations kept per set of steps they suit, to pair punch with die.
KEEP_PER_MASK = 4
#: Above this many stations the order on the bed is not searched.
MAX_ORDER_SEARCH = 6


# ---------------------------------------------------------------------------
# lengths the rack can make up
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Combo:
    """One make-up of a tool: its pieces (length, side), longest first."""

    pieces: tuple = ()
    length: float = 0.0
    horn_l: bool = False        # a horn piece at the operator's left end (+X)
    horn_r: bool = False        # ... and at the right end (-X)
    any_length: bool = False    # a tool with no list of sections

    @property
    def n(self) -> int:
        return 1 if self.any_length else len(self.pieces)

    def label(self, units: str) -> str:
        from .tooling import _from_mm

        def one(L, side=""):
            return f"{_from_mm(L, units):.4g}{side}"

        if self.any_length:
            return f"{one(self.length)} (sectioned)"
        out = []
        if self.horn_l:
            out.append(one(*next(p for p in self.pieces if p[1] == "L")))
        plain = sorted((p for p in self.pieces if not p[1]), key=lambda p: -p[0])
        out += [one(L) for L, _s in plain]
        if self.horn_r:
            out.append(one(*next(p for p in self.pieces if p[1] == "R")))
        return " + ".join(out)


def combos(pieces, counts: dict | None = None) -> list[Combo]:
    """Every length `pieces` (tooling.Piece) can make up, with the fewest
    pieces for each length and horn ends. `counts` overrides how many of
    each (length, side) are left. A horn piece is used once per end."""
    if not pieces:
        return []
    states: dict = {(0.0, False, False): ()}
    for p in pieces:
        left = p.count if counts is None else counts.get((p.length, p.side), 0)
        if p.side:
            left = min(left, 1)
        if left <= 0:
            continue
        new = dict(states)
        for (L, hl, hr), chosen in states.items():
            if (p.side == "L" and hl) or (p.side == "R" and hr):
                continue
            for k in range(1, left + 1):
                key = (round(L + k * p.length, 3), hl or p.side == "L",
                       hr or p.side == "R")
                got = chosen + ((p.length, p.side),) * k
                if key not in new or len(got) < len(new[key]):
                    new[key] = got
        states = new
    out = [Combo(tuple(sorted(ch, key=lambda q: (-q[0], q[1]))), L, hl, hr)
           for (L, hl, hr), ch in states.items() if L > 0]
    out.sort(key=lambda c: (c.length, c.n))
    return out


def use(counts: dict, combo: Combo) -> dict:
    """`counts` less the pieces in `combo`."""
    out = dict(counts)
    for L, side in combo.pieces:
        out[(L, side)] = out.get((L, side), 0) - 1
    return out


def stock(pieces) -> dict:
    return {(p.length, p.side): p.count for p in pieces or ()}


# ---------------------------------------------------------------------------
# a step's window
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """What one step allows of one tool (mm, from the middle of the bend;
    P = +X, the operator's left; N = -X, the right)."""

    half: float
    need: float
    lim_p: float = INF
    lim_n: float = INF
    horn_p: float = INF          # the tip's limit, for a horn end
    horn_n: float = INF

    def side(self, horn: bool, horn_len: float, sign: int) -> tuple[float, float]:
        """(least, most) the tool may reach on one side."""
        lim = self.lim_p if sign > 0 else self.lim_n
        if horn:
            tip = self.horn_p if sign > 0 else self.horn_n
            lim = min(tip, lim + horn_len)
        least = self.half if lim >= self.half else self.need
        return least, lim

    def offsets(self, combo: Combo, horn_len: float = 0.0) -> tuple[float, float] | None:
        """Where the middle of the bend may sit on a station `combo` long,
        measured from the station's middle: (lo, hi), or None if nowhere."""
        L = combo.length
        lo_p, lim_p = self.side(combo.horn_l, horn_len, +1)
        lo_n, lim_n = self.side(combo.horn_r, horn_len, -1)
        if lim_p < lo_p - 1e-6 or lim_n < lo_n - 1e-6:
            return None
        # Tool end at +L/2 is (L/2 - o) past the middle on P, (L/2 + o) on N.
        lo = max(L / 2.0 - lim_p, lo_n - L / 2.0)
        hi = min(L / 2.0 - lo_p, lim_n - L / 2.0)
        return (lo, hi) if lo <= hi + 1e-6 else None

    @property
    def shortest(self) -> float:
        lo_p, _ = self.side(False, 0.0, +1)
        lo_n, _ = self.side(False, 0.0, -1)
        return lo_p + lo_n


def _both(win_p: Window, win_d: Window, cp: Combo, cd: Combo,
          horn: float) -> tuple[float, float] | None:
    a = win_p.offsets(cp, horn)
    b = win_d.offsets(cd)
    if a is None or b is None:
        return None
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if lo <= hi + 1e-6 else None


def _place(rng: tuple[float, float]) -> float:
    """The offset in range nearest the middle of the station."""
    return min(max(0.0, rng[0]), rng[1])


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------


@dataclass
class StepNeed:
    """What the planner needs of one step."""

    number: int
    key: str                    # the punch / die pair (or the CAD radius)
    punch: object               # tooling.Punch or None
    die: object                 # tooling.Die or None
    height: float               # punch + die
    win_punch: Window
    win_die: Window


@dataclass
class Station:
    number: int
    key: str
    punch: object
    die: object
    punch_combo: Combo
    die_combo: Combo
    steps: list = field(default_factory=list)      # step numbers
    offsets: dict = field(default_factory=dict)    # step -> bend middle from station middle
    x: float = 0.0              # station middle from the bed's middle (+X: operator's left)

    @property
    def extent(self) -> float:
        return max(self.punch_combo.length, self.die_combo.length)

    @property
    def pieces(self) -> int:
        return self.punch_combo.n + self.die_combo.n

    def excess(self, needs: dict) -> float:
        return sum(max(0.0, self.punch_combo.length - 2.0 * needs[s].win_punch.half)
                   + max(0.0, self.die_combo.length - 2.0 * needs[s].win_die.half)
                   for s in self.steps)


@dataclass
class Setup:
    number: int
    stations: list = field(default_factory=list)   # left to right as the operator sees it
    steps: list = field(default_factory=list)
    span: float = 0.0           # bed used, mm
    gaps: list = field(default_factory=list)       # between stations, left to right
    fits: bool = True           # within the bed
    note: str = ""

    @property
    def pieces(self) -> int:
        return sum(s.pieces for s in self.stations)


@dataclass
class Plan:
    setups: list = field(default_factory=list)
    by_step: dict = field(default_factory=dict)    # step -> (setup, station)

    def station_of(self, step: int):
        got = self.by_step.get(step)
        if got is None:
            return None, None
        su = self.setups[got[0] - 1]
        return su, next(s for s in su.stations if s.number == got[1])


def _options(tool, wins: dict, horn: float, counts) -> dict:
    """{mask of the steps it suits: [combos, best first]} for one tool over
    `wins` (step -> Window)."""
    if tool is None or not tool.sections:
        # Any length: one candidate per step, its shortest.
        cs = [Combo((), L, any_length=True)
              for L in sorted({round(w.shortest, 3) for w in wins.values()})]
    else:
        cs = combos(tool.sections, counts)
    by_mask: dict = {}
    for c in cs:
        mask = frozenset(s for s, w in wins.items() if w.offsets(c, horn) is not None)
        if mask:
            by_mask.setdefault(mask, []).append(c)
    for lst in by_mask.values():
        lst.sort(key=lambda c: (c.n, c.length))
        del lst[KEEP_PER_MASK:]
    return by_mask


def _stations_for(group: list, counts: dict) -> list | None:
    """Stations for the steps of one pair (StepNeeds), drawing on `counts`
    ({tool name: {(length, side): n}}), which is updated. None if a step
    cannot be served from what is left."""
    first = group[0]
    punch, die = first.punch, first.die
    horn = punch.horn_or_standard if punch is not None else 0.0
    left = {n.number for n in group}
    needs = {n.number: n for n in group}
    out = []
    while left:
        pk = punch.name if punch is not None else None
        dk = die.name if die is not None else None
        p_opts = _options(punch, {s: needs[s].win_punch for s in left}, horn,
                          counts.get(("p", pk)))
        d_opts = _options(die, {s: needs[s].win_die for s in left}, 0.0,
                          counts.get(("d", dk)))
        best = None
        pairs = sorted(((len(mp & md), mp, md) for mp in p_opts for md in d_opts),
                       key=lambda x: -x[0])
        for size, mp, md in pairs:
            if size == 0 or (best is not None and size < -best[0][0]):
                break
            both = mp & md
            for cp in p_opts[mp]:
                for cd in d_opts[md]:
                    served = {s: _both(needs[s].win_punch, needs[s].win_die, cp, cd, horn)
                              for s in both}
                    served = {s: r for s, r in served.items() if r is not None}
                    if not served:
                        continue
                    excess = sum(max(0.0, cp.length - 2 * needs[s].win_punch.half)
                                 + max(0.0, cd.length - 2 * needs[s].win_die.half)
                                 for s in served)
                    score = (-len(served), cp.n + cd.n, round(excess, 3))
                    if best is None or score < best[0]:
                        best = (score, cp, cd, served)
        if best is None:
            return None
        _score, cp, cd, served = best
        st = Station(0, first.key, punch, die, cp, cd, sorted(served),
                     {s: _place(r) for s, r in served.items()})
        out.append(st)
        left -= set(served)
        if punch is not None and punch.sections:
            counts[("p", pk)] = use(counts[("p", pk)], cp)
        if die is not None and die.sections:
            counts[("d", dk)] = use(counts[("d", dk)], cd)
    return out


def _plan_setup(needs: list, bed: float, gap_fn) -> Setup | None:
    """One setup for these steps, or None if they cannot share one."""
    h0 = needs[0].height
    if any(abs(n.height - h0) > HEIGHT_TOL + 1e-9 for n in needs):
        return None
    counts = {}
    for n in needs:
        if n.punch is not None and n.punch.sections:
            counts.setdefault(("p", n.punch.name), stock(n.punch.sections))
        if n.die is not None and n.die.sections:
            counts.setdefault(("d", n.die.name), stock(n.die.sections))
    groups: dict = {}
    for n in needs:
        groups.setdefault(n.key, []).append(n)
    stations = []
    for key in groups:
        got = _stations_for(groups[key], counts)
        if got is None:
            return None
        stations += got
    su = Setup(0, stations, [n.number for n in needs])
    _layout(su, bed, gap_fn)
    if len(stations) > 1 and not su.fits:
        return None
    return su


def _layout(su: Setup, bed: float, gap_fn) -> None:
    """Order the stations along the bed for the shortest span; set the gaps,
    each station's place, and whether it fits."""
    sts = su.stations
    cache: dict = {}

    def gap(a, b):
        # a stands to the left of b (a at larger X).
        k = (id(a), id(b))
        if k not in cache:
            cache[k] = gap_fn(a, b) if gap_fn is not None else GAP_CLEAR
        return cache[k]

    orders = itertools.permutations(sts) if len(sts) <= MAX_ORDER_SEARCH else [sts]
    best = None
    for order in orders:
        gaps = [gap(order[i], order[i + 1]) for i in range(len(order) - 1)]
        span = sum(s.extent for s in order) + sum(gaps)
        if best is None or span < best[0] - 1e-6:
            best = (span, list(order), gaps)
    span, order, gaps = best
    su.stations, su.gaps, su.span = order, gaps, span
    su.fits = span <= bed + 1e-6
    x = span / 2.0                      # the operator's left end of the run
    for i, s in enumerate(order):
        s.number = i + 1
        s.x = x - s.extent / 2.0
        x -= s.extent + (gaps[i] if i < len(gaps) else 0.0)
    if not su.fits:
        su.note = "longer than the bed"


def plan(needs: list, bed: float, gap_fn=None) -> Plan:
    """Setups for the steps in order (`needs`: StepNeeds), see the module
    docstring. `gap_fn(a, b)` is the room the part needs between station a
    (on the left) and station b."""
    out = Plan()
    run: list = []
    current = None
    for n in needs:
        trial = _plan_setup(run + [n], bed, gap_fn) if run else None
        if trial is not None:
            run, current = run + [n], trial
            continue
        if current is not None:
            out.setups.append(current)
        run = [n]
        current = _plan_setup(run, bed, gap_fn)
        if current is None:
            current = _fallback(n, bed)
    if current is not None:
        out.setups.append(current)
    for i, su in enumerate(out.setups, start=1):
        su.number = i
        for st in su.stations:
            for s in st.steps:
                out.by_step[s] = (i, st.number)
    return out


def _fallback(n: StepNeed, bed: float) -> Setup:
    """A step the racks cannot serve: the shortest make-up it would take,
    flagged."""
    st = Station(1, n.key, n.punch, n.die,
                 Combo((), n.win_punch.shortest, any_length=True),
                 Combo((), n.win_die.shortest, any_length=True), [n.number],
                 {n.number: 0.0})
    su = Setup(0, [st], [n.number], st.extent, [], st.extent <= bed,
               "the sections on the rack cannot make a length that fits")
    return su
