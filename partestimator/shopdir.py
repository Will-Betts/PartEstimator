"""The shop folder: everything that is this shop's own, in one place.

    shop\\
        settings.json           Settings... (units, cutoffs, allowances, tooling rules)
        custom_extrusions.csv   your own extrusion profiles
        punches.csv             press brake punches  (Sheet Metal > Bends > Tooling...)
        dies.csv                press brake dies
        tuning\\                 the shop tuning library (parts.csv, captured\\, ...)

It sits beside the launcher. To move to a new copy of the tool -- an update,
another PC -- copy this one folder across. Nothing else the tool writes is
yours: logs, scratch files and the virtual environment are all rebuilt.

`PE_SHOP_DIR` points it somewhere else. The older overrides still win for
their own file: `PE_SETTINGS` for settings.json, `PE_TUNING_DIR` for the
tuning library.

MIGRATION
---------
Before this folder existed, settings.json, custom_extrusions.csv and tuning\\
sat loose beside the launcher. `migrate()` moves them in, once, the first time
the tool is started after the update, and leaves `MOVED TO shop.txt` in their
place. It never overwrites: a file already in shop\\ is kept and the old one
left where it is, with a line in the note saying so.

A tuning library is found where the tool looked for it (tuning\\parts.csv) or,
failing that, in the one subfolder of tuning\\ that has a parts.csv -- which is
what unzipping a copied tuning folder into tuning\\ produces. A subfolder
holding only a shop_start.csv (a set of shop starting values kept on its own)
becomes the library's shop_start.csv.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ENV_DIR = "PE_SHOP_DIR"
FOLDER_NAME = "shop"
NOTE_NAME = "MOVED TO shop.txt"

#: Loose files beside the launcher that now live in the shop folder.
LOOSE_FILES = ("settings.json", "custom_extrusions.csv")
TUNING = "tuning"
LIBRARY_FILE = "parts.csv"          # machining.tuning.LIBRARY_FILE
START_FILE = "shop_start.csv"       # machining.tuning.START_FILE


def tool_dir() -> Path:
    """The PartEstimator folder (the one holding the launcher)."""
    return Path(__file__).resolve().parents[1]


def shop_dir() -> Path:
    env = os.environ.get(ENV_DIR, "").strip()
    if env:
        return Path(env).expanduser()
    return tool_dir() / FOLDER_NAME


def shop_path(name: str) -> Path:
    return shop_dir() / name


# ---------------------------------------------------------------------------
# migration
# ---------------------------------------------------------------------------


def _find_library(old: Path) -> Path | None:
    if (old / LIBRARY_FILE).is_file():
        return old
    subs = [d for d in sorted(old.iterdir()) if d.is_dir() and (d / LIBRARY_FILE).is_file()]
    return subs[0] if len(subs) == 1 else None


def _start_only_folders(old: Path, library: Path | None) -> list[Path]:
    """Subfolders of the old tuning folder holding a shop_start.csv and no library."""
    out = []
    for d in sorted(old.iterdir()):
        if not d.is_dir() or d == library:
            continue
        if (d / START_FILE).is_file() and not (d / LIBRARY_FILE).is_file():
            out.append(d)
    return out


def _move_contents(src: Path, dst: Path, log: list[str], label: str) -> None:
    """Move every entry of `src` into `dst`, never overwriting."""
    dst.mkdir(parents=True, exist_ok=True)
    for entry in sorted(src.iterdir()):
        target = dst / entry.name
        if target.exists():
            log.append(f"kept {target} (already there); {entry} was left in place")
            continue
        shutil.move(str(entry), str(target))
    log.append(f"{label} -> {dst}")


def _remove_if_empty(folder: Path) -> bool:
    """Remove `folder` and any empty folders inside it. True if it is gone."""
    if not folder.is_dir():
        return not folder.exists()
    for d in sorted((p for p in folder.rglob("*") if p.is_dir()),
                    key=lambda p: len(p.parts), reverse=True):
        try:
            d.rmdir()
        except OSError:
            pass
    try:
        folder.rmdir()
        return True
    except OSError:
        return False


def migrate(root: Path | None = None, shop: Path | None = None) -> list[str]:
    """Move the old loose files into the shop folder. Returns what was done.

    Safe to call every start: with nothing left to move it does nothing and
    returns an empty list.
    """
    root = Path(root) if root is not None else tool_dir()
    shop = Path(shop) if shop is not None else shop_dir()
    log: list[str] = []

    for name in LOOSE_FILES:
        src = root / name
        if not src.is_file():
            continue
        dst = shop / name
        if dst.exists():
            log.append(f"kept {dst} (already there); {src} was left in place")
            continue
        shop.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        log.append(f"{name} -> {dst}")

    old = root / TUNING
    new = shop / TUNING
    if old.is_dir() and old.resolve() != new.resolve():
        library = _find_library(old)
        conflict = False
        if library is not None:
            if (new / LIBRARY_FILE).exists():
                conflict = True
                log.append(f"kept the tuning library already in {new}; "
                           f"{library} was left in place")
            else:
                starts = _start_only_folders(old, library)
                _move_contents(library, new, log,
                               f"tuning library {library.relative_to(root)}")
                if library == old:
                    # They were inside the library, and moved with it.
                    starts = [new / d.name for d in starts]
                if len(starts) == 1:
                    src = starts[0] / START_FILE
                    dst = new / START_FILE
                    if dst.exists():
                        dst.unlink()
                    shutil.move(str(src), str(dst))
                    _remove_if_empty(starts[0])
                    log.append(f"shop starting values {src} -> {dst}")
                elif len(starts) > 1:
                    log.append("more than one folder of shop starting values in "
                               f"{old}; none was chosen -- copy the one you want "
                               f"to {new / START_FILE}")
        # Anything else left behind is kept, not lost: moved in beside the
        # library, under a name that says where it came from.
        if not conflict and old.is_dir() and not _remove_if_empty(old):
            rest = shop / "tuning (old folder)"
            if not rest.exists() and any(old.iterdir()):
                shutil.move(str(old), str(rest))
                log.append(f"the rest of {old} -> {rest}")

    if log:
        note = root / NOTE_NAME
        lines = [
            "Part Estimator now keeps everything that is your shop's own in one",
            f"folder: {shop}",
            "",
            "To update or move to another PC, copy that folder. These were moved:",
            "",
            *(f"  {line}" for line in log),
            "",
        ]
        try:
            prior = note.read_text(encoding="utf-8") + "\n" if note.exists() else ""
            note.write_text(prior + "\n".join(lines), encoding="utf-8")
        except OSError:
            pass
    return log
