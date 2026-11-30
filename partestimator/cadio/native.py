"""Native CAD files (SolidWorks, CATIA, NX, Creo, ...), translated to STEP.

Their formats are closed: nothing free reads them. So the tool has them
translated, by the first of these that can:

1. A CONVERTER COMMAND set in Settings: any program that turns a native
   file into STEP from the command line (a commercial translator such as
   CAD Exchanger, a CAD system's batch exporter, ...), as a template with
   {input} and {output} in it, for the extensions listed (or every native
   type). This is the way for NX, Creo, JT, and any CAD not installed here.
2. The CAD SYSTEM ITSELF, when it is installed on this PC (Windows): it is
   started out of sight through its automation interface, opens the file
   and saves it as STEP. SolidWorks (its parts and assemblies, Parasolid
   and ACIS), CATIA V5 (V5 parts and products, and V4 models where V4
   support is licensed), Inventor and Solid Edge. Driven from a PowerShell
   script, so no extra Python package is needed.

The STEP made is kept (in %LOCALAPPDATA%\\PartEstimator\\translated, or
$PE_TRANSLATE_DIR), named from the file's path, size and time: opening the
file again, or another stage of the analysis re-reading it, does not
translate it again. A file changed since is translated afresh.
"""
from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .formats import NATIVE, format_of

DEFAULT_TIMEOUT_S = 300.0


class NativeError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# installed CAD systems
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CadSystem:
    name: str
    progid: str               # its COM automation name
    extensions: tuple
    script: str               # PowerShell; $In and $Out are the paths


_PROLOGUE = r"""
param([string]$In, [string]$Out)
$ErrorActionPreference = 'Stop'
"""

SOLIDWORKS = CadSystem("SolidWorks", "SldWorks.Application",
                       (".sldprt", ".sldasm", ".x_t", ".x_b", ".xmt_txt", ".xmt_bin", ".sat",
                        ".sab"), _PROLOGUE + r"""
$wasRunning = [bool](Get-Process SLDWORKS -ErrorAction SilentlyContinue)
$app = New-Object -ComObject SldWorks.Application
$app.Visible = $false
$err = 0; $warn = 0
$type = @{'.sldprt' = 1; '.sldasm' = 2}[[IO.Path]::GetExtension($In).ToLower()]
if ($type) { $doc = $app.OpenDoc6($In, $type, 3, '', [ref]$err, [ref]$warn) }
else { $doc = $app.LoadFile4($In, '', $null, [ref]$err) }
if (-not $doc) { throw "SolidWorks could not open the file (error $err)" }
$ok = $doc.Extension.SaveAs($Out, 0, 1, $null, [ref]$err, [ref]$warn)
$app.CloseDoc($doc.GetTitle())
if (-not $wasRunning) { $app.ExitApp() }
if (-not $ok) { throw "SolidWorks could not save it as STEP (error $err)" }
""")

CATIA = CadSystem("CATIA V5", "CATIA.Application",
                  (".catpart", ".catproduct", ".model", ".exp"), _PROLOGUE + r"""
$wasRunning = [bool](Get-Process CNEXT -ErrorAction SilentlyContinue)
$app = New-Object -ComObject CATIA.Application
$app.Visible = $false
$app.DisplayFileAlerts = $false
$doc = $app.Documents.Open($In)
$doc.ExportData($Out, 'stp')
$doc.Close()
if (-not $wasRunning) { $app.Quit() }
""")

INVENTOR = CadSystem("Inventor", "Inventor.Application", (".ipt", ".iam"), _PROLOGUE + r"""
$wasRunning = [bool](Get-Process Inventor -ErrorAction SilentlyContinue)
$app = New-Object -ComObject Inventor.Application
$app.SilentOperation = $true
$doc = $app.Documents.Open($In, $false)
$doc.SaveAs($Out, $true)
$doc.Close($true)
if (-not $wasRunning) { $app.Quit() }
""")

SOLID_EDGE = CadSystem("Solid Edge", "SolidEdge.Application", (".par", ".psm", ".asm"),
                       _PROLOGUE + r"""
$wasRunning = [bool](Get-Process Edge -ErrorAction SilentlyContinue)
$app = New-Object -ComObject SolidEdge.Application
$app.Visible = $false
$app.DisplayAlerts = $false
$doc = $app.Documents.Open($In)
$doc.SaveAs($Out)
$doc.Close()
if (-not $wasRunning) { $app.Quit() }
""")

CAD_SYSTEMS = (SOLIDWORKS, CATIA, INVENTOR, SOLID_EDGE)


def installed(system: CadSystem) -> bool:
    """Whether `system` is installed here (its automation name registered).
    $PE_NO_CAD_AUTOMATION set: never (only the converter command is used)."""
    if sys.platform != "win32" or os.environ.get("PE_NO_CAD_AUTOMATION"):
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, system.progid + r"\CLSID"):
            return True
    except OSError:
        return False


def installed_systems() -> list[CadSystem]:
    return [s for s in CAD_SYSTEMS if installed(s)]


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

@dataclass
class ConverterSettings:
    command: str = ""             # e.g. "C:\\Tools\\conv.exe" -i "{input}" -o "{output}"
    extensions: str = ""          # ".prt .jt"; empty: every native type
    timeout_s: float = DEFAULT_TIMEOUT_S

    def handles(self, path) -> bool:
        if not self.command.strip():
            return False
        exts = {e if e.startswith(".") else "." + e
                for e in self.extensions.lower().replace(",", " ").split()}
        if not exts:
            return True
        return _ext(path) in exts


def converter_settings() -> ConverterSettings:
    """The converter set in Settings (read afresh: worker processes use it)."""
    try:
        from ..settings import Settings

        s = Settings.load()
        return ConverterSettings(s.converter_command, s.converter_extensions,
                                 float(s.translate_timeout_s))
    except Exception:  # noqa: BLE001 -- no settings: no converter
        return ConverterSettings()


def _ext(path) -> str:
    p = Path(str(path).lower())
    while p.suffix[1:].isdigit() and p.suffix:
        p = p.with_suffix("")
    return p.suffix


# ---------------------------------------------------------------------------
# translating
# ---------------------------------------------------------------------------

def cache_dir() -> Path:
    env = os.environ.get("PE_TRANSLATE_DIR")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    return Path(base) / "PartEstimator" / "translated"


def cached_path(path) -> Path:
    """Where the STEP for `path`, as it is now, is kept."""
    p = Path(path).resolve()
    st = p.stat()
    key = f"{str(p).lower()}|{st.st_size}|{st.st_mtime_ns}".encode()
    return cache_dir() / f"{p.stem}-{hashlib.sha1(key).hexdigest()[:16]}.step"


def run_converter(conv: ConverterSettings, src: Path, out: Path) -> None:
    """Run the converter command on `src`, to write `out`."""
    # Split first, then put the paths in: a path with spaces stays one argument.
    try:
        args = shlex.split(conv.command, posix=(os.name != "nt"))
    except ValueError as exc:
        raise NativeError(f"The converter command cannot be read: {exc}") from exc
    args = [a[1:-1] if len(a) > 1 and a[0] == a[-1] == '"' else a for a in args]
    args = [a.replace("{input}", str(src)).replace("{output}", str(out)) for a in args]
    if not args:
        raise NativeError("The converter command is empty.")
    _run(args, conv.timeout_s, "The converter")


def run_cad(system: CadSystem, src: Path, out: Path, timeout_s: float) -> None:
    """Have `system` open `src` and save it as STEP at `out`."""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "to_step.ps1"
        script.write_text(system.script, encoding="utf-8-sig")
        _run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
              "-File", str(script), "-In", str(src), "-Out", str(out)],
             timeout_s, system.name)


def _run(args: list[str], timeout_s: float, who: str) -> None:
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except FileNotFoundError as exc:
        raise NativeError(f"{who} could not be started: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise NativeError(f"{who} took longer than {timeout_s:.0f} s and was stopped.") from exc
    if r.returncode != 0:
        detail = (r.stderr or r.stdout or "").strip().splitlines()
        raise NativeError(f"{who} failed (exit code {r.returncode})"
                          + (f": {detail[-1]}" if detail else "."))


def translators_for(path) -> list[tuple[str, object]]:
    """What can translate `path`, in the order tried: ("converter", conv)
    and ("cad", system)."""
    out: list[tuple[str, object]] = []
    conv = converter_settings()
    if conv.handles(path):
        out.append(("converter", conv))
    ext = _ext(path)
    for system in installed_systems():
        if ext in system.extensions:
            out.append(("cad", system))
    return out


def describe(path) -> str:
    """One line on how `path` would be translated, or why it cannot be."""
    t = translators_for(path)
    if not t:
        return "No translator: set a converter command in Settings, or install its CAD system."
    kind, what = t[0]
    return "By the converter command in Settings." if kind == "converter" else \
        f"By {what.name}, installed on this PC."


def to_step(path, progress=None) -> Path:
    """The STEP translation of the native file `path` (cached). Raises
    NativeError saying what was tried, or how to set a translator up."""
    src = Path(path)
    f = format_of(src)
    if f is None or f.kind != NATIVE:
        raise NativeError(f"{src.name} is not a native CAD file.")
    if not src.exists():
        raise NativeError(f"File not found: {src}")
    out = cached_path(src)
    if out.exists() and out.stat().st_size > 0:
        return out
    tried = translators_for(src)
    if not tried:
        raise NativeError(
            f"{src.name} is a {f.name} file, and no translator for it is set up. Save it "
            f"as STEP from its CAD system, or set a converter command in Settings > "
            f"Native CAD (or install {_who_opens(src)} on this PC).")
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    timeout = converter_settings().timeout_s
    for kind, what in tried:
        part = out.with_name(out.stem + f".{os.getpid()}.part.step")
        try:
            if progress is not None:
                progress(f"Translating {src.name} "
                         f"{'with the converter' if kind == 'converter' else 'in ' + what.name}…")
            if kind == "converter":
                run_converter(what, src, part)
            else:
                run_cad(what, src, part, timeout)
            if not part.exists() or part.stat().st_size == 0:
                raise NativeError(f"{'The converter' if kind == 'converter' else what.name} "
                                  f"finished but wrote no STEP file.")
            os.replace(part, out)
            return out
        except NativeError as exc:
            errors.append(str(exc))
        finally:
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
    raise NativeError(f"{src.name} could not be translated to STEP. " + " ".join(errors))


def _who_opens(path) -> str:
    ext = _ext(path)
    names = [s.name for s in CAD_SYSTEMS if ext in s.extensions]
    return " or ".join(names) if names else "its CAD system"
