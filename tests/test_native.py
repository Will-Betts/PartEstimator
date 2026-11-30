"""Native CAD files translated to STEP (partestimator.cadio.native).

No CAD system is needed: a small Python script stands in for a converter
command (it copies a real STEP file to the output and logs each call), and
the CAD-system route is checked with its PowerShell runner replaced.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import OCP  # noqa: F401

    HAVE_OCP = True
except Exception:  # noqa: BLE001
    HAVE_OCP = False

from partestimator import cadio
from partestimator.cadio import native

CONVERTER = r'''
import shutil, sys
src, out, step, log = sys.argv[1:5]
with open(log, "a", encoding="utf-8") as fh:
    fh.write(src + "\n")
if "fail" in src:
    sys.stderr.write("converter: cannot read this one\n")
    sys.exit(3)
if "empty" not in src:
    shutil.copyfile(step, out)
'''


class NativeCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="native test "))   # a space in the path
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache = self.tmp / "cache"
        self.settings = self.tmp / "settings.json"
        self.log = self.tmp / "calls.log"
        self.script = self.tmp / "conv.py"
        self.script.write_text(CONVERTER, encoding="utf-8")
        self.step = self.tmp / "source.step"
        self.step.write_text("ISO-10303-21; not used unless the kernel reads it", encoding="utf-8")
        env = mock.patch.dict(os.environ, {"PE_TRANSLATE_DIR": str(self.cache),
                                           "PE_SETTINGS": str(self.settings)})
        env.start()
        self.addCleanup(env.stop)
        self.no_cad = mock.patch.object(native, "installed_systems", return_value=[])
        self.no_cad.start()
        self.addCleanup(self.no_cad.stop)

    def set_converter(self, extensions="", timeout=60, command=None):
        cmd = command if command is not None else (
            f'"{sys.executable}" "{self.script}" "{{input}}" "{{output}}" '
            f'"{self.step}" "{self.log}"')
        self.settings.write_text(json.dumps({"converter_command": cmd,
                                             "converter_extensions": extensions,
                                             "translate_timeout_s": timeout}),
                                 encoding="utf-8")

    def native_file(self, name="part.sldprt", data=b"native"):
        p = self.tmp / name
        p.write_bytes(data)
        return p

    def calls(self):
        return self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []


class TestConverter(NativeCase):
    def test_translated_once_and_again_when_changed(self):
        self.set_converter()
        part = self.native_file()
        out = native.to_step(part)
        self.assertEqual(out.read_bytes(), self.step.read_bytes())
        self.assertEqual(out.parent, self.cache)
        self.assertEqual(native.to_step(part), out)               # cached
        self.assertEqual(len(self.calls()), 1)
        time.sleep(0.02)
        part.write_bytes(b"native, edited")
        self.assertNotEqual(native.to_step(part), out)            # changed: again
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(native.describe(part), "By the converter command in Settings.")

    def test_extensions_and_failures(self):
        self.set_converter(extensions=".prt, jt")
        prt = self.native_file("thing.prt.3")                     # Creo's numbered versions
        self.assertTrue(native.to_step(prt).exists())
        with self.assertRaisesRegex(native.NativeError, "no translator"):
            native.to_step(self.native_file("part.sldprt"))
        self.assertIn("No translator", native.describe(self.tmp / "part.sldprt"))
        self.set_converter()
        with self.assertRaisesRegex(native.NativeError, "exit code 3.*cannot read this one"):
            native.to_step(self.native_file("fail.catpart"))
        with self.assertRaisesRegex(native.NativeError, "wrote no STEP"):
            native.to_step(self.native_file("empty.ipt"))
        self.assertEqual(list(self.cache.glob("*.part.step")), [])    # nothing half-written
        with self.assertRaisesRegex(native.NativeError, "not a native"):
            native.to_step(self.step)
        with self.assertRaisesRegex(native.NativeError, "not found"):
            native.to_step(self.tmp / "gone.sldprt")

    def test_a_converter_that_cannot_run(self):
        part = self.native_file()
        self.set_converter(command='"C:/no/such/converter.exe" "{input}" "{output}"')
        with self.assertRaisesRegex(native.NativeError, "could not be started"):
            native.to_step(part)
        self.set_converter()
        with mock.patch.object(subprocess, "run",
                               side_effect=subprocess.TimeoutExpired("x", 60)):
            with self.assertRaisesRegex(native.NativeError, "longer than 60 s"):
                native.to_step(part)
        with mock.patch.object(native.shlex, "split", side_effect=ValueError("quote")):
            with self.assertRaisesRegex(native.NativeError, "cannot be read"):
                native.to_step(part)
        with mock.patch.object(native.shlex, "split", return_value=[]):
            with self.assertRaisesRegex(native.NativeError, "empty"):
                native.to_step(part)

    def test_settings(self):
        self.assertEqual(native.converter_settings().command, "")
        self.assertFalse(native.ConverterSettings().handles("a.sldprt"))
        self.assertTrue(native.ConverterSettings("x", "").handles("a.jt"))
        with mock.patch("partestimator.settings.Settings.load", side_effect=OSError("x")):
            self.assertEqual(native.converter_settings().command, "")
        with mock.patch.dict(os.environ, {"PE_TRANSLATE_DIR": ""}):
            self.assertEqual(native.cache_dir().name, "translated")


class TestCadSystems(NativeCase):
    def test_the_installed_cad_system_is_used(self):
        part = self.native_file("bracket.CATPart")
        seen = []

        def fake_run(args, timeout_s, who):
            seen.append((args, who))
            script = Path(args[args.index("-File") + 1]).read_text(encoding="utf-8-sig")
            self.assertIn("CATIA.Application", script)
            self.assertEqual(args[args.index("-In") + 1], str(part))
            shutil.copyfile(self.step, args[args.index("-Out") + 1])

        with mock.patch.object(native, "installed_systems", return_value=[native.CATIA]), \
                mock.patch.object(native, "_run", side_effect=fake_run):
            out = native.to_step(part)
            self.assertEqual(native.describe(part), "By CATIA V5, installed on this PC.")
        self.assertTrue(out.exists())
        self.assertEqual(seen[0][1], "CATIA V5")
        self.assertEqual(seen[0][0][0], "powershell")

    def test_converter_first_then_cad(self):
        self.set_converter()
        part = self.native_file("fail.sldprt")              # the converter refuses it
        progress = []

        def fake_run(args, timeout_s, who):
            if who == "The converter":
                raise native.NativeError("The converter failed (exit code 3).")
            shutil.copyfile(self.step, args[args.index("-Out") + 1])

        with mock.patch.object(native, "installed_systems", return_value=[native.SOLIDWORKS]), \
                mock.patch.object(native, "_run", side_effect=fake_run):
            self.assertTrue(native.to_step(part, progress=progress.append).exists())
        self.assertEqual(len(progress), 2)
        self.assertIn("in SolidWorks", progress[1])
        part2 = self.native_file("fail2.sldprt")
        with mock.patch.object(native, "installed_systems", return_value=[native.SOLIDWORKS]), \
                mock.patch.object(native, "_run",
                                  side_effect=native.NativeError("SolidWorks failed.")):
            with self.assertRaisesRegex(native.NativeError,
                                        "could not be translated.*SolidWorks failed"):
                native.to_step(part2)

    def test_finding_installed_systems(self):
        self.no_cad.stop()                        # the real installed_systems
        self.addCleanup(self.no_cad.start)        # (cleanups run last-first: stop follows)
        with mock.patch.object(native.sys, "platform", "linux"):
            self.assertFalse(native.installed(native.SOLIDWORKS))
        with mock.patch.dict(os.environ, {"PE_NO_CAD_AUTOMATION": "1"}):
            self.assertFalse(native.installed(native.SOLIDWORKS))
        if sys.platform == "win32":
            import winreg

            with mock.patch.object(winreg, "OpenKey", return_value=contextlib.nullcontext()), \
                    mock.patch.dict(os.environ, {"PE_NO_CAD_AUTOMATION": ""}):
                self.assertTrue(native.installed(native.INVENTOR))
            with mock.patch.object(winreg, "OpenKey", side_effect=OSError("no")):
                self.assertEqual(native.installed_systems(), [])
        for s in native.CAD_SYSTEMS:
            self.assertIn("param([string]$In, [string]$Out)", s.script)
        self.assertIn("SolidWorks or", native._who_opens("a.x_t") + " or")
        self.assertEqual(native._who_opens("a.jt"), "its CAD system")


@unittest.skipUnless(HAVE_OCP, "needs the CAD kernel")
class TestNativeEndToEnd(NativeCase):
    """A 'SolidWorks' part through every loader, translated by the stand-in."""

    def setUp(self):
        super().setUp()
        from tests import occparts

        with contextlib.redirect_stdout(io.StringIO()):
            self.step = occparts.machined_plate(self.tmp)
        self.set_converter()

    def test_everywhere(self):
        from partestimator import classify
        from partestimator.machining.geometry import pipeline, step_io
        from partestimator.smt.occ import load as smt_load

        part = self.native_file("plate.sldprt")
        m = cadio.load(part)
        self.assertEqual((m.kind, m.format), (cadio.EXACT, "SolidWorks"))
        self.assertIn("Translated from SolidWorks", m.notes[0])
        self.assertTrue(Path(m.step_path).exists())
        self.assertFalse(step_io.load_step_file(part).IsNull())
        self.assertFalse(smt_load.load_step(part).IsNull())
        self.assertEqual(classify.classify_file(part).kind, classify.MACHINED)
        r = pipeline.compute_analysis(str(part))
        self.assertEqual(r["model_kind"], "exact")
        self.assertEqual(len(r["holes"]), 2)
        self.assertIn("Translated", " ".join(r["model_notes"]))
        self.assertEqual(len(self.calls()), 1)                 # once, for all of them
        info = cadio.export_step(part, self.tmp / "out.step")
        self.assertEqual(info["kind"], cadio.EXACT)


if __name__ == "__main__":
    unittest.main()
