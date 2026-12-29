"""Carrying a tuning library across versions and folders (issue 19): the
library stays in the tool folder, the libraries of other copies of the tool
are found, imported and merged, and records from an older analysis are
brought up to date.

Pure Python and numpy (the re-capture itself is mocked), so it runs in the
light CI environment.
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from partestimator.machining import tuning

from .support import prismatic_features

AL = "Aluminum 6061-T6"


def snapshot(current=True, **features):
    feats = prismatic_features(**features)
    snap = {"format": tuning.CAPTURE_FORMAT, "features": feats, "holes": [], "turning": None}
    if current:
        snap["analysis"] = tuning.ANALYSIS_VERSION
    return snap


def make_library(folder: Path, n=3, prefix="p", current=True, measured=10.0) -> tuning.Library:
    lib = tuning.Library(folder)
    for i in range(n):
        lib.add(tuning.Entry(part=f"{prefix}{i}", id=f"{prefix}id{i}", material=AL,
                             stock_size="1 x 4 x 6", measured_min=measured + i),
                snapshot(current, volume_in3=2.0 + i))
    lib.save()
    return lib


class Temp(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)


class TestWhere(Temp):
    def test_the_library_stays_in_the_tool_folder(self):
        from partestimator import shopdir

        tool = self.dir / "PartEstimator-1.2"
        with mock.patch.object(shopdir, "tool_dir", return_value=tool), \
                mock.patch.dict(os.environ, {tuning.ENV_DIR: "", shopdir.ENV_DIR: ""}):
            self.assertEqual(tuning.tuning_dir(), tool / "shop" / "tuning")

    def test_other_copies_of_the_tool_are_found(self):
        parent = self.dir / "Downloads"
        here, old = parent / "PartEstimator-1.2", parent / "PartEstimator-1.1"
        older = parent / "PartEstimator-1.0"
        here.mkdir(parents=True)
        make_library(older / "tuning", n=1)
        make_library(old / "tuning", n=1)
        os.utime(older / "tuning" / tuning.LIBRARY_FILE, (1_000_000, 1_000_000))
        (parent / "unrelated").mkdir()
        with mock.patch.object(tuning, "tool_dir", return_value=here):
            self.assertEqual(tuning.other_libraries(here / "tuning"),
                             [old / "tuning", older / "tuning"])     # newest first
            self.assertEqual(tuning.other_libraries(old / "tuning"), [older / "tuning"])


class TestImport(Temp):
    def test_parts_and_tuning_come_into_an_empty_library(self):
        src = make_library(self.dir / "old", n=3)
        tuning.write_overrides({
            "calibrate_roughing": tuning.Override("calibrate_roughing", 1.4, "fit"),
            "spindle_hp": tuning.Override("spindle_hp", 30.0, "manual")}, src.folder)
        (src.folder / tuning.SUMMARY_FILE).write_text('{"parts": 3}', encoding="utf-8")
        dest = tuning.Library(self.dir / "new")
        res = tuning.import_library(src.folder, dest)
        self.assertEqual(res.added, ["p0", "p1", "p2"])
        again = tuning.Library.load(dest.folder)
        self.assertEqual([e.measured_min for e in again.entries], [10.0, 11.0, 12.0])
        self.assertTrue(all(again.load_snapshot(e) for e in again.entries))
        _prof, state = tuning.load_tuned_profile(dest.folder)
        self.assertEqual(state.fitted, {"calibrate_roughing": 1.4})
        self.assertEqual(state.manual, {"spindle_hp": 30.0})
        self.assertTrue((dest.folder / tuning.SUMMARY_FILE).is_file())
        self.assertIn("Imported 3 parts", res.text())

    def test_a_merge_keeps_what_is_here(self):
        dest = make_library(self.dir / "new", n=2, measured=50.0)
        tuning.write_overrides({"tool_change_s": tuning.Override("tool_change_s", 20.0, "fit")},
                               dest.folder)
        src = make_library(self.dir / "old", n=3, measured=10.0)      # p0, p1 clash
        lone = tuning.Entry(part="nogeo", id="nogeo", material=AL, stock_size="1 x 4 x 6")
        src.entries.append(lone)
        src.save()
        tuning.write_overrides({
            "calibrate_roughing": tuning.Override("calibrate_roughing", 1.4, "fit"),
            "spindle_hp": tuning.Override("spindle_hp", 30.0, "manual")}, src.folder)
        res = tuning.import_library(src.folder / tuning.LIBRARY_FILE, dest)
        self.assertEqual(res.added, ["p2"])
        self.assertEqual(res.already, ["p0", "p1"])
        self.assertEqual(res.missing, ["nogeo"])
        merged = tuning.Library.load(dest.folder)
        self.assertEqual(merged.find("pid0").measured_min, 50.0)
        _prof, state = tuning.load_tuned_profile(dest.folder)
        self.assertEqual(state.fitted, {"tool_change_s": 20.0})
        self.assertEqual(state.manual, {"spindle_hp": 30.0})
        self.assertTrue(any("fit again" in s for s in res.settings))

    def test_refused(self):
        lib = make_library(self.dir / "lib", n=1)
        with self.assertRaises(ValueError):
            tuning.import_library(self.dir / "nothing", lib)
        with self.assertRaises(ValueError):
            tuning.import_library(lib.folder, lib)


class TestOlderRecords(Temp):
    def test_what_counts_as_older(self):
        self.assertFalse(tuning.is_outdated(snapshot()))
        self.assertTrue(tuning.is_outdated(snapshot(current=False)))
        legacy_but_complete = snapshot(current=False, area_planar_in2=4.0, access_checked=1,
                                       detail_region_count=8, envelope_t_in=0.5,
                                       access_blend_concave_in2=0.0,
                                       access_wall_pass_length_in=0.0)
        self.assertFalse(tuning.is_outdated(legacy_but_complete))
        before_detail = {**snapshot(), "analysis": 3}
        self.assertTrue(tuning.is_outdated(before_detail))
        self.assertTrue(tuning.is_outdated({**snapshot(), "analysis": 1}))
        # Version 7 only changes files read as splines: a version-6 record
        # is outdated only if most of its surface was read that way.
        v6 = {**snapshot(), "analysis": 6}
        self.assertFalse(tuning.is_outdated(v6))
        self.assertFalse(tuning.read_as_splines(v6))
        splined = {**v6, "features": {**v6["features"], "surface_area_in2": 100.0,
                                      "area_freeform_in2": 90.0}}
        self.assertTrue(tuning.is_outdated(splined))
        self.assertTrue(tuning.read_as_splines(splined))
        self.assertFalse(tuning.read_as_splines({**splined, "analysis": 7}))
        self.assertFalse(tuning.is_outdated(None))

    def test_capture_records_the_analysis(self):
        try:
            from partestimator.machining.geometry import derived  # noqa: F401
        except ImportError:
            self.skipTest("the analysis needs the CAD kernel")
        with mock.patch("partestimator.machining.geometry.derived.compute_derived_features",
                        return_value={"volume_in3": 1.0}):
            snap = tuning.capture({"holes": []}, stock=None)
        self.assertEqual(snap["analysis"], tuning.ANALYSIS_VERSION)

    def test_refresh_keeps_the_inputs_and_replaces_the_geometry(self):
        lib = make_library(self.dir / "lib", n=4, current=False)
        step = self.dir / "part.step"
        step.write_bytes(b"ISO-10303-21; one")
        good = lib.entries[0]
        good.id, good.source_file = tuning.file_id(step), str(step)
        lib.save_snapshot(good, snapshot(current=False))
        changed = lib.entries[1]
        changed.source_file = str(step)                    # but its id is another file's
        lib.entries[2].source_file = str(self.dir / "gone.step")
        lib.save()
        fresh = snapshot(volume_in3=7.0)

        def fake_capture(paths, **_kw):
            return {p: {"snapshot": fresh, "stock": ("plate", "9 x 9 x 9", "")} for p in paths}

        with mock.patch.object(tuning, "capture_files", side_effect=fake_capture) as cap:
            done, skipped = tuning.refresh_entries(lib, lib.entries[:3])
        self.assertEqual(done, ["p0"])
        self.assertIn("changed", skipped["p1"])
        self.assertIn("no longer there", skipped["p2"])
        self.assertEqual(cap.call_count, 1)
        back = tuning.Library.load(lib.folder)
        e = back.find(good.id)
        self.assertEqual(back.load_snapshot(e)["features"]["volume_in3"], 7.0)
        self.assertFalse(tuning.is_outdated(back.load_snapshot(e)))
        self.assertEqual(e.stock_size, "1 x 4 x 6")       # what was entered stays
        self.assertEqual(e.measured_min, 10.0)


class TestCli(Temp):
    def run_cli(self, *argv):
        from partestimator import __main__ as cli

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(["tune", "--dir", str(self.dir / "lib"), *argv])
        return rc, out.getvalue() + err.getvalue()

    def test_import_and_refresh(self):
        make_library(self.dir / "old", n=2, current=False)
        rc, out = self.run_cli("--import", str(self.dir / "old"))
        self.assertEqual(rc, 0, out)
        self.assertIn("Imported 2 parts", out)
        self.assertIn("older version", out)
        rc, out = self.run_cli("--refresh")
        self.assertEqual(rc, 0, out)
        self.assertIn("no longer there", out)
        rc, out = self.run_cli("--import", str(self.dir / "missing"))
        self.assertEqual(rc, 2)
        lib = tuning.Library.load(self.dir / "lib")
        for e in lib.entries:
            lib.save_snapshot(e, snapshot())
        rc, out = self.run_cli("--refresh")
        self.assertIn("nothing to refresh", out)


if __name__ == "__main__":
    unittest.main()
