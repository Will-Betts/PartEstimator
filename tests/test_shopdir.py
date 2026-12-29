"""The shop folder, and the one-time move of the old loose files into it.

Every case builds an old-style tool folder in a temp directory; nothing here
touches the real one.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from partestimator import shopdir


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestMigrate(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.shop = self.root / "shop"

    def migrate(self):
        return shopdir.migrate(self.root, self.shop)

    def test_flat_old_layout(self):
        _write(self.root / "settings.json", "{}")
        _write(self.root / "custom_extrusions.csv", "name\n")
        _write(self.root / "tuning" / "parts.csv", "id\n")
        _write(self.root / "tuning" / "captured" / "a.json", "{}")
        log = self.migrate()
        self.assertTrue(log)
        self.assertTrue((self.shop / "settings.json").is_file())
        self.assertTrue((self.shop / "custom_extrusions.csv").is_file())
        self.assertTrue((self.shop / "tuning" / "parts.csv").is_file())
        self.assertTrue((self.shop / "tuning" / "captured" / "a.json").is_file())
        self.assertFalse((self.root / "settings.json").exists())
        self.assertFalse((self.root / "tuning").exists())
        note = (self.root / shopdir.NOTE_NAME).read_text(encoding="utf-8")
        self.assertIn(str(self.shop), note)
        self.assertIn("settings.json", note)

    def test_library_unzipped_one_level_down(self):
        """tuning\\tuning\\ holds the library; tuning\\ideal_start\\ holds
        shop starting values on their own."""
        old = self.root / "tuning"
        _write(old / "tuning" / "parts.csv", "id\n1\n")
        _write(old / "tuning" / "shop_tuning.csv", "k,v\n")
        _write(old / "tuning" / "captured" / "a.json", "{}")
        _write(old / "ideal_start" / "shop_start.csv", "start\n")
        self.migrate()
        new = self.shop / "tuning"
        self.assertEqual((new / "parts.csv").read_text(encoding="utf-8"), "id\n1\n")
        self.assertTrue((new / "shop_tuning.csv").is_file())
        self.assertTrue((new / "captured" / "a.json").is_file())
        self.assertEqual((new / "shop_start.csv").read_text(encoding="utf-8"), "start\n")
        self.assertFalse(old.exists())

    def test_start_values_replace_the_librarys_own(self):
        old = self.root / "tuning"
        _write(old / "lib" / "parts.csv")
        _write(old / "lib" / "shop_start.csv", "old\n")
        _write(old / "ideal" / "shop_start.csv", "ideal\n")
        self.migrate()
        self.assertEqual((self.shop / "tuning" / "shop_start.csv")
                         .read_text(encoding="utf-8"), "ideal\n")

    def test_two_start_folders_are_not_guessed(self):
        old = self.root / "tuning"
        _write(old / "parts.csv")
        _write(old / "a" / "shop_start.csv", "a\n")
        _write(old / "b" / "shop_start.csv", "b\n")
        log = self.migrate()
        self.assertTrue(any("more than one" in line for line in log))
        self.assertFalse((self.shop / "tuning" / "shop_start.csv").exists())
        # Moved along with the library, so nothing is lost.
        self.assertTrue((self.shop / "tuning" / "a" / "shop_start.csv").is_file())

    def test_leftovers_are_kept_not_lost(self):
        old = self.root / "tuning"
        _write(old / "lib" / "parts.csv")
        _write(old / "other" / "notes.txt", "keep me")
        _write(old / "other" / "more" / "x.csv", "1")
        self.migrate()
        rest = self.shop / "tuning (old folder)"
        self.assertEqual((rest / "other" / "notes.txt").read_text(encoding="utf-8"),
                         "keep me")
        self.assertFalse(old.exists())

    def test_never_overwrites(self):
        _write(self.root / "settings.json", "old")
        _write(self.shop / "settings.json", "new")
        _write(self.root / "tuning" / "parts.csv", "old")
        _write(self.shop / "tuning" / "parts.csv", "new")
        log = self.migrate()
        self.assertEqual((self.shop / "settings.json").read_text(encoding="utf-8"), "new")
        self.assertEqual((self.root / "settings.json").read_text(encoding="utf-8"), "old")
        self.assertEqual((self.root / "tuning" / "parts.csv").read_text(encoding="utf-8"),
                         "old")
        self.assertEqual(sum("kept" in line for line in log), 2)

    def test_nothing_to_move_does_nothing(self):
        self.assertEqual(self.migrate(), [])
        self.assertFalse(self.shop.exists())
        self.assertFalse((self.root / shopdir.NOTE_NAME).exists())

    def test_runs_once(self):
        _write(self.root / "settings.json", "{}")
        self.assertTrue(self.migrate())
        self.assertEqual(self.migrate(), [])


class TestLocations(unittest.TestCase):
    def test_default_is_beside_the_launcher(self):
        with mock.patch.dict(os.environ, {"PE_SHOP_DIR": ""}):
            self.assertEqual(shopdir.shop_dir(), shopdir.tool_dir() / "shop")

    def test_env_override(self):
        with mock.patch.dict(os.environ, {"PE_SHOP_DIR": "C:/elsewhere/shop"}):
            self.assertEqual(shopdir.shop_dir(), Path("C:/elsewhere/shop"))

    def test_tuning_library_lives_in_the_shop_folder(self):
        from partestimator.machining import tuning

        with mock.patch.dict(os.environ, {"PE_SHOP_DIR": "C:/s", "PE_TUNING_DIR": ""}):
            self.assertEqual(tuning.tuning_dir(), Path("C:/s/tuning"))
        with mock.patch.dict(os.environ, {"PE_SHOP_DIR": "C:/s",
                                          "PE_TUNING_DIR": "D:/t"}):
            self.assertEqual(tuning.tuning_dir(), Path("D:/t"))

    def test_settings_and_extrusions_default_to_the_shop_folder(self):
        from partestimator import settings
        from partestimator.machining.geometry import extrusions

        with mock.patch.dict(os.environ, {"PE_SHOP_DIR": "C:/s"}):
            self.assertEqual(settings._default_path(), Path("C:/s/settings.json"))
            self.assertEqual(extrusions._custom_default(),
                             Path("C:/s/custom_extrusions.csv"))

    def test_tooling_library_lives_in_the_shop_folder(self):
        from partestimator.smt import tooling

        with mock.patch.dict(os.environ, {"PE_SHOP_DIR": "C:/s"}):
            self.assertEqual(tooling.library_dir(), Path("C:/s"))


if __name__ == "__main__":
    unittest.main()
