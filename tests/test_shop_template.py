"""The shop folder template in the repository stays in step with the files
the program reads: same headers, example rows that load, and nothing that
would turn into a real tool if the template were copied as it is."""
from __future__ import annotations

import csv
import unittest
from pathlib import Path

from partestimator.smt import tooling

TEMPLATE = Path(__file__).resolve().parents[1] / "shop_template"


def _header(path: Path) -> tuple[str, ...]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return tuple(next(csv.reader(fh)))


class TestShopTemplate(unittest.TestCase):
    def test_headers_match_the_program(self):
        for name, header in (("punches.csv", tooling.PUNCH_HEADER),
                             ("dies.csv", tooling.DIE_HEADER),
                             ("punches_example.csv", tooling.PUNCH_HEADER),
                             ("dies_example.csv", tooling.DIE_HEADER)):
            self.assertEqual(_header(TEMPLATE / name), header, name)

    def test_real_files_are_empty(self):
        lib, problems = tooling.load_library(TEMPLATE)
        self.assertEqual(problems, [])
        self.assertEqual((lib.punches, lib.dies), ([], []))

    def test_example_rows_load(self):
        punches, p1 = tooling._read(TEMPLATE / "punches_example.csv", tooling.parse_punch)
        dies, p2 = tooling._read(TEMPLATE / "dies_example.csv", tooling.parse_die)
        self.assertEqual(p1 + p2, [])
        self.assertTrue(punches and dies)
        self.assertTrue(any(p.style == "gooseneck" for p in punches))
        self.assertTrue(all(x.name.startswith("EX-") for x in punches + dies))

    def test_tuning_folder_has_no_library(self):
        self.assertTrue((TEMPLATE / "tuning").is_dir())
        self.assertFalse((TEMPLATE / "tuning" / "parts.csv").exists())


if __name__ == "__main__":
    unittest.main()
