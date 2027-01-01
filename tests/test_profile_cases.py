"""Check fine-cap control files, differences, missing attempts and bindings."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four.native_profile import STEPS
from four.profile_cases import CONTROLS, forecast
from four.profile_scores import compare


class TestProfileCases(unittest.TestCase):
    def test_effect_orientation(self):
        data = {
            (key, n): dict(te=n / 128 + index)
            for index, key in enumerate(CONTROLS)
            for n in STEPS
        }
        entries = compare(data)
        self.assertEqual(len(entries), 20)
        for e in entries:
            self.assertEqual(
                e["te"],
                data[e["candidate"], e["n"]]["te"] - data[e["baseline"], e["prior_n"]]["te"],
            )
        empty = compare({k: None for k in product(CONTROLS, STEPS)})
        self.assertTrue(all(not x["complete"] and "te" not in x for x in empty))

    def test_verified_substeps_and_resume(self):
        def runner(h, b):
            self.assertEqual(b, 1.0)
            n = int(2 / h)
            grid = np.r_[np.linspace(0.0, 2.0, n + 1), np.arange(3.0, 81.0)]
            goals = np.searchsorted(grid, np.arange(0, 81, 2))
            calls = np.column_stack(
                (
                    grid[:-1],
                    grid[1:],
                    np.diff(grid),
                    np.ones((len(grid) - 1, 2)),
                    np.zeros(len(grid) - 1),
                )
            )
            return 40, len(calls), False, np.ones((len(calls), 25, 3)), calls, goals

        def fail(h, b):
            raise AssertionError("Resubmitted")

        with TemporaryDirectory() as home, redirect_stdout(StringIO()):
            for name in ["uniform", "twice", "fourfold"]:
                args = Path(home), "primary0", "control", name
                tail = np.ones((25, 3)), np.ones(25) / 25, np.ones(3)
                tag, digest = forecast(*args, "k", runner, *tail)
                self.assertEqual((tag, digest), forecast(*args, "k", fail, *tail))
                with self.assertRaisesRegex(ValueError, "Wrong linked"):
                    forecast(*args, "l", fail, *tail)
                (Path(home) / (tag + ".npz")).write_bytes(b"error")
                with self.assertRaisesRegex(ValueError, "Modified time"):
                    forecast(*args, "k", fail, *tail)


if __name__ == "__main__":
    unittest.main()
