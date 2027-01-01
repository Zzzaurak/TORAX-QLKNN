"""Native single-file integration controls, including schedule and archive checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from four.integrators import State, work
from four.native_profile import inputs, source, trajectory


class NativeProfile(unittest.TestCase):
    def test_startup_and_restart(self):
        initial = State(None, 0.0, np.ones((25, 3)))

        def step(old, h):
            return State(None, old.t + h, old.profiles + h * 0.003, 1, 1)

        with (
            TemporaryDirectory() as folder,
            patch("four.native_profile.score", lambda mw, z: work(z)),
        ):
            for n in (64, 128, 256):
                args = Path(folder), "key", 19, n, initial, step, np.ones(25) / 25, np.ones(3)
                fp, item = trajectory(*args)
                self.assertEqual(item["calls"], n + 78)
                with patch("four.native_profile.controller", side_effect=AssertionError):
                    self.assertEqual(trajectory(*args), (fp, item))
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    trajectory(Path(folder), "other", *args[2:])
                fp.with_suffix(".npz").write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "Changed trajectory"):
                    trajectory(*args)

    def test_reject_invalid_selection(self):
        with self.assertRaises(ValueError):
            source(20)
        with TemporaryDirectory() as folder:
            model = Path(folder) / "fixture.qlknn"
            model.touch()
            for powers, counts in [
                ([], [64]),
                ([17, 17], [64]),
                ([19], []),
                ([17], [64, 64]),
                ([19], [127]),
            ]:
                with self.subTest(powers=powers, counts=counts), self.assertRaises(ValueError):
                    inputs(model, powers, counts)

    def test_failed_solver_not_scored(self):
        initial = State(None, 0.0, np.ones((25, 3)))

        def step(old, h):
            raise ArithmeticError("nonconvergence")

        with (
            TemporaryDirectory() as folder,
            patch("four.native_profile.score", side_effect=AssertionError),
        ):
            fp, item = trajectory(
                Path(folder), "key", 17, 128, initial, step, np.ones(25) / 25, np.ones(3)
            )
            self.assertFalse(item["complete"])
            self.assertFalse(fp.with_suffix(".npz").exists())


if __name__ == "__main__":
    unittest.main()
