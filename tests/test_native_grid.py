"""Exercise native cap replay without launching a transport solver."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from four.integrators import State, work
from four.native_grid import forecast, policies


class NativeGrid(unittest.TestCase):
    def test_caps_and_resumption(self):
        def make(power):
            def forward(x, h):
                return State(None, x.t + h, x.profiles + power * h * 0.001, 1, 1)

            return State(None, 0.0, np.ones((25, 3))), forward

        with (
            TemporaryDirectory() as folder,
            patch("four.native_grid.score", lambda power, z: work(z)),
            redirect_stdout(StringIO()),
        ):
            path = Path(folder)
            args = (path, "binding", make, 17, "short", np.ones(25) / 25, np.ones(3))
            saved, rows = forecast(*args)
            self.assertEqual([r["calls"] for r in rows], [64 + 39, 64 + 78, 64 + 156])
            self.assertEqual([r["prefix_gap"] for r in rows], [0.0] * 3)
            with patch("four.native_grid.controller", side_effect=RuntimeError("Already complete")):
                self.assertEqual((saved, rows), forecast(*args))
            (path / "17_short_half.npz").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Changed model trajectory"):
                forecast(*args)

    def test_both_startups(self):
        for k, x in (("resolved", 0.125), ("short", 1 / 32)):
            items = policies(k)
            self.assertEqual([d.start for d in items.values()], [x] * 3)
            self.assertEqual([d.cap for d in items.values()], [2, 1, 0.5])
        with self.assertRaises(ValueError):
            policies("speed4")


if __name__ == "__main__":
    unittest.main()
