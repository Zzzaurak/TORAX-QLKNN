"""Convert native density units once, check the mask, and reject incompatible integration."""

import unittest

import numpy as np

from four.apply_offset import convert
from four.integrators import State, controller
from four.startup_shape import Startup


class NativeConversion(unittest.TestCase):
    def test_units_and_timing(self):
        v = np.array([1.0, 2.0, 3.0e19])
        start = State(None, 0.0, np.tile(v, (25, 1)))
        w = np.zeros(25)
        w[6:22] = 1 / 16

        def step(o, h):
            return State(None, o.t + h, o.profiles.copy(), 1, 1)

        def run(k):
            return controller(start, step, Startup(k), w, np.ones(3))

        z = run("twice")
        a = np.ones((3, 41, 16, 3))
        b = {"weight": np.full((41, 16), 1 / 16), "truth": a, "prediction": a.copy()}
        out = convert(b, z, w, 17)
        np.testing.assert_array_equal(out["raw"][40, 15], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(out["raw"], out["offset20"])
        with self.assertRaises(AssertionError):
            convert(b, run("uniform"), w, 17)
        with self.assertRaises(ValueError):
            convert(b, z, np.ones(25) / 25, 17)
        with self.assertRaises(ValueError):
            convert(b, z, w, 20)
