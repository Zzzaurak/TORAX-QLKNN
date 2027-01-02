"""The 22 s truth is an initial state. The 4 s placement prediction must start at t=0."""

import unittest

import numpy as np

from four import geometry_predict as g


class Prediction(unittest.TestCase):
    def test_fixed_clocks(self):
        self.assertEqual(len(g.CASES) * len(g.fit.MODELS), 150)
        for k in g.CASES:
            a, b, first, late = g.parameters(k)
            times = (
                np.arange(a, b + late, late)
                if a
                else np.r_[np.arange(0.0, 2.0, first), np.arange(2.0, b + late, late)]
            )
            c = np.c_[
                times[:-1], times[1:], np.diff(times), np.ones((len(times) - 1, 2))
            ]
            x = np.broadcast_to(1 + times[:, None, None], (len(times), 25, 3))
            z = g.check(k, x[0], x[1:], c)
            np.testing.assert_array_equal(z[:, 0, 0] - 1, np.arange(a, b + 1, 2))
            c[0, 2] *= 0.5
            with self.assertRaises(AssertionError):
                g.check(k, x[0], x[1:], c)
