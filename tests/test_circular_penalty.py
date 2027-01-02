import unittest

import numpy as np

from four import circular_penalty as fit
from qlk711.flux import Batch


class Penalty(unittest.TestCase):
    def test_normalization(self):
        x = np.ones((4, 10))
        y = np.ones((4, 3))
        old = Batch(x, y, y, np.ones(4))
        extra = Batch(x * 2, 2 * y, y, np.ones(4))
        for strength in (1, 16, 256):
            data = fit.bank(old, extra, strength)
            np.testing.assert_array_equal(data.y[:4], y)
            np.testing.assert_array_equal(data.x[4:], 2 * x)
            self.assertAlmostEqual(data.weight.mean(), 1.0)
            self.assertEqual(data.weight[0] / data.weight[-1], strength)
            if strength == 1:
                np.testing.assert_array_equal(data.weight, np.ones(8))
        with self.assertRaises(ValueError):
            fit.bank(old, extra, 0)
        np.testing.assert_array_equal(old.weight, np.ones(4))

    def test_inventory(self):
        self.assertEqual(len(set(fit.MODELS)), 37)
        self.assertEqual(len(fit.MEANS), 6)
        for k in ("full", "late"):
            self.assertEqual(sum(k in x for x in fit.MEMBERS), 15)
            self.assertIn(k + "1_avg", fit.MODELS)
