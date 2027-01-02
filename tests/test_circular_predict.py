import unittest

import numpy as np

from four import circular_predict as h


class ForecastTests(unittest.TestCase):
    def test_free(self):
        t = np.r_[np.arange(0.0, 2.0, 1 / 64), np.arange(2.0, 81.0, 1.0)]
        c = np.column_stack([t[:-1], t[1:], np.diff(t), np.ones((len(t) - 1, 2))])
        x = np.ones((len(t), 25, 3))
        y = h.check("free", x[0], x[1:], c)
        self.assertEqual(y.shape, (41, 25, 3))
        c[50, 2] = 0.1
        with self.assertRaises(AssertionError):
            h.check("free", x[0], x[1:], c)

    def test_settings(self):
        self.assertEqual(h.settings("restart"), (22.0, 24.0, 1 / 32, 1 / 32))
        self.assertEqual(h.settings("free"), (0.0, 80.0, 1 / 64, 1.0))
        self.assertEqual(h.settings("displaced"), (0.0, 4.0, 1 / 64, 1.0))
        for k in ("p19", "p17", "p21", "p23"):
            self.assertEqual(h.settings(k), (0.0, 80.0, 1 / 64, 0.25))
        with self.assertRaises(ValueError):
            h.settings("dormant")
