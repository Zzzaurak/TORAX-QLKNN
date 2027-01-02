"""The second half of each geometry batch changes source, not the paired permutation."""

import unittest

import numpy as np

from four import geometry_fit as fit
from four import geometry_pool as pool
from four.heat_location import limits


class Fit(unittest.TestCase):
    def test_pool(self):
        t = limits(2)[0]
        w = pool.timing(t)
        self.assertAlmostEqual(w @ t, 2.0)
        self.assertAlmostEqual(w.sum(), 1.0)
        with self.assertRaises(AssertionError):
            pool.timing(np.arange(463))

    def test_draws(self):
        self.assertEqual(len(set(fit.MODELS)), 25)
        self.assertEqual(len(set(fit.MEMBERS)), 20)
        s = fit.schedules(302209, pool.SAMPLES)
        self.assertEqual(len(s), 5)
        self.assertEqual(len({tuple(r["hashes"]) for r in s.values()}), 5)
        for v in s.values():
            self.assertEqual(v["unique"], 7871)
            self.assertEqual(v["draws"], 153600)
            self.assertEqual(v["counts"], [19, 20])
        a, b, c = fit.order(fit.SEEDS[0], 302209, pool.SAMPLES)
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.shape, c.shape)
        self.assertTrue(np.all(b < 302209))
        self.assertEqual(len(set(c.ravel())), pool.SAMPLES)
