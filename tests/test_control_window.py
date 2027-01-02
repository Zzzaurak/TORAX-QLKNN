"""Target times and additive contributions for the local numerical comparison."""

import unittest

import numpy as np

from four import conditional as c
from four.control_window import SLOTS, configuration, decomposition, schedule
from four.regimes import time_grid


class Window(unittest.TestCase):
    def test_grids(self):
        self.assertEqual(len(set(SLOTS)), 7)
        for key in ("u64", "u128", "u256", "a122", "a244"):
            t = schedule(key)
            self.assertEqual(len(t), int(key[1:]) + 1)
            self.assertEqual((t[0], t[-1]), (24.0, 26.0))
        z = time_grid(2)
        np.testing.assert_array_equal(schedule("u64"), z[(z >= 24) & (z <= 26)])
        for a, b in (("u64", "u128"), ("u128", "u256"), ("a122", "a244")):
            np.testing.assert_allclose(schedule(a), schedule(b)[::2], rtol=0.0, atol=1.0e-10)
        with self.assertRaises(ValueError):
            schedule("unplanned")

    def test_restoration(self):
        plan = {"targets": schedule("a244"), "stabilizer": [10.0, 5.0]}
        original = (c.change, c.grid, c.local_refine.time_grid)
        with self.assertRaises(RuntimeError), configuration(plan), c.resolution(2):
            np.testing.assert_array_equal(c.local_refine.time_grid(4), plan["targets"])
            raise RuntimeError
        self.assertEqual(original, (c.change, c.grid, c.local_refine.time_grid))

    def test_signed_projection(self):
        a = np.array([10.0, 0.0])
        b = np.array([8.0, 2.0])
        d = np.array([13.0, 3.0])
        x = np.array([7.0, 9.0])
        q = np.zeros(2)
        rows = decomposition(a, b, d, x, q)
        np.testing.assert_allclose([v["projection"] for v in rows], [4.0, -1.0, 7.0])
        self.assertEqual(rows[-1]["orthogonal"], 9.0)
        for r in decomposition(a, b, d, x, a):
            self.assertIsNone(r["projection"])
        with self.assertRaises(ValueError):
            decomposition(a, b[:1], d, x, q)
