"""A repeated scan comparison matches solutions within a radial face and wave number."""

import unittest

import numpy as np

from four import audit_rank_repeat as a
from four import rank_repeat as driver


class Probe(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(len(list(a.groups())), 20)
        for n in a.LEVELS:
            items = list(driver.blocks(n))
            self.assertEqual(len(items), 6)
            for label, mode, times in items:
                self.assertEqual(times, a.TS[::-1] if label == "reverse" else a.TS)
                self.assertIn(mode, a.LABELS)

    def test_two_roots(self):
        x = np.ones((2, 17, 16), dtype=complex)
        x[1] = 2 + 4j
        z = x[::-1].copy()
        z[:, 1:3] = x[:, 1:3]
        self.assertEqual(a.root_gap(x, z)["root_changes"], 0)
        z[0, 4, 6] += 0.5j
        result = a.root_gap(x, z)
        self.assertEqual(result["root_changes"], 1)
        self.assertEqual(result["root_face"], 11)
        self.assertEqual(result["wave_index"], 6)

    def test_relative(self):
        f = np.ones((3, 17))
        g = f.copy()
        g[1, 5] = 3.0
        d = a.delta(f, g)
        self.assertEqual((d["exact"], d["face"], d["channel"]), (50, 12, "electron"))
        self.assertAlmostEqual(d["relative"], 2 / np.sqrt(17))
