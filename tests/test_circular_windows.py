import unittest

import numpy as np

from four import circular_windows as cw


class WindowsTests(unittest.TestCase):
    def test_ranges(self):
        t = cw.time_grid(2)
        for k in cw.SPAN:
            idx, w = cw.segment(t, k)
            self.assertEqual(len(idx), cw.NODES[k])
            self.assertEqual((t[idx[0]], t[idx[-1]]), cw.SPAN[k])
            self.assertAlmostEqual(np.sum(w), 1)
            self.assertAlmostEqual(w @ t[idx], np.mean(cw.SPAN[k]))
            self.assertLessEqual(t[idx[-1]], 18.0)
        with self.assertRaises(AssertionError):
            cw.segment(t[t < 18], "full")
        with self.assertRaises(ValueError):
            cw.segment(t, "later")
