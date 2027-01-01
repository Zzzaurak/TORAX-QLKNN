"""Only the first failing, same-history interval may trigger the extra solve."""

import unittest

import numpy as np

from four.conditional import grid, refinement
from four.first_finer import eligible, key


class FirstFlagTests(unittest.TestCase):
    def test_does_not_select_by_endpoint(self):
        t = grid(8)
        interval = t[(t >= 4) & (t <= 6)]
        w = np.zeros(25)
        w[6:22] = 1 / 16
        v = np.broadcast_to([1.0, 2.0, 1.0e19], (len(interval), 25, 3)).copy()
        old = {"t": interval[::2], "y": v[::2].copy()}
        new = {"t": interval, "y": v}
        truth = {"weight": w, "volume": np.ones((len(interval[::4]), 25))}
        self.assertFalse(eligible(refinement(old, new, truth)))
        old["y"][1, :, 1] += 0.03
        stats = refinement(old, new, truth)
        self.assertEqual(stats["at_end"], 0.0)
        self.assertTrue(eligible(stats))
        self.assertEqual(stats["when"], old["t"][1])
        self.assertTrue(eligible({"passed": False, "peak": 0.01}))

    def test_first_grid_and_window_identity(self):
        self.assertEqual(key("wave", 14), "wave-14")
        for case, start in [("typo", 4), ("control", 1), ("density", 80)]:
            with self.assertRaises(ValueError):
                key(case, start)
        np.testing.assert_array_equal(grid(8)[::2], grid(4))
        np.testing.assert_array_equal(grid(8)[1::2], 0.5 * (grid(4)[1:] + grid(4)[:-1]))
