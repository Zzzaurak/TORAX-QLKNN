import unittest
from copy import deepcopy

import numpy as np

from four import circular_ramp as r


class CircularResponse(unittest.TestCase):
    def test_forcing(self):
        trial = {"sources": {"generic_heat": {"P_total": 20e6, "w": 0.23}}}
        before = deepcopy(trial)
        for case, p in (("up", 24.0), ("down", 16.0)):
            change = r.changed(trial, case)
            y = change["sources"]["generic_heat"]
            self.assertEqual(y["w"], 0.23)
            self.assertEqual(
                y["P_total"],
                {"0": 2.0e7, "22": 2.0e7, "24": p * 1.0e6, "80": p * 1.0e6},
            )
        self.assertEqual(trial, before)

    def test_grid_and_protocol(self):
        for level in (4, 8):
            t = r.cond.grid(level)
            window = t[(t >= 22) & (t <= 24)]
            self.assertEqual(len(window), level * 32 + 1)
            np.testing.assert_allclose(np.diff(window), 1 / (16 * level))
        with self.assertRaises(ValueError):
            r.context(None, "other")
        self.assertEqual(r.prior.CASES, ("control", "current"))
