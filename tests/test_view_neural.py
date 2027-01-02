"""The explorer needs only per-time errors and solver costs, with explicit missing rows."""

import unittest
from itertools import product

import numpy as np

from four import view_neural as view


class Traces(unittest.TestCase):
    def test_missing(self):
        self.assertIsNone(view.contents(None, None))

    def test_one_pair(self):
        a = view.audit
        z = {}
        runs = {}
        y = np.ones((41, 16, 3))
        for mw, grid in product(a.POWERS, a.GRIDS):
            ref = a.reference_key(mw, grid)
            z[ref] = y
            z[ref + "_weight"] = np.full((41, 16), 1 / 16)
        for mw, k, clock in product(a.POWERS, a.MASKS, a.SCHEMES):
            key = a.names("0", mw, clock, k)
            v = y.copy()
            v[1:, :, 1] += int(k, 2)
            z[key] = v
            runs[key] = {
                "fine": [0.0, int(k, 2), 0.0],
                "calls": 100,
                "inner": 300,
                "complete": True,
            }
        omitted = a.names("0", 17, "regular", "100")
        del z[omitted]
        runs[omitted]["complete"] = False
        q = view.pack(z, runs, ["0"])
        self.assertEqual((q["failures"], len(q["runs"])), (1, 63))
        self.assertNotIn(omitted, q["runs"])
        key = a.names("0", 19, "compact", "010")
        self.assertEqual(q["runs"][key]["fine"][1], [2.0] * 40)
        z[key][1, 0, 1] += 0.1
        with self.assertRaises(AssertionError):
            view.pack(z, runs, ["0"])
