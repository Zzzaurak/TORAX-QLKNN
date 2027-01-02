import unittest
from itertools import product

import numpy as np

from four import audit_deployed as a


class DeployedTests(unittest.TestCase):
    def test_score(self):
        y = np.ones((41, 16, 3))
        x = y.copy()
        x[10:12, :, 1] += 1
        x[-1, :, 2] += 1
        m = a.metrics(x, y, np.ones((41, 16)) / 16, np.ones(3))
        self.assertAlmostEqual(m["te"], np.sqrt(0.05))
        self.assertAlmostEqual(m["score"], 0.025)
        self.assertEqual(m["te_omit"], 0)
        self.assertEqual(m["ne_to78"], 0)
        self.assertEqual(m["te24"], 0)

    def test_clock(self):
        t = np.r_[np.arange(0, 2, 1 / 64), np.arange(2, 80.5, 0.5)]
        c = np.column_stack(
            [t[:-1], t[1:], np.diff(t), np.ones((len(t) - 1, 2)), np.zeros(len(t) - 1)]
        )
        self.assertEqual(a.clock(c, "half"), 128)
        with self.assertRaises(AssertionError):
            a.clock(c, "quarter")
        c[-1, 1] -= 0.05
        with self.assertRaises(ValueError):
            a.clock(c, "half")

    def test_selection_and_leave_one_out(self):
        cube = {
            k: dict.fromkeys(a.TOTALS, 1.0) for k in product(a.ARMS, a.ORDERS, a.POWERS)
        }
        for mw in a.TEST:
            for i in a.ORDERS:
                cube[a.D, i, mw]["te"] = 20.0
        cube[a.D, 2, 19].update(ne=20.0, te=0.01, score=0.1)
        table = a.tables_for(cube)
        self.assertEqual(len(table["cells"]), 42)
        self.assertEqual(len(table["selection"]), 12)
        self.assertEqual(len(table["effects"]), 325)
        best = table["selection"][0]
        self.assertEqual((best["sampler"], best["strategy"]), a.D)
        self.assertEqual(best["te"], 20.0)
        self.assertNotEqual(table["selection"][1]["sampler"], "D")
        self.assertEqual(table["selection"][6]["sampler"], "A")
        cube[a.D, 0, 17] = None
        self.assertIsNone(a.tables_for(cube)["selection"][0]["te"])
