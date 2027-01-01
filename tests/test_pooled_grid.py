"""Parameter averaging and profile averaging must remain distinct controls."""

from itertools import product
from unittest import TestCase

import numpy as np

from four.pooled_grid import LATER, PAIRS, ROLES, SEEDS, paired
from multistep.metrics import UNITS


class Deployment(TestCase):
    def test_three_averages(self):
        rho = (np.arange(25) + 0.5) / 25
        reference = np.tile(UNITS, (3, 25, 1))
        stages = []
        for i in (1, 2):
            v = np.tile(UNITS, (2 * i + 1, 25, 1))
            stages.append(
                {
                    "rho": rho,
                    "t": np.arange(len(v)) * 2 / i,
                    "indices": np.arange(3) * i,
                    "volume": np.ones(v.shape[:2]),
                    "y": v,
                }
            )
        source = {}
        avg = {}
        for role, name in product(ROLES, LATER):
            for j in range(len(SEEDS)):
                v = reference.copy()
                v[1:] += UNITS * (j - 2) * 0.1
                source[role + str(j), name] = v
            a = reference.copy()
            a[1:] += UNITS * 0.05
            avg[PAIRS[role], name] = a
        rows = paired("control", stages, 4, source, avg, UNITS)
        self.assertEqual(len(rows), 48)
        for r in rows:
            if r["metric"] == "te":
                self.assertTrue(r["complete"] and r["pass_all"])
                self.assertAlmostEqual(r["single"], 0.12)
                self.assertAlmostEqual(r["profile"], 0.0)
                self.assertAlmostEqual(r["params"], 0.05)
        source["primary2", "one"] = None
        bad = paired("control", stages, 4, source, avg, UNITS)
        failed = [r for r in bad if not r["complete"]]
        self.assertEqual(len(failed), 8)
        self.assertTrue(all("params" not in r for r in failed))
        avg["avgA", "one"][0, 2, 1] = 3.0
        with self.assertRaises(AssertionError):
            paired("control", stages, 4, source, avg, UNITS)
