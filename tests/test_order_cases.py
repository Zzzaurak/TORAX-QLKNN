"""Paired output averaging is distinct from parameter averaging."""

import unittest

import numpy as np

from four.order_cases import compare
from multistep.metrics import UNITS


class AveragedTrajectories(unittest.TestCase):
    def test_unequal_weights_and_exclusion_of_the_initial_time(self):
        target = np.full((3, 25, 3), 3.0) * UNITS
        w = np.zeros((3, 25))
        w[:, 7] = 0.25
        w[:, 9] = 0.75
        runs = []
        for n in range(-2, 3):
            x = target.copy()
            x[1:, 7] += n * UNITS
            runs.append(x)
        pooled = target.copy()
        pooled[1:, 9] += 0.5 * UNITS
        q = {r["metric"]: r for r in compare(runs, pooled, target, w, UNITS)}
        for metric in ("ti", "te", "ne"):
            v = q[metric]
            self.assertAlmostEqual(v["single"], 0.6)
            self.assertAlmostEqual(v["profile"], 0.0)
            self.assertAlmostEqual(v["params"], np.sqrt(0.75) * 0.5)
            self.assertAlmostEqual(v["dispersion"], 0.5)
        self.assertAlmostEqual(q["score"]["single"], 0.5)
        self.assertAlmostEqual(q["score"]["params"], 0.75 * 0.25)
        with self.assertRaises(ValueError):
            compare(runs[:-1], pooled, target, w, UNITS)
        pooled[0, 0] += UNITS
        with self.assertRaises(AssertionError):
            compare(runs, pooled, target, w, UNITS)


if __name__ == "__main__":
    unittest.main()
