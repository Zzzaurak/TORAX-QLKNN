"""Test the quadrature, bisector and nested time requirements without the solver."""

import unittest

import numpy as np

from four import audit_refinement as audit
from four.heat_location import limits


class RefinementReport(unittest.TestCase):
    def test_signed_margin(self):
        w = np.ones((2, 16)) / 32
        a = np.ones((2, 16, 3))
        b = 5 * a
        ea, eb, distance = audit.margin(a, b, 2 * a, w)
        np.testing.assert_allclose(ea, 1.0)
        np.testing.assert_allclose(eb, 3.0)
        np.testing.assert_allclose(distance, -1.0)
        with self.assertRaises(ValueError):
            audit.margin(a, a, b, w)

    def test_grids(self):
        q = {"rho": (np.arange(25) + 0.5) / 25}
        for level in audit.LEVELS:
            t = limits(level)[0]
            y = np.ones((len(t), 25, 3))
            if level == 1:
                y[-1, :, 1] += 0.1
            raw = np.zeros((len(t), 17, 12))
            raw[:, :, [7, 8, 9]] = y[:, 6:23]
            for k, x in [
                ("raw", raw),
                ("y", y),
                ("volume", np.ones_like(y[:, :, 1])),
                ("flux", np.zeros_like(raw[:, :, :3])),
                ("t", t),
            ]:
                q[k + str(level)] = x
        for i in range(len(audit.base.MODELS)):
            q["clock" + str(i)] = q["t2"]
            q["i" + str(i)] = np.broadcast_to(
                1 + q["t2"][:, None, None] * i / 100, (len(q["t2"]), 16, 3)
            )
        a = audit.compute({k: q for k in audit.CASES})
        self.assertEqual(len(a["quality"]), 6)
        self.assertEqual(len(a["profiles"]), 108)
        self.assertEqual(len(a["rankings"]), 24)
        self.assertEqual(sum(x["passed"] for x in a["quality"]), 2)
        self.assertAlmostEqual(a["quality"][0]["rmse_te"], 0.1 / np.sqrt(2))
        q["t4"][7] += 1.0e-8
        with self.assertRaises(AssertionError):
            audit.validate(q)
