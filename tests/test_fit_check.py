"""An allclose comparison of losses cannot by itself validate solver branches."""

import unittest

import numpy as np

from four.fit_check import steps, trace_checks


def item(dt, n=1):
    return {"steps": [{"dt": [dt], "inner": [n]}, {"dt": [2.0], "inner": [3]}]}


class Branches(unittest.TestCase):
    def test_rounding(self):
        x = item(2 / 3)
        y = item(np.nextafter(2 / 3, 1).item())
        exact, branch, gap = steps(x["steps"], y["steps"])
        self.assertTrue(branch)
        self.assertFalse(exact)
        self.assertLess(gap, 2.0e-16)
        report = {
            "parameter": 1.0e-15,
            "loss": 1.0e-14,
            "norm": 1.0e-13,
            "passed": False,
            "same_steps": 0,
        }
        a = trace_checks([x] * 120, [y] * 120, report)
        self.assertFalse(a["strict"])
        self.assertTrue(a["numeric"])
        b = trace_checks([x] * 120, [item(2 / 3, 2)] * 120, report)
        self.assertFalse(b["numeric"])
        self.assertIsNone(b["dt_error"])
        c = trace_checks([x] * 120, [item(1)] * 120, report)
        self.assertFalse(c["numeric"])
        with self.assertRaises(ValueError):
            trace_checks([x] * 120, [y] * 120, {**report, "passed": True})

    def test_bad_input(self):
        x = item(1)["steps"]
        with self.assertRaises(ValueError):
            steps(x, x[:1])
        with self.assertRaises(ValueError):
            steps(x, item(np.nan)["steps"])
        with self.assertRaises(ValueError):
            steps(x, [{"dt": [1]}] * 2)
