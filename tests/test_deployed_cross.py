import unittest

import numpy as np

from four import deployed_cross as run


def trace(cap):
    t = np.r_[np.arange(0, 2, 1 / 64), np.arange(2, 80 + cap, cap)]
    states = np.ones((len(t), 25, 3))
    out = np.searchsorted(t, np.arange(0, 81, 2))
    calls = np.column_stack(
        [t[:-1], t[1:], np.diff(t), np.ones((len(t) - 1, 2)), np.zeros(len(t) - 1)]
    )
    return {"internal_t": t, "internal_state": states, "targets": out, "calls": calls}


class DeploymentTests(unittest.TestCase):
    def test_cross(self):
        a, b = trace(0.25), trace(0.5)
        self.assertEqual(run.validate(*a.values(), 0.25).shape, (41, 25, 3))
        run.validate(*b.values(), 0.5)
        run.prefix(a, b)
        b["internal_state"][3, 1, 1] += 1e-6
        with self.assertRaises(AssertionError):
            run.prefix(a, b)
        with self.assertRaises(AssertionError):
            run.validate(*a.values(), 0.5)
        a["calls"][10, 0] += 1e-5
        with self.assertRaises(AssertionError):
            run.validate(*a.values(), 0.25)

    def test_regular_failures(self):
        for k, value in [
            ("targets", 12),
            ("calls", 1.23),
            ("internal_t", 0.01),
            ("internal_state", np.nan),
        ]:
            v = trace(0.25)
            v[k][20] = value
            with self.assertRaises((AssertionError, ValueError)):
                run.validate(*v.values(), 0.25)
        for mw, o, device in [
            (18, 1, "cpu"),
            (23, -1, "gpu"),
            (19, 5, "cpu"),
            (17, 0, "gpu"),
            (23, 4, "gpu"),
        ]:
            with self.assertRaises(ValueError):
                run.configuration(None, mw, o, device)
