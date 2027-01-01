"""Matched starts are required even when later step decisions differ."""

import unittest

import numpy as np

from four.single_clock import verify


def path(n, cap):
    t = np.r_[np.arange(n) * (2 / n), np.arange(2, 80, cap), 80]
    return {
        "internal_state": np.ones((len(t), 25, 3)),
        "internal_t": t,
        "targets": np.searchsorted(t, np.arange(0, 81, 2)),
        "calls": np.column_stack((t[:-1], t[1:], np.diff(t))),
    }


class Boundaries(unittest.TestCase):
    def test_steps_and_initial(self):
        old = path(128, 1)
        self.assertEqual(verify(old, path(128, 0.25), "quarter"), 0.0)
        with self.assertRaises(ValueError):
            verify(old, path(64, 0.25), "quarter")
        new = path(128, 0.5)
        with self.assertRaises(AssertionError):
            verify(old, new, "quarter")
        new["internal_state"][7, 10, 1] = 2
        with self.assertRaises(ValueError):
            verify(old, new, "half")
