"""The band intervention changes only the intended step proposals and cost accounting."""

import unittest

import numpy as np

from four.integrators import Scheme, State, controller, work
from four.sweep_results import distance
from four.time_sweep import CAPS, Interval, compare
from multistep.metrics import UNITS


class MatchedIntervention(unittest.TestCase):
    def test_matched_interval_and_exact_prefix(self):
        initial = State(None, 0, np.ones((25, 3)) * UNITS)

        def advance(prev, cap):
            return State(None, prev.t + cap, prev.profiles + cap**2 * UNITS)

        def run(scheme):
            return controller(initial, advance, scheme, np.ones(25) / 25, UNITS)

        baseline = run(Scheme("fixed", 1 / 32))
        for key, (left, right, h) in CAPS.items():
            spec = Interval("fixed", 1 / 32, policy=key)
            y = run(spec)
            self.assertEqual(spec.fixed(left), h)
            self.assertEqual(spec.fixed(right), 2.0)
            self.assertEqual(compare(baseline, y, key), 0)
            self.assertEqual(work(y)["calls"] - work(baseline)["calls"], (right - left) / h - 7)
            y["internal_state"][2, 0, 1] += 1.0
            with self.assertRaises(ValueError):
                compare(baseline, y, key)

    def test_middle_band_starts_at_output_16_and_ends_at_28(self):
        a = np.ones((41, 25, 3)) * UNITS
        b = a.copy()
        b[[7, 8, 14, 15]] += UNITS
        w = np.ones((41, 25)) / 25
        stats = distance(a, b, w)
        for k in ("ti", "te", "ne"):
            self.assertAlmostEqual(stats["band_" + k], np.sqrt(2 / 7))
            self.assertAlmostEqual(stats["after_" + k], np.sqrt(1 / 26))
            self.assertAlmostEqual(stats["all_" + k], np.sqrt(4 / 40))


if __name__ == "__main__":
    unittest.main()
