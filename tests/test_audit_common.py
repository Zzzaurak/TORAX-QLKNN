"""Offline records distinguish a solver retreat, a pair retry and a damaged path."""

import itertools
import unittest

import numpy as np

from four import audit_common as audit


class OfflineTests(unittest.TestCase):
    def test_joint_retry(self):
        # Both try 1/8. Only the first returns 1/16. Both retry from zero.
        ts = np.r_[
            0.0,
            0.0625,
            0.1875,
            np.arange(0.3125, 2.0, 0.125),
            np.arange(2.0, 81.0, 2.0),
        ]
        agreed = [
            [t, y, min(0.125 if t < 2 else 2.0, 2 * (1 + t // 2) - t), 2, 1, 0, 1]
            for t, y in itertools.pairwise(ts)
        ]
        agreed[0][2] = 0.0625
        a, b = [
            np.array([[0.0, stop, 0.125, 3, 1, 0, 0], *agreed])
            for stop in (0.0625, 0.125)
        ]
        np.testing.assert_array_equal(audit.check_steps(a, b, "regular", "shared"), [0])
        with self.assertRaises(ValueError):
            audit.check_steps(a, b, "regular", "free")
        a[1, 2] = b[1, 2] = 0.125
        with self.assertRaises(AssertionError):
            audit.check_steps(a, b, "regular", "shared")

    def test_decision_differs_but_proposal_must_match(self):
        z = np.array(
            [[0, 0.125, 0.125, 6, 1, 0, 1], [0.125, 0.1875, 0.125, 5, 1, 0, 1]]
        )
        audit.check_prefix(z, z, [])
        for i in (0, 1):
            paired = z.copy()
            paired[i, 6] = 0
            audit.check_prefix(paired, z, [i])
            with self.assertRaises(ValueError):
                audit.check_prefix(paired, z[:i], [i])
            with self.assertRaises(ValueError):
                audit.check_prefix(z, z, [i])
            with self.assertRaises(AssertionError):
                audit.check_prefix(paired, z, [])
            for col in range(6):
                bad = paired.copy()
                bad[i, col] += 1
                with self.assertRaises(AssertionError):
                    audit.check_prefix(bad, z, [i])

    def test_frame_accounting(self):
        y = np.ones((41, 16, 3))
        z = y.copy()
        z[10:12, :, 1] += 1
        s, f = audit.scores(z, y, np.ones((41, 16)) / 16)
        self.assertEqual(s["omit"], 0.0)
        self.assertAlmostEqual(s["te"], np.sqrt(0.05))
        g = audit.frame_gains(f, np.zeros(40))
        self.assertAlmostEqual(g[9] + g[10], s["te"])
        np.testing.assert_array_equal(audit.frame_gains(f * 0, f * 0), np.zeros(40))
        with self.assertRaises(AssertionError):
            audit.scores(z, y, np.ones((41, 16)) / 10)
