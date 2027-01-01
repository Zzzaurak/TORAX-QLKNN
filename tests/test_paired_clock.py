"""The common controller must discard both trial states when the solvers disagree."""

import unittest

import numpy as np

from four.paired_clock import PAIRS, solve, verify


class FakeSolvers:
    def __init__(self, synchronized=False):
        self.common = synchronized
        self.clocks = [0.0, 0.0]
        self.future = [None, None]

    @staticmethod
    def state(t, i):
        return np.full((25, 3), float(1 + t + i))

    def __call__(self, op, values):
        reply = []
        for i, cap in enumerate(values):
            if cap is None:
                reply.append(None)
            elif op == "reset":
                self.clocks[i] = 0.0
                reply.append((0.0, self.state(0, i)))
            elif op == "try":
                t = self.clocks[i]
                if t == 2.0 and (i == 0 or self.common):
                    cap = min(cap, 0.5)
                self.future[i] = t + cap
                reply.append((t + cap, 1, 1, self.state(t + cap, i)))
            elif op == "accept":
                self.clocks[i] = self.future[i]
                reply.append(self.clocks[i])
            else:
                raise ValueError(op)
        return reply


class PairTests(unittest.TestCase):
    def test_retry_both_before_advancing(self):
        z = solve(FakeSolvers(), 19, (128, 128), 1.0)
        for left in z:
            np.testing.assert_array_equal(left["internal_t"][128:131], [2.0, 2.5, 3.5])
            np.testing.assert_array_equal(left["attempts"][128:130, 6], [0, 1])
        np.testing.assert_array_equal(
            z[1]["calls"][128:130, :3], [[2.0, 3.0, 1.0], [2.0, 2.5, 0.5]]
        )
        self.assertEqual(z[1]["internal_state"][129, 0, 0], 4.5)
        reference = solve(FakeSolvers(True), 19, (128, 128), 1.0)
        self.assertEqual(verify(*z, PAIRS["preheat"], reference, 1.0), [128, 128])
        z[0]["attempts"][128, 6] = 1
        with self.assertRaises((ValueError, AssertionError)):
            verify(*z, PAIRS["preheat"], reference, 1.0)

    def test_different_startups_identical_later_nodes(self):
        z = solve(FakeSolvers(), 17, (64, 128), 0.25)
        verify(*z, PAIRS["startup"], z, 0.25)
        np.testing.assert_array_equal(z[0]["internal_t"][64:], z[1]["internal_t"][128:])
        self.assertEqual(len(z[0]["calls"]), 64 + 78 * 4)

    def test_malformed_settings(self):
        for n in ((64,), (128, 24)):
            with self.assertRaisesRegex(ValueError, "settings"):
                solve(FakeSolvers(), 21, n, 1.0)
