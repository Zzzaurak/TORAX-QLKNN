"""The common controller must discard both trial states when the solvers disagree."""

import unittest

import numpy as np

from four.paired_clock import PAIRS, solve, verify
from four.paired_clock_scores import METRICS, summarize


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

    def test_missing_power_is_not_dropped(self):
        bank = {}
        for mw in (17, 19, 21, 23):
            for tag in ("free", "one", "quarter"):
                bank["startup", mw, tag] = [
                    dict.fromkeys(METRICS, value) for value in (mw, 0.75 * mw)
                ]
        bank["startup", 23, "quarter"] = None
        results = summarize(bank, ["startup"])
        q = {(r["clock"], r["subset"]): r for r in results if r["metric"] == "te_keV"}
        self.assertAlmostEqual(q["free", "repeat"]["left"], (17 + 21 + 23) / 3)
        self.assertAlmostEqual(q["one", "repeat"]["percent"], -25.0)
        self.assertEqual(q["quarter", "validation"]["left"], 19)
        self.assertEqual(q["quarter", "repeat"]["complete"], 2)
        self.assertNotIn("percent", q["quarter", "repeat"])
