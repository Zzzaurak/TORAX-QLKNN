"""The training cap switches exactly at two seconds. Only the equal-weight originals replay."""

import unittest
from itertools import product

from four.design import SEEDS
from four.fit_design import CELLS, label, replay, verify_steps


def segment(stop, n):
    return {
        "goal": stop,
        "stop": stop,
        "ok": True,
        "dt": [2 / n] * n,
        "accepted": n,
        "codes": [0] * n,
        "inner": [3] * n,
        "outer": [1] * n,
        "sawtooth": [False] * n,
    }


def row(t, a, b):
    return {"power": 18, "start": t, "steps": [segment(t + 2, a), segment(t + 4, b)]}


class Matched(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(verify_steps(row(0, 16, 1), "original"), 17)
        self.assertEqual(verify_steps(row(0, 128, 2), "deployed"), 130)
        self.assertEqual(verify_steps(row(2, 2, 2), "deployed"), 4)
        self.assertEqual(verify_steps(row(76, 3, 4), "deployed"), 7)
        self.assertEqual(verify_steps(row(0, 160, 3), "deployed"), 163)

    def test_forbid_larger_step_and_failed_intervals(self):
        broken = row(0, 128, 2)
        broken["steps"][1]["codes"][0] = 1
        for bad in (
            row(0, 64, 2),
            row(0, 128, 1),
            row(2, 1, 2),
            row(0, 161, 2),
            row(78, 2, 2),
            row(1, 2, 2),
            broken,
            {**row(44, 2, 2), "power": 19},
        ):
            with self.assertRaises(ValueError):
                verify_steps(bad, "deployed")
        with self.assertRaises(ValueError):
            verify_steps(row(0, 128, 2), "original")

    def test_complete_and_distinct(self):
        self.assertEqual(len({label(c, s) for c, s in product(CELLS, SEEDS)}), 40)
        for c in CELLS:
            if c[0] == "deployed" or c[2] == "pcgrad":
                self.assertIsNone(replay(None, c, SEEDS[1], None, None, None))
        with self.assertRaises(ValueError):
            label(("original", "none", "mean"))
        with self.assertRaises(ValueError):
            label(CELLS[0], 7)
