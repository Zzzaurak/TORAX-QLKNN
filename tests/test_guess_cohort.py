import unittest

import numpy as np

from four.guess_cohort import check
from four.guess_metrics import count, measurement


def trial(v):
    return {
        "complete": True,
        "loss": [1, v, 2],
        "steps": [
            {
                "accepted": 1,
                "dt": [2.0],
                "inner": [4],
                "outer": [1],
                "codes": [0],
                "goal": goal,
                "ok": True,
                "stop": float(goal),
                "sawtooth": [False],
            }
            for goal in [4, 6]
        ],
    }


def pair(old, new):
    return {
        **{
            "x_old_" + k: v
            for k, v in measurement(
                {"before": trial(1), "projected": trial(old)}, "projected", 2
            ).items()
        },
        **{
            "linear_" + k: v
            for k, v in measurement(
                {"before": trial(1), "projected": trial(new)}, "projected", 2
            ).items()
        },
    }


class GuessCohortTest(unittest.TestCase):
    def test_cross_tabulation(self):
        records = [
            pair(1.03, 1.02),
            pair(1.02, 0.99),
            pair(0.9, 1.12),
            pair(0.9, 0.95),
            {"x_old_complete": True, "linear_complete": False},
        ]
        r = count(records, "te", 0.01)
        self.assertEqual(
            [r[k] for k in ["both", "lost", "added", "neither", "missing"]], [1] * 5
        )
        self.assertAlmostEqual(
            r["x_old_pooled_change"], np.mean([1.03, 1.02, 0.9, 0.9]) - 1
        )
        self.assertEqual(r["linear_inner"], 32)
        q = count(records, "te", 0.10)
        self.assertEqual(
            [q[k] for k in ["both", "lost", "added", "neither", "missing"]],
            [0, 0, 1, 3, 1],
        )
        self.assertEqual(
            count(records[-1:], "te", 0.1), {"expected": 1, "paired": 0, "missing": 1}
        )

    def test_startup_and_missing_path(self):
        obs = trial(1)
        t0 = trial(1)
        for i, r in enumerate(t0["steps"], 1):
            r["goal"] = r["stop"] = i * 2
        with self.assertRaisesRegex(ValueError, "Time cap changed"):
            check(t0, 0)
        q = measurement(
            {"before": obs, "scaled": {"complete": False, "reason": "lost"}},
            "scaled",
            2,
        )
        self.assertEqual(q, {"complete": False, "reason": "lost"})
