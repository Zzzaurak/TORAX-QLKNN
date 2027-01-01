import unittest

import numpy as np

from four.solver_tolerance import PROBES, evaluate, original_check, steps


class SolverToleranceTest(unittest.TestCase):
    def setUp(self):
        self.w = np.zeros(25)
        self.w[6:22] = 1 / 16
        self.scale = np.array([1.0, 2.0, 1e19])
        self.targets = np.ones((2, 25, 3)) * self.scale

    def test_scope(self):
        self.assertEqual(len(PROBES), 6)
        self.assertEqual(len(steps((20261311, "D", 101))), 8)
        self.assertEqual(len(steps((20261311, "D", 100))), 1)

    def test_same_time_different_iterations(self):
        group = {
            "ok": True,
            "trials": [
                {
                    "request": 2.0,
                    "accepted": True,
                    "goal": goal,
                    "calls": [[goal, r, 1] for r in [5, 4, 5]],
                }
                for goal in [14.0, 16.0]
            ],
            "outputs": np.stack(
                [self.targets * a for a in [1.1, 1.2, 1.1]], axis=1
            ).tolist(),
        }
        row, v, t = evaluate([group], 12, self.targets, self.w, self.scale, "common")
        self.assertTrue(row["projected_same_time"])
        self.assertFalse(row["projected_same_iterations"])
        self.assertEqual(row["projected_inner"], 8)
        self.assertAlmostEqual(row["projected_rise"], 3)
        heard = [{"dt": [2.0]}, {"dt": [2.0]}]
        record = {
            "start": 12,
            "steps": heard,
            "before": v[0],
            "points": [
                {
                    "alpha": 0.5,
                    "steps": heard,
                    "candidate": k,
                    "complete": True,
                    "loss": loss,
                }
                for k, loss in zip(("projected", "scaled"), v[1:], strict=True)
            ],
        }
        self.assertTrue(original_check(record, 0.5, v, t)["reproduced"])
        t[1][0] += 0.01
        self.assertFalse(original_check(record, 0.5, v, t)["grid_replay"])

    def test_failed_call_retained(self):
        failure = {"ok": False, "reason": "trial failed", "trials": [{"calls": []}]}
        r, v, ts = evaluate([failure], 12, self.targets, self.w, self.scale, "common")
        self.assertIsNone(v)
        self.assertIsNone(ts)
        self.assertFalse(r["complete"])
        self.assertNotIn("projected_rise", r)
