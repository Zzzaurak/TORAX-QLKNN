"""Check shared-step retries with small independent toy state propagators."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from four.mesh_effects import measure, summary
from four.shared_mesh import CAPS, checked, losses, run
from four.update_mesh import marked


def state(t, values):
    return SimpleNamespace(t=t, profiles=values, inner=4, outer=1)


def step(rate, limit):
    def f(x, h):
        dt = min(h, limit)
        return state(float(x.t + dt), x.profiles + dt * rate)

    return f


class MeshTests(unittest.TestCase):
    def setUp(self):
        self.first = state(10.0, np.ones((25, 3)))
        self.trials = [step(0.1, 2.0), step(0.2, 0.5), step(0.3, 1.0)]
        self.weight = np.r_[np.zeros(6), np.ones(16) / 16, np.zeros(3)]

    def test_all_rewind_to_the_preceding_states(self):
        result = run(self.first, self.trials, 2.0)
        states, times = checked(result, 10.0, 3, 2.0)
        np.testing.assert_array_equal(times, np.repeat(np.arange(10.5, 14.25, 0.5)[:, None], 3, axis=1))
        np.testing.assert_allclose(states[:, :, 0, 0], [[1.2, 1.4, 1.6], [1.4, 1.8, 2.2]])
        np.testing.assert_array_equal(self.first.profiles, np.ones((25, 3)))
        self.assertEqual(sum(not t["accepted"] for t in result["trials"]), 6)
        for changed in ("accepted", "request"):
            altered = deepcopy(result)
            altered["trials"][0][changed] = True if changed == "accepted" else 1.0
            with self.assertRaises(ValueError):
                checked(altered, 10.0, 3, 2.0)

    def test_inner_failure_is_not_a_result(self):
        def fail(x, h):
            raise ArithmeticError("solver stopped")

        result = run(self.first, [step(0.1, 2.0), fail, step(0.1, 2.0)], 2.0)
        self.assertFalse(result["ok"])
        self.assertIsNone(checked(result, 10.0, 3, 2.0))
        self.assertEqual(len(result["trials"][0]["calls"]), 1)

    def test_scores_are_recomputed_at_both_target_times(self):
        target = np.ones((2, 25, 3))
        w = self.weight
        results = {}
        for tag, cap in CAPS.items():
            groups = [[q] for q in self.trials] if tag == "independent" else [self.trials]
            results[tag] = [run(self.first, fs, cap) for fs in groups]
        y, _ = checked(results["common"][0], 10.0, 3, 2.0)
        meters = losses(y, target, w, np.ones(3))
        np.testing.assert_allclose(meters[:, 1], [0.10, 0.40, 0.90])
        row = {
            "before": meters[0],
            "after_projection": meters[1],
            "after_length": meters[2],
            "start": 10,
        }

        def segments(n):
            return [{"dt": [2.0 / n] * n} for i in range(2)]

        replay = {
            "steps": segments(1),
            "points": [
                {"candidate": "projected", "complete": True, "alpha": 1.0, "steps": segments(4)},
                {"candidate": "scaled", "complete": True, "alpha": 1.0, "steps": segments(2)},
            ],
        }
        self.assertTrue(marked(row))
        obs = measure(results, row, replay, target, w, np.ones(3))
        self.assertTrue(all(q["recovered"] for q in obs))
        self.assertEqual(sum(v["grid_change"] for v in obs), 2)
        self.assertEqual(len(obs), 8)
        self.assertTrue(all(v["remaining"] == 1 for v in summary(obs)))
        replay["steps"] = segments(2)
        obs = measure(results, row, replay, target, w, np.ones(3))
        self.assertFalse(any(q["recovered"] for q in obs))
        self.assertTrue(all(v["checked"] == 0 for v in summary(obs)))

    def test_training_event_is_per_te_only(self):
        base = {"before": [1, 1, 1], "after_projection": [2, 1.009, 2], "after_length": [2, 1.09, 2]}
        self.assertFalse(marked(base))
        self.assertTrue(marked({**base, "after_projection": [1, 1.011, 1]}))
        self.assertTrue(marked({**base, "after_length": [1, 1.101, 1]}))
