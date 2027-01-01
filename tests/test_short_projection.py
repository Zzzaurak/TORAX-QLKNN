"""Training and inference caps are independent factors and use matched optimization orders."""

import unittest
from itertools import product

import numpy as np

from four.design import SEEDS
from four.short_effects import CELLS, aggregate, contrasts, evaluate
from four.short_projection import DT, METHODS, SAMPLERS, Arm, check_steps, label
from multistep.metrics import UNITS


class ProjectionStartup(unittest.TestCase):
    def test_filename_and_factor_balance(self):
        labels = {label(*k) for k in product(SAMPLERS, METHODS, DT, SEEDS)}
        self.assertEqual(len(labels), 40)
        self.assertTrue(all(k.isalnum() for k in labels))
        self.assertEqual(len(CELLS), 16)
        with self.assertRaises(ValueError):
            check_steps([], Arm("A", "pcgrad", SEEDS[0]), [])

    def test_known_nonlinear_projection_by_training_interaction(self):
        q = {}
        for key in CELLS:
            a, m, fit, test = key
            offset = (
                int(a == "A")
                + 2 * int(test == "short")
                + 3 * int(fit == "short")
                + 4 * int(m == "pcgrad")
            )
            q[key] = np.arange(1.0, 6.0) + offset - 0.25 * int(fit == "short" and m == "pcgrad")
        out = contrasts(q)
        self.assertEqual(len(out), 36)
        checks = [r for r in out if r["factor"] == "projection_x_training"]
        self.assertEqual(len(checks), 4)
        for v in checks:
            self.assertAlmostEqual(v["value"], 3.75)
            self.assertAlmostEqual(v["baseline"], 4.0)
            self.assertAlmostEqual(v["difference"], -0.25)
            self.assertEqual(v["wins"], 5)
        q.pop(CELLS[0])
        with self.assertRaises(ValueError):
            contrasts(q)

    def test_no_averaging_across_missing_members(self):
        trials = {(k, s): dict(te=0.1) for k, s in product(CELLS, SEEDS)}
        trials[CELLS[-1], SEEDS[-1]] = {}
        cells = []
        comparisons = []
        aggregate(trials, dict(end=80), cells, comparisons)
        self.assertEqual(len(comparisons), 0)
        self.assertEqual(sum(r["complete"] for r in cells), 15)

    def test_temperature_start_and_remaining_frames_are_scored_separately(self):
        truth = 3 * np.ones((3, 25, 3)) * UNITS
        pred = truth.copy()
        pred[1, :, 1] += 4
        pred[2, :, 1] += 2
        w = np.ones((3, 25)) / 25
        record = evaluate(pred, truth, w, UNITS)
        self.assertAlmostEqual(record["te_2"], 4)
        self.assertAlmostEqual(record["te_after_2"], 2)
        self.assertAlmostEqual(record["te"], np.sqrt(10))


if __name__ == "__main__":
    unittest.main()
