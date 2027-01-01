"""Check mixed fixed caps, native backtracking and failed matched orders."""

import unittest
from itertools import product

import numpy as np

from four.fixed_grid import METRICS, ROLES, RULES, SEEDS, TAIL, TEST, check, paired
from four.integrators import Scheme, State, controller


class FixedRuleTests(unittest.TestCase):
    def test_reduced_actual_step_preserves_the_cap(self):
        def step(x, h):
            if x.t == 2:
                h /= 3
            return State(None, x.t + h, x.profiles + 0.01 * h, 1, 1)

        def roll(h):
            return controller(
                State(None, 0, np.ones((25, 3))),
                step,
                Scheme("fixed", 1 / 32, h),
                np.ones(25) / 25,
                np.ones(3),
            )

        src = roll(2.0)
        for h in TAIL.values():
            x = roll(h)
            self.assertEqual(check(src, x, h), 0.0)
            with self.assertRaises(AssertionError):
                check(src, x, h / 2)
            x["internal_state"][6, 5, 1] += 1e-5
            with self.assertRaises(ValueError):
                check(src, x, h)

    def test_power_then_order_and_missing(self):
        inputs = {}
        for k, s, p, u, g in product(ROLES, SEEDS, TEST, RULES, ("two", *TAIL)):
            value = {"two": 1.0, "one": 0.75, "half": 1.1}[g]
            inputs[k, s, p, u, g] = {"complete": True, **{m: value for m in METRICS}}
        inputs["reference", SEEDS[3], TEST[0], "short", "one"]["te_keV"] = 2.0
        inputs["primary", SEEDS[0], TEST[1], "resolved", "half"] = {"complete": False}
        q = {(r["role"], r["startup"], r["later"], r["metric"]): r for r in paired(inputs)}
        self.assertEqual(len(q), 2 * 2 * 2 * len(METRICS))
        x = q["reference", "short", "one", "te_keV"]
        self.assertEqual(x["wins"], 4)
        self.assertAlmostEqual(x["value"], (14 * 0.75 + 2) / 15)
        y = q["primary", "resolved", "half", "te_keV"]
        self.assertEqual(y["pairs"], 14)
        self.assertNotIn("value", y)


if __name__ == "__main__":
    unittest.main()
