import unittest
from itertools import product

import numpy as np

from four import newton_review as review
from four import newton_start as ns
from four.integrators import State, controller


def simulate(rule):
    def advance(old, cap):
        return State(None, old.t + cap, old.profiles, 4, 1)

    return controller(
        State(None, 0.0, np.ones((25, 3))),
        advance,
        ns.RULES[rule],
        np.ones(25) / 25,
        np.ones(3),
    )


class GuessTest(unittest.TestCase):
    def test_cap_checks(self):
        y = simulate("deployed")
        r = review.check_caps(y, ns.RULES["deployed"])
        self.assertEqual((r["first_steps"], r["accepted"]), (128, 206))
        with self.assertRaises(AssertionError):
            review.check_caps(y, ns.RULES["original"])

    def test_correspondence(self):
        a, b = simulate("deployed"), simulate("original")
        self.assertTrue(review.matched(a, a)["same_grid"])
        self.assertEqual(review.matched(a, b)["first_different"], 1 / 64)
        b["internal_state"][-1, 12, 1] += 1
        self.assertEqual(review.matched(a, b)["peak_te"], 1.0)
        b["internal_state"][0, 4, 0] += 0.5
        with self.assertRaises(AssertionError):
            review.matched(a, b)

    def test_missing_member(self):
        rows = [
            {
                "mode": mode,
                "model": key,
                "rule": rule,
                "power": p,
                "complete": p != 21,
                **{k: p for k in review.METRICS},
            }
            for mode, key, rule, p in product(ns.MODES, ns.KEYS, ns.RULES, ns.POWERS)
        ]
        table = list(review.means(rows))
        self.assertEqual(len(table), 64)
        for r in table:
            if r["sample"] == "test":
                self.assertEqual(r["complete"], 2)
                self.assertNotIn("te_keV", r)
            else:
                self.assertEqual(r["te_keV"], 19)
