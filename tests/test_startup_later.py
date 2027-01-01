"""Reusing CPU paths and pairing only one changed cap at a time."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four.design import SEEDS
from four.integrators import Scheme, State, controller
from four.later_effects import CROSS, METRICS, groups
from four.startup_later import FIT, NEW, POWERS, ROLES, TEST, check, fresh, validate


def path(later):
    def advance(old, cap):
        return State(None, old.t + cap, old.profiles, 2, 1)

    return controller(
        State(None, 0.0, np.ones((25, 3)), 0, 0),
        advance,
        Scheme("fixed", 0.125, later),
        np.full(25, 0.04),
        np.ones(3),
    )


class LaterCapTests(unittest.TestCase):
    def test_no_duplicate_prior_solves(self):
        archived = {k for k in FIT if k[:3] in ROLES}
        self.assertEqual(len(archived), 10)
        self.assertEqual(len(NEW), 30)
        self.assertEqual(len(set(FIT)), 40)
        self.assertFalse(set(NEW) & archived)
        self.assertEqual(set(NEW) | archived, set(FIT))

    def test_requested_times_and_actual_prefix(self):
        a, b = path(2.0), path(1.0)
        self.assertEqual(validate(a, "resolved", "two")["calls"], 55)
        self.assertEqual(validate(b, "resolved", "one")["calls"], 94)
        self.assertEqual(check(a, b, 1.0), 0.0)
        for start, late in [("short", "one"), ("resolved", "two")]:
            with self.assertRaises(AssertionError):
                validate(b, start, late)
        b["internal_state"][1, 2, 1] *= 1.01
        with self.assertRaises(ValueError):
            check(a, b, 1.0)

    def test_resume_rejects_a_changed_model_or_corrupt_file(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            args = root, NEW[0], "resolved", "one", "binding"
            _, name, sig = fresh(*args, lambda: path(1.0))
            self.assertEqual(fresh(*args)[2], sig)
            with self.assertRaises(ValueError):
                fresh(*args[:-1], "different")
            (root / name).with_suffix(".npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                fresh(*args)

    def test_failed_fixed_step_is_retained(self):
        def stop():
            raise ArithmeticError("test failure")

        with TemporaryDirectory() as td:
            args = Path(td), NEW[1], "resolved", "one", "trial"
            self.assertIsNone(fresh(*args, stop)[0])
            self.assertIsNone(fresh(*args, lambda: path(1.0))[0])

    def test_five_factors_are_separate(self):
        bank = {}
        for key, seed, p in product(CROSS, SEEDS, POWERS):
            value = p + SEEDS.index(seed) - (key[4] == "one")
            bank[key, seed, p] = {"complete": True, **dict.fromkeys(METRICS, value)}
        means, effects = groups(bank, POWERS)
        self.assertEqual(len(means), 32 * 5)
        self.assertEqual(len(effects), 80 * 5 * len(METRICS))
        for r in effects:
            self.assertEqual(
                sum(
                    a != b for a, b in zip(r["setting"].split("-"), r["prior"].split("-"), strict=True)
                ),
                1,
            )
            self.assertAlmostEqual(r["difference"], -1 if r["factor"] == "later" else 0)
        bank[CROSS[0], SEEDS[-1], TEST[0]] = {"complete": False}
        means, effects = groups(bank, POWERS)
        self.assertEqual(sum(not v["complete"] for v in effects), 10 * len(METRICS))
        partial = [v for v in means if v["attempted"] != v["completed"]]
        self.assertEqual(len(partial), 2)
        self.assertTrue(all("te_keV" not in v for v in partial))
        del bank[CROSS[0], SEEDS[-1], TEST[0]]
        with self.assertRaises(ValueError):
            groups(bank, POWERS)
