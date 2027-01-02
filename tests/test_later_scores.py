"""Keep held data out of the clocks, training coefficients and validation ranking."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four import audit_later, later_calibration
from four import later_scores as l


def grid():
    return [
        {
            "model": k,
            "cap": q,
            "method": m,
            "power": p,
            "level": j,
            "complete": True,
            "positive": True,
            "ti": 0.2,
            "te": 0.01 if p == 19 else p / 100,
            "ne": 0.4,
        }
        for k, q, m, p, j in product(l.MODELS, l.LATER, l.METHODS, l.POWERS, l.LEVELS)
    ]


class LaterTests(unittest.TestCase):
    def test_ties_and_no_rerank(self):
        data = grid()
        for r in data:
            if r["model"] == "OldOld" and (r["level"] == 1 or r["power"] != 19):
                r["te"] = 0
        selected = [r for r in l.summarize(data) if r["selected"]]
        self.assertEqual(len(selected), 10)
        self.assertEqual(
            {(r["model"], r["cap"]) for r in selected}, {("MixMix", "two")}
        )
        for r in selected:
            self.assertAlmostEqual(r["te"], (0.17 + 0.21 + 0.23) / 3)
        self.assertEqual(tuple(l.MODELS), audit_later.MODELS)
        self.assertEqual(l.LATER, audit_later.LIMITS)

    def test_missing_repeat_stays_unscored(self):
        data = grid()
        for r in data:
            if (
                r["model"] == "avgA"
                and r["cap"] == "half"
                and r["method"] == "shrink"
                and r["level"] == 2
            ):
                if r["power"] == 19:
                    r["te"] = 0.005
                elif r["power"] == 23:
                    r["complete"] = False
        (v,) = [
            r
            for r in l.summarize(data)
            if r["selected"] and r["method"] == "shrink" and r["level"] == 2
        ]
        self.assertEqual((v["model"], v["cap"], v["repeat_count"]), ("avgA", "half", 2))
        self.assertNotIn("te", v)
        with self.assertRaises(ValueError):
            l.summarize(data[:-1] + [data[0]])
        with self.assertRaises(ValueError):
            l.summarize(data[1:])

    def test_held_prediction_cannot_train(self):
        with TemporaryDirectory() as d:
            for p in l.POWERS:
                with self.assertRaises(ValueError):
                    later_calibration.entry(Path(d), "stamp", p, "two")
            with self.assertRaises(ValueError):
                later_calibration.entry(Path(d), "stamp", 18, "free")

    def test_anchors(self):
        x = np.ones((3, 41, 16, 3))
        y = x.copy()
        x[1, 1:] += np.array([0.2, 0.4, 0.8])
        y[1, 1:] += np.array([0.4, 0.4, 0.2])
        a = l.fit(x, np.ones((41, 16)) / 16, np.linspace(0.26, 0.86, 16), y)
        np.testing.assert_allclose(a["fraction"], [0.5, 1.0, 1.0])
        for p in l.POWERS:
            pred = l.corrections(a, y[0], p)
            self.assertEqual(set(pred), set(l.METHODS))
            np.testing.assert_array_equal(pred["shrink"][0], x[0, 0])
        with self.assertRaises(ValueError):
            l.corrections(a, y[0], 20)
        y[0, 0, 8, 2] += 0.01
        with self.assertRaises(AssertionError):
            l.fit(x, np.ones((41, 16)) / 16, np.linspace(0.26, 0.86, 16), y)
