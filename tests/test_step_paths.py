"""No solver needed to test branch classification, paired doses and replay checks."""

from copy import deepcopy
from itertools import product
from unittest import TestCase

import numpy as np

from four.step_paths import ARMS, events, factors, weights_check
from four.step_review import measure, summarize, weights
from multistep.files import save_arrays


def steps():
    return [
        {
            "accepted": 1,
            "codes": [0],
            "dt": [2.0],
            "goal": i,
            "inner": [4],
            "outer": [1],
            "ok": True,
            "sawtooth": [False],
            "stop": float(i),
        }
        for i in (4, 6)
    ]


def reference():
    return {
        "step": 1,
        "start": 2,
        "power": 18,
        "steps": steps(),
        "length": 0.1,
        "before": [1.0, 1.0, 1.0],
        "after_projection": [1.0, 1.0, 1.0],
        "after_length": [1.0, 1.2, 1.0],
        "terms": [0.0, 0.0, 0.0],
    }


def record():
    prior = reference()
    points = []
    for a, k in product(factors(prior), ARMS):
        points.append(
            {
                "alpha": a,
                "candidate": k,
                "complete": True,
                "steps": steps(),
                "loss": [1.0, 1.0 + (0.2 * a if k == "scaled" else 0.0), 1.0],
            }
        )
    return {
        **prior,
        "update": 1,
        "scaled_length": 0.1,
        "slopes": {"projected": [0.0, 0.0, 0.0], "scaled": [0.0, 0.2, 0.0]},
        "points": points,
    }


class LineSearch(TestCase):
    def test_timing_and_iteration_changes(self):
        a = steps()
        b = steps()
        b[0]["inner"] = [6]
        b[0]["dt"] = [2.0 - 1.0e-12]
        r = events(a, b)
        self.assertTrue(r["inner_changed"])
        self.assertFalse(r["time_changed"] or r["outer_changed"] or r["steps_changed"])
        b[1].update(accepted=2, inner=[2, 2], outer=[1, 1], dt=[1.0, 1.0])
        r = events(a, b)
        self.assertTrue(r["steps_changed"] and r["time_changed"])
        b[1]["dt"] = [0.9, 1.1]
        c = deepcopy(b)
        c[1]["dt"] = [1.0, 1.0]
        r = events(b, c)
        self.assertFalse(r["steps_changed"])
        self.assertTrue(r["time_changed"])

    def test_rule_reads_old_values_only(self):
        r = reference()
        self.assertEqual(factors(r)[-1], 1 / 128)
        r["after_length"][1] = 1.05
        self.assertEqual(factors(r), [1.0, 0.5])
        r["after_projection"][0] = 1.02
        self.assertEqual(len(factors(r)), 8)
        r["before"][0] = 0
        with self.assertRaises(ValueError):
            factors(r)

    def test_match_and_censor(self):
        x = record()
        a = measure(x, reference())
        self.assertEqual(len(a), 16)
        self.assertTrue(all(r["matched"] for r in a))
        self.assertTrue(all(np.isclose(r["te_change"], r["te_linear"]) for r in a))
        x["points"][1]["loss"][1] = 1.23
        x["points"][3] = {"alpha": 0.5, "candidate": "scaled", "complete": False}
        b = measure(x, reference())
        self.assertFalse(any(r["matched"] for r in b))
        q = next(
            r
            for r in summarize(b)
            if r["method"] == "scaled" and r["event"] == "all" and r["alpha"] == 0.5
        )
        self.assertEqual((q["trials"], q["count"], q["failed"]), (1, 0, 1))
        x["points"].pop()
        with self.assertRaises(ValueError):
            measure(x, reference())

    def test_parameter_check(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            x = Path(d) / "a.npz"
            save_arrays(x, **{"Dense_0.bias": np.arange(4, dtype=float)})
            raw = weights(x)
            self.assertEqual(weights_check(x, raw), 0)
            raw["Dense_0"]["bias"][-1] += 1.0
            self.assertEqual(weights_check(x, raw), 1.0)
