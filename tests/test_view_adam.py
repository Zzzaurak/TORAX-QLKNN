"""Post-Adam view joins by sampler, seed and power and keeps failures visible."""

import unittest
from itertools import product

import numpy as np

from four.design import BUDGET, SAMPLERS, SEEDS
from four.view_adam import ARMS, FIELDS, outcomes, severity
from multistep.protocol import TEST, VAL


def results():
    for a, m, p, seed in product(SAMPLERS, ARMS, (*TEST, VAL), SEEDS):
        yield {
            "sampler": a,
            "strategy": m,
            "seed": seed,
            "power": p,
            "complete": True,
            "ti_keV": p,
            "te_keV": SEEDS.index(seed) + 1,
            "ne_1e19_m3": SAMPLERS.index(a),
        }


class DisplacementViewer(unittest.TestCase):
    def test_pairing_is_independent_of_csv_order(self):
        rows = list(results())
        view = outcomes(reversed(rows))
        for i in range(5):
            np.testing.assert_allclose(view["all"]["test"]["projected"][i], [np.mean(TEST), i + 1, 2.5])
        self.assertEqual(view["D"]["19"]["length"][4], [VAL, 5, SAMPLERS.index("D")])
        with self.assertRaises(ValueError):
            outcomes(rows[:-1])
        with self.assertRaises(ValueError):
            outcomes([*rows[:-1], rows[0]])

    def test_failure_is_not_dropped(self):
        rows = list(results())
        row = rows[0]
        row["complete"] = False
        view = outcomes(rows)
        self.assertIsNone(view["all"]["test"][row["strategy"]])
        self.assertIsNone(view[row["sampler"]][str(row["power"])][row["strategy"]])
        self.assertIsNotNone(view["all"]["19"][row["strategy"]])
        self.assertIsNotNone(view["all"]["test"]["projected"])

    def test_thresholds_are_paired_at_identical_starts(self):
        rows = [
            {
                "strategy": "projected",
                "sampler": a,
                "seed": seed,
                "task": k,
                "update": i,
                "before": 1.0,
                "paired_scaled": 1.02,
                "paired_projected": 1.2 if i == 1 else 0.8,
            }
            for a, seed, k, i in product(SAMPLERS, SEEDS, FIELDS, range(1, 1 + BUDGET))
        ]
        out = severity(rows)
        self.assertEqual(out["A"][1][2], [600, 600, 5, 5])
        self.assertEqual(out["all"][0][3], [3600, 0, 30, 0])
        rows[0]["paired_scaled"] = None
        self.assertEqual(severity(rows)["all"][0][3], [3599, 0, 29, 0])
        with self.assertRaises(ValueError):
            severity(rows[:-1])
        with self.assertRaises(ValueError):
            severity([*rows[:-1], rows[0]])
