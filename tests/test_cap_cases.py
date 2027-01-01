"""Full physical pairing without a real transport solver."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from four.cap_case_scores import SEEDS, grade
from four.cap_cases import LATER, ROLES, forecast
from multistep.metrics import UNITS


class CrossCap(TestCase):
    def test_missing_pair_is_not_dropped(self):
        rho = (np.arange(25) + 0.5) / 25
        a = np.tile(UNITS, (3, 25, 1))
        b = np.tile(UNITS, (5, 25, 1))
        levels = [
            {
                "t": np.linspace(0.0, 4.0, len(y)),
                "y": y,
                "indices": np.arange(3) * k,
                "rho": rho,
                "volume": np.ones((len(y), 25)),
            }
            for k, y in enumerate([a, b], 1)
        ]
        models = {}
        for r, name, i in product(ROLES, LATER, range(len(SEEDS))):
            data = a.copy()
            data[1:] += UNITS * (0.3 if name == "two" else 0.15)
            models[r + str(i), name] = (data, {"calls": 150, "inner": 550})
        tables, effects, bounds = grade("control", levels, models, 4, UNITS)
        self.assertEqual(len(tables), 60)
        self.assertEqual(len(effects), 56)
        self.assertTrue(all(q["wins"] == 5 for q in effects if q["metric"] == "te"))
        self.assertTrue(all(q["status"] == "new" for q in bounds))
        self.assertAlmostEqual(bounds[1]["fine_gap"], -0.15)
        del models["primary1", "one"]
        tables, effects, bounds = grade("control", levels, models, 4, UNITS)
        self.assertEqual(sum(not r["complete"] for r in tables), 2)
        self.assertEqual(sum("wins" not in r for r in effects), 14)
        self.assertEqual(sum("status" not in r for r in bounds), 3)

    def test_failure_remains_a_failure_when_resumed(self):
        def interrupted(start, later):
            return 12, 25, True, None, None, None

        with TemporaryDirectory() as temp:
            trial = (
                Path(temp),
                "reference0",
                "control",
                "one",
                "id",
                interrupted,
                None,
                None,
                None,
            )
            a = forecast(*trial)
            self.assertIsNone(a[2])
            self.assertEqual(a, forecast(*trial))
            with self.assertRaisesRegex(ValueError, "Stale"):
                forecast(*trial[:4], "different", *trial[5:])
