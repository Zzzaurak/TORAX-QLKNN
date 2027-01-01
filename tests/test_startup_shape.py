"""Coverage of exact time budgets, feedback, pair matching and incomplete attempts."""

from itertools import product
from unittest import TestCase

import numpy as np

from four.design import SEEDS
from four.integrators import State, controller
from four.shape_scores import POWER_FIELDS, effects, physical_scores
from four.startup_shape import POWERS, ROLES, SEGMENTS, Startup, check, schedules
from multistep.metrics import UNITS


class Schedule(TestCase):
    @staticmethod
    def trial(name, shorten=False):
        def advance(old, cap):
            h = cap / 2 if shorten and old.t == 0 else cap
            return State(None, old.t + h, old.profiles, 3, 1)

        return controller(
            State(None, 0, np.ones((25, 3))),
            advance,
            Startup(name),
            np.ones(25) / 25,
            np.ones(3),
        )

    def test_steps(self):
        caps = {}
        for name, n in zip(SEGMENTS, (64, 64, 64, 128, 256), strict=True):
            z = self.trial(name)
            work = check(z, name)
            self.assertEqual(work["first_calls"], n)
            self.assertEqual(work["inner"], 3 * (n + 78))
            caps[name] = z["calls"][:n, 2]
        np.testing.assert_array_equal(caps["early"], caps["late"][::-1])
        self.assertEqual(len(schedules("17")), 5)
        self.assertEqual(len(schedules("control")), 3)
        with self.assertRaises(ValueError):
            schedules("other")

    def test_catch_tampering(self):
        z = self.trial("early", True)
        self.assertEqual(check(z, "early")["shortened"], 1)
        self.assertEqual(check(z, "early")["first_calls"], 65)
        z["calls"][3, 2] *= 2
        with self.assertRaises(AssertionError):
            check(z, "early")

    def test_grouping(self):
        trials = []
        for c, r, s, m in product(POWERS, ROLES, SEEDS, SEGMENTS):
            gap = 1 if m == "uniform" else (12 if c == "19" else 0.5)
            trials.append(
                {
                    "case": c,
                    "role": r,
                    "seed": s,
                    "method": m,
                    "level": 2,
                    "end": 80,
                    "complete": True,
                    **dict.fromkeys(POWER_FIELDS, gap),
                }
            )
        self.assertTrue(
            all(q["wins"] == 5 for q in effects(trials, False) if q["case"] == "test")
        )
        trials[-1]["complete"] = False
        items = effects(trials, False)
        self.assertEqual(
            len([q for q in items if not q["complete"]]), len(POWER_FIELDS) * 2
        )
        with self.assertRaises(ValueError):
            effects(trials + trials[:1], False)

    def test_physical(self):
        rho = (np.arange(25) + 0.5) / 25
        levels = []
        for lv in (1, 2):
            y = np.tile(UNITS, (2 * lv + 1, 25, 1))
            levels.append(
                {
                    "t": np.linspace(0, 4, len(y)),
                    "indices": np.arange(3) * lv,
                    "y": y,
                    "rho": rho,
                    "volume": np.ones((len(y), 25)),
                }
            )
        trials = []
        for r, s, m in product(ROLES, SEEDS, schedules("control")):
            v = levels[0]["y"].copy()
            v[1:] += UNITS * (0.2 if m == "uniform" else 0.1)
            trials.append(
                (
                    {"case": "control", "role": r, "seed": s, "method": m},
                    {"internal_state": v, "targets": np.arange(3)},
                )
            )
        rows, obs = physical_scores(levels, trials, 4, UNITS)
        self.assertEqual(len(rows), 60)
        self.assertEqual(len(obs), 4)
        self.assertTrue(all(q["all_directions_sufficient"] for q in obs))
        trials[-1] = (trials[-1][0], None)
        _, gaps = physical_scores(levels, trials, 4, UNITS)
        self.assertEqual(sum(q["complete"] for q in gaps), 3)
