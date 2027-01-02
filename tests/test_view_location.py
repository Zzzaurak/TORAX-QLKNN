"""Keep separate effects of background, source displacement and their interaction."""

import unittest
from unittest.mock import patch

import numpy as np

from four import view_location as v


class HeatView(unittest.TestCase):
    def test_order_radii_and_missing_pairs(self):
        inputs = {}
        for (place, case), value in zip(
            [(p, c) for c in ["current", "boundary"] for p in ["displaced", "standard"]],
            [30.0, 15.0, 10.0, 6.0],
            strict=True,
        ):
            x = np.full((2, 16, 3), value)
            x[1, 5, 1] = value * 2
            inputs[place, case] = x

        def forecast(x, i):
            if i == 4 and x[0, 0, 0] == 6.0:
                return None
            return x / 2

        with (
            patch.object(v.study, "sample", lambda x, level: (x * level, None)),
            patch.object(v.study, "prediction", forecast),
        ):
            q = v.traces(inputs, "current", "boundary")
        self.assertEqual(q["reference"]["1"][0][2][5], 11)
        self.assertEqual(q["reference"]["2"][1][1][5], 44)
        self.assertEqual(q["forecasts"][v.study.MODELS[3]][1][1][5], 11)
        self.assertNotIn(v.study.MODELS[4], q["forecasts"])
        self.assertEqual(len(q["forecasts"]), 17)
        self.assertEqual(len(set(v.PAIRS)), 8)

    def test_absent_and_unlinked(self):
        self.assertIsNone(v.contents(None, None, None))
        with self.assertRaises(ValueError):
            v.contents(None, None, "x")
