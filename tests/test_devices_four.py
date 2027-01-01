"""Device comparison keeps every state and distinguishes timing exclusions."""

from unittest import TestCase

import numpy as np

from four.device_paths import difference, group
from multistep.metrics import UNITS


class Replay(TestCase):
    def path(self, n):
        return {
            "internal_state": np.tile(UNITS, (40 * n + 1, 25, 1)),
            "internal_t": np.linspace(0.0, 80.0, 40 * n + 1),
            "targets": np.arange(41) * n,
            "calls": np.ones((40 * n, 6)),
        }

    def test_internal_and_output(self):
        a = self.path(2)
        b = self.path(2)
        b["internal_state"][3, 7, 0] += 0.5
        b["internal_state"][4, 6, 2] += UNITS[2] / 4
        b["calls"][3, 4] += 1
        q = difference(b, a)
        self.assertEqual(q["ne_1e19_m3"], 0.25)
        self.assertEqual(q["ti_keV"], 0.0)
        self.assertEqual(q["internal_relative"], 0.5)
        self.assertFalse(q["same_iterations"])
        v = difference(b, self.path(1))
        self.assertFalse(v["same_grid"])
        self.assertIsNone(v["internal_relative"])

    def test_speed_and_exclusion(self):
        same = difference(self.path(1), self.path(1))
        row = {
            "case": "circular",
            "second_device": "A",
            "second_backend": "gpu",
            "complete": True,
            "timed": True,
            "cpu_seconds": 16,
            "second_seconds": 4,
            "stepwise_relative": 0.0,
            **same,
        }
        records = [
            row,
            {**row, "timed": False, "second_seconds": 102},
            {**row, "complete": False},
        ]
        first, total = group(records)
        self.assertEqual(total["expected"], 3)
        self.assertEqual(first["complete"], 2)
        self.assertEqual(total["timed"], 1)
        self.assertEqual(total["ratio_median"], 4.0)
        mixed = list(group([row, {**row, "case": "other", "second_device": "B"}]))[-1]
        self.assertEqual(mixed["device_count"], 2)
        self.assertNotIn("ratio_median", mixed)
