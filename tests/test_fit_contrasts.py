"""Only matched seeds can enter the model comparisons."""

import unittest
from itertools import product

import numpy as np

from four.fit_contrasts import (
    FIELDS,
    LEVEL,
    POWERS,
    SLOTS,
    contrasts,
    paired,
    pairs,
    summarize,
)
from four.fit_design import CELLS


class Comparisons(unittest.TestCase):
    def test_effect_convention(self):
        data = {}
        for c in CELLS:
            t, p, g = [int(q == level[1]) for q, level in zip(c, LEVEL, strict=True)]
            data[c] = np.full(
                (5, 3), 1 + 3 * t + 2 * p + g + 4 * t * p + 6 * t * p * g, dtype=float
            )
        e = contrasts(data)
        self.assertEqual(len(e), 7)
        np.testing.assert_allclose(e["training"], 6.5)
        np.testing.assert_allclose(e["training*pre"], 7.0)
        np.testing.assert_allclose(e["training*pre*method"], 6.0)
        self.assertEqual(len(list(pairs())), 12)

    def test_outlying_power(self):
        a = np.full((5, 3), 5.0)
        d = paired(a, a + [1, 1, -3])
        self.assertEqual(d["wins"], 5)
        self.assertEqual(d["powers_won"], 1)
        self.assertAlmostEqual(d["power_drop_max"], 1)
        self.assertAlmostEqual(d["order_drop_max"], -1 / 3)

    def test_incomplete(self):
        bank = {k: dict.fromkeys(FIELDS, 1.0) for k in product(CELLS, SLOTS, POWERS)}
        bank[CELLS[0], SLOTS[0], 17] = None
        groups, diffs, effects = summarize(bank)
        self.assertEqual(len(groups), 80)
        self.assertEqual(sum(r["complete"] < r["expected"] for r in groups), 2)
        self.assertEqual(sum(not r["complete"] for r in diffs), 6 * len(FIELDS))
        self.assertEqual(len(effects), 8 * 7 * len(FIELDS))
        del bank[CELLS[0], SLOTS[0], 17]
        with self.assertRaises(ValueError):
            summarize(bank)
