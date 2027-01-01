"""Check all pairing directions, including trajectory failures and changing test powers."""

import unittest
from itertools import product

from four.short_projection import DT, METHODS, POWERS, SAMPLERS, SEEDS
from four.view_cross import pack


class ViewCross(unittest.TestCase):
    def rows(self):
        for p, (i, a), (j, method), (k, t), (m, r), s in product(
            POWERS, enumerate(SAMPLERS), enumerate(METHODS), enumerate(DT), enumerate(DT), SEEDS
        ):
            y = 1000 * i + 100 * j + 10 * k + m
            yield dict(
                case=p,
                sampler=a,
                strategy=method,
                training=t,
                inference=r,
                seed=s,
                complete=True,
                ti=1.0,
                te=float(y + p),
                ne=1.0,
            )

    def test_each_bit_changes_one_factor(self):
        data = pack(list(self.rows()), METHODS)
        self.assertTrue(data["projected"])
        arr = data["scores"]["test"]
        self.assertEqual(len(arr), 16)
        for k in range(16):
            for shift, delta in [(8, 1000), (4, 100), (2, 10), (1, 1)]:
                self.assertAlmostEqual(abs(arr[k][0][1] - arr[k ^ shift][0][1]), delta)
        self.assertAlmostEqual(arr[0][3][1], (17 + 21 + 23) / 3)

    def test_no_imputation(self):
        rows = list(self.rows())
        row = next(v for v in rows if v["case"] == 17)
        row["complete"] = False
        data = pack(rows, METHODS)["scores"]
        self.assertIsNone(data["test"][0][0])
        self.assertIsNone(data["17"][0][0])
        self.assertIsNotNone(data["23"][0][0])
        with self.assertRaises(ValueError):
            pack(rows + [rows[0]], METHODS)
        with self.assertRaises(ValueError):
            pack(rows[:-1], METHODS)


if __name__ == "__main__":
    unittest.main()
