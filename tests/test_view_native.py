"""Keep incomplete branches separate and average only the three repeat powers."""

import unittest
from itertools import product

from four.view_native import ALL, COUNTS, FILES, POWERS, new_cases, pack


class SingleFiles(unittest.TestCase):
    def test_aggregate(self):
        values = {(k, n, p): [float(p), n] for k, n, p in product(FILES, COUNTS, POWERS)}
        one = pack(values)
        self.assertEqual(len(one["test"]), 12)
        self.assertEqual(one["test"][7], [61 / 3, 128.0])
        self.assertEqual(one["19"][7], [19.0, 128.0])
        values["avgA", 128, 23] = None
        self.assertIsNone(pack(values)["test"][7])
        del values["avgA", 128, 23]
        with self.assertRaises(ValueError):
            pack(values)

    def test_regime_duplicate_and_grid(self):
        costs = [
            dict(case=c, model=k, steps=n, complete=True, calls=300, inner=601)
            for c, k, n in product(ALL, FILES, COUNTS)
        ]
        rows = [
            dict(
                **v,
                level=level,
                end=4,
                peak=0.0099,
                passed=True,
                ti=0.1,
                te=0.5,
                ne=0.4,
                dense_te=0.6,
            )
            for v, level in product(costs, [1, 2])
        ]
        self.assertEqual(
            new_cases(rows, costs)["control/1/4"]["values"][7], [0.5, 0.6, 0.1, 0.4, 300.0, 601.0]
        )
        with self.assertRaises(ValueError):
            new_cases(rows + rows[:1], costs)
        with self.assertRaises(ValueError):
            new_cases(rows[1:], costs)
        rows[0]["peak"] = 0.01
        with self.assertRaises(ValueError):
            new_cases(rows, costs)


if __name__ == "__main__":
    unittest.main()
