"""Dense startup diagnostics exclude interpolated states from the shared-frame comparison."""

import unittest
from itertools import product

import numpy as np

from four.startup_trace import (
    MARKS,
    RULES,
    SAMPLERS,
    SEEDS,
    STRATEGIES,
    compare,
    evaluate,
    locate,
)


class StartupTrace(unittest.TestCase):
    def test_all_nominal_shared_nodes(self):
        self.assertEqual(
            MARKS, (0.25, 0.5, 0.625, 0.75, 0.875, 1.0, 1.5, 1.625, 1.75, 1.875, 2.0, 4.0)
        )

    def test_distinguishes_first_interior_error(self):
        t = np.array([0.0, *MARKS])
        w = np.ones((len(t), 25)) / 25
        ref = np.ones_like(w)
        x = ref.copy()
        x[5] += 1.0
        r, d, f = evaluate(t, ref, w, t, x)
        self.assertEqual(r["frames"], 0.0)
        self.assertGreater(r["first"], 0.0)
        self.assertEqual(r["second"], 0.0)
        self.assertAlmostEqual(r["dense"] * np.sqrt(2.0), r["first"])
        np.testing.assert_array_equal(d, f[1:])

    def test_missing_marks(self):
        t = np.array([0.0, *MARKS])
        w = np.ones((len(t), 25)) / 25
        ref = np.ones_like(w)
        time = np.delete(t, 3)
        r, d, f = evaluate(t, ref, w, time, np.ones((len(time), 25)))
        self.assertTrue(np.isnan(d[2]))
        self.assertEqual(r["dense"], 0.0)
        self.assertEqual(f.max(), 0.0)
        _, ok = locate(time + 1.0e-11, t)
        self.assertEqual(np.where(~ok)[0].tolist(), [3])
        z = evaluate(t, ref, w, t, ref)
        bank = {k: z for k in product(SAMPLERS, STRATEGIES, SEEDS, RULES)}
        bank[next(iter(bank))] = (r, d, f)
        rows = []
        curves = []
        common = compare(bank, t, rows, curves)
        self.assertNotIn(t[3], common)
        self.assertFalse(curves[3]["node"])
        self.assertEqual(len(rows), 210 * (len(common) + 5))
        self.assertTrue(all(row["change"] == 0.0 for row in rows))

    def test_unsorted_or_missing_required_time(self):
        with self.assertRaises(ValueError):
            locate([0.0, 1.0, 0.5], [0.0, 1.0])
        t = np.array([0.0, *MARKS])
        q = np.ones((len(t), 25))
        with self.assertRaisesRegex(ValueError, "Missing requested"):
            evaluate(t, q, q / 25, np.delete(t, -2), q[:-1])


if __name__ == "__main__":
    unittest.main()
