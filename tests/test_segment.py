"""Endpoint agreement alone cannot certify a ranking of *mean* RMSE values."""

import unittest

import numpy as np

from four.segment import compare, mean_distance


class SegmentTests(unittest.TestCase):
    def test_same_endpoints_opposite_interior(self):
        # The first mean is 0.5 on the segment. The second norm dips to 0.2.
        q = compare([[0.0, 0.0], [1.0, 0.0]], [[0.5, 0.2], [0.5, 0.2]], [0.0, 0.0], [1.0, 0.0])
        self.assertTrue(q["endpoints_agree"])
        self.assertFalse(q["all_directions_sufficient"])
        self.assertEqual(q["status"], "reversal")
        self.assertAlmostEqual(q["at_min"], 0.5)
        self.assertAlmostEqual(q["smallest_observed"], -0.3)

    def test_constant_grid_zero_and_ties(self):
        zero = np.zeros(3)
        a = np.ones((5, 3))
        b = a * 2
        self.assertEqual(compare(b, a, zero, zero)["status"], "new")
        self.assertTrue(compare(b, a, zero, zero)["all_directions_sufficient"])
        self.assertEqual(compare(a, b, zero, zero)["status"], "old")
        self.assertEqual(compare(a, a, zero, zero)["status"], "unresolved")
        q = mean_distance(np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([2.0, 0.0]))
        self.assertEqual(q(0.5), (1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "Invalid profile set"):
            compare(a, a[:4], zero, zero)

    def test_randomized_bound_and_shared_reference(self):
        g = np.random.default_rng(20261210)
        x = np.linspace(0.0, 1.0, 801)[:, None, None]
        for _ in range(40):
            a, b = g.standard_normal((2, 5, 4))
            lo, hi = g.standard_normal((2, 4))
            z = lo + x * (hi - lo)
            d = (np.linalg.norm(b - z, axis=-1) - np.linalg.norm(a - z, axis=-1)).mean(axis=-1)
            r = compare(a, b, lo, hi)
            np.testing.assert_allclose(
                [r["fine_gap"], r["coarse_gap"]], d[[0, -1]], rtol=1.0e-11, atol=1.0e-13
            )
            if r["status"] == "new":
                self.assertGreaterEqual(-d.max() + 1.0e-12, r["margin"])
                self.assertLess(d.max(), 0.0)
            elif r["status"] == "old":
                self.assertGreaterEqual(d.min() + 1.0e-12, r["margin"])
                self.assertGreater(d.min(), 0.0)
            elif r["status"] == "reversal":
                self.assertLess(r["smallest_observed"], 0.0)
                self.assertGreater(r["largest_observed"], 0.0)


if __name__ == "__main__":
    unittest.main()
