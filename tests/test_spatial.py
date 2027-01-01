"""Retain the order of physical RMSE and ensemble averaging."""

import unittest

import numpy as np

from four.spatial import spatial


class SpatialTerms(unittest.TestCase):
    def test_signed_terms_and_two_weighting_rules(self):
        w = np.array([[0.2, 0.8], [0.4, 0.6]])
        mask = np.array([[True, False], [False, False]])
        a = np.array([[4.0, 2.0], [3.0, 1.0]])[None, :, :, None]
        b = np.array([[1.0, 3.0], [3.0, 1.0]])[None, :, :, None]
        for u, v in [(a, b), (b, a)]:
            values, terms = spatial(u, v, w, mask)
            delta = values["full"][0] - values["full"][1]
            np.testing.assert_allclose(terms.sum(axis=(1, 2)), delta)
        values, terms = spatial(a, b, w, mask)
        self.assertLess(terms[0, 0, 1, 0], 0)
        self.assertGreater(terms[0, 0, 0, 0], 0)
        self.assertAlmostEqual(
            float(values["drop_sites_by_frame"][0][0, 0]), np.sqrt((4 + 4.2) / 2)
        )
        self.assertAlmostEqual(
            float(values["drop_sites_global"][0][0, 0]), np.sqrt((3.2 + 4.2) / 1.8)
        )
        self.assertAlmostEqual(float(values["drop_radii"][0][0, 0]), np.sqrt(2.5))
        self.assertAlmostEqual(float(values["drop_times"][0][0, 0]), np.sqrt(4.2))

    def test_zero_error_and_empty_population(self):
        same = np.zeros((5, 2, 3, 3))
        w = np.ones((2, 3)) / 3
        mask = np.array([[False, True, True], [False, False, False]])
        values, parts = spatial(same, same, w, mask)
        np.testing.assert_array_equal(parts, 0)
        with self.assertRaises(ValueError):
            spatial(same, same, w, np.ones((2, 3), dtype=bool))
        with self.assertRaises(ValueError):
            spatial(same, same, w, mask.astype(float))


if __name__ == "__main__":
    unittest.main()
