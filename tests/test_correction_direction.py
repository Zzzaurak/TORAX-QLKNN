"""Check exact RMSE accounting and distinguish sign from amplitude."""

import unittest

import numpy as np

from four.correction_direction import geometry


class Direction(unittest.TestCase):
    def test_sign_size_and_tie(self):
        w = np.ones((2, 4)) / 4
        z = np.zeros_like(w)
        for scale in [0, 1, 2, 3, -1]:
            result, parts = geometry(w, z, scale * w, w)
            key = {0: "unchanged", 1: "improved", 2: "tie", 3: "overshoot", -1: "nonpositive"}[
                scale
            ]
            self.assertEqual(result["direction"], key)
            self.assertAlmostEqual(result["amplitude"] + result["alignment"], parts.sum())
            self.assertAlmostEqual(parts.sum(), (abs(scale - 1) - 1) / 4)
            if scale:
                self.assertAlmostEqual(result["zero_crossing"], 2 / scale)
                self.assertAlmostEqual(result["cosine"], np.sign(scale))
            else:
                self.assertIsNone(result["cosine"])

    def test_weights_and_zero(self):
        w = np.array([[0.25, 0.75], [0.75, 0.25]])
        z = np.zeros_like(w)
        a, p = geometry(z, z, z, w)
        self.assertEqual(a["direction"], "unchanged")
        self.assertEqual(p.sum(), 0)
        x = np.array([[1, 0], [1, 0]])
        y = np.array([[0, 1], [0, 1]])
        r, p = geometry(y, z, x, w)
        self.assertEqual(r["direction"], "nonpositive")
        self.assertAlmostEqual(p.sum(), 1.0 - np.sqrt(0.5))
        with self.assertRaises(AssertionError):
            geometry(y, z, x, w * 2)
        with self.assertRaises(ValueError):
            geometry(y, z, x, -w)
