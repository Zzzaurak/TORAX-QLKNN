"""Calibration attribution is exact for equal, opposing and coupled changes."""

import unittest

import numpy as np

from four.calibration_step_scores import components, decompose


class CalibrationStepTest(unittest.TestCase):
    def setUp(self):
        self.ones = np.ones((41, 16, 3))
        self.w = np.ones((41, 16)) / 16.0
        self.beta = np.ones(3) * 0.25

    def test_predictor_and_anchor_cancel(self):
        y = self.ones
        point = (y, y, self.beta)
        other = (2 * y, 2 * y, self.beta)
        delta = decompose(point, other, 3 * y, 3 * y, y, self.w)
        np.testing.assert_allclose(delta[:, 0], [0.25, -0.25, 0])
        np.testing.assert_array_equal(decompose(point, point, y, y, y, self.w), np.zeros((3, 3)))

    def test_three_terms_match_signed_rmse(self):
        rng = np.random.default_rng(14)
        data = self.ones + rng.random((4, *self.ones.shape))
        a, b, c, d = data
        raw = 3 * self.ones
        lo = (a, b, self.beta)
        hi = (c, d, self.beta * 2)
        p = raw + (a - b) * self.beta
        q = raw + (c - d) * self.beta * 2
        y = rng.random(self.ones.shape)
        value = decompose(lo, hi, p, q, y, self.w)

        def f(v):
            return np.sqrt(np.mean((v[1:] - y[1:]) ** 2, axis=(0, 1)))

        np.testing.assert_allclose(value.sum(axis=0), f(q) - f(p))
        with self.assertRaises(AssertionError):
            decompose(lo, hi, p + 0.001, q, y, self.w)

    def test_line_extrapolates(self):
        f = components(
            self.ones,
            {"prediction": [self.ones, 3 * self.ones, 4 * self.ones], "fraction": self.beta},
            23,
        )
        np.testing.assert_allclose(f[1], 4.5 * self.ones)
        with self.assertRaisesRegex(ValueError, "non-training"):
            components(self.ones, {}, 22)
