"""Check closed-form baselines against independent fits and orthogonal errors."""

import unittest

import numpy as np

from four import power_controls as pc


class ControlsTest(unittest.TestCase):
    def test_fits(self):
        rng = np.random.default_rng(4)
        train = rng.normal(size=(3, 6))
        p = np.array([18, 20, 22])
        for mw in pc.POWERS:
            estimated, _ = pc.controls(train, mw)
            for key, degree in [("affine", 1), ("quadratic", 2)]:
                x = np.vander((p - 20) / 2, degree + 1)
                fitted = np.linalg.lstsq(x, train, rcond=None)[0]
                y = np.vander([(mw - 20) / 2], degree + 1)[0] @ fitted
                np.testing.assert_allclose(estimated[key], y, atol=1e-13)
            np.testing.assert_allclose(
                estimated["outer"], train[0] + (mw - 18) / 4 * (train[2] - train[0])
            )
            i = 0 if mw < 20 else 1
            np.testing.assert_allclose(
                estimated["adjacent"],
                train[i] + (mw - p[i]) / 2 * (train[i + 1] - train[i]),
            )

    def test_orthogonal_error(self):
        rng = np.random.default_rng(17)
        w = rng.uniform(0.1, 1, (40, 16))
        w /= w.sum(axis=1, keepdims=True)
        change, curve, truth, line = rng.normal(size=(4, 40, 16, 3))
        curve[:, :, 2] = 0
        a, b, slope = pc.project(change, curve, w)
        self.assertEqual(slope[2], 0)
        np.testing.assert_allclose(a + b, change)
        np.testing.assert_allclose(
            (w[..., None] * curve * b).sum(axis=(0, 1)), 0, atol=2e-12
        )
        scores = [
            pc.scores(y, truth, w)[1] for y in (line, line + a, line + b, line + change)
        ]
        p, q = pc.difference(*scores)
        np.testing.assert_allclose(p + q, scores[0] - scores[3])
        self.assertEqual(p[2], 0)
        zero = np.zeros(3)
        u, v = pc.difference(zero, zero, zero, zero)
        np.testing.assert_array_equal(u + v, zero)

    def test_frame_and_power_removals(self):
        kinds = list(pc.cuts())
        self.assertEqual(len(kinds), 229)
        for code, first, n, powers, keep in kinds:
            if code == "frames":
                np.testing.assert_array_equal(
                    np.setdiff1d(pc.TIMES[1:], pc.TIMES[1:][keep]),
                    np.arange(first, first + 2 * n, 2),
                )
            elif code == "power":
                self.assertEqual(set(powers), set(pc.TEST) - {first})
