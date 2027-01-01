"""Compare stored-node errors and integrated errors independently from the solver."""

import unittest

import numpy as np

from four.audit_series import errors, expected


class TrajectoryAudit(unittest.TestCase):
    def setUp(self):
        t = np.arange(81.0, dtype=float)
        x = np.ones((81, 16, 3))
        self.a = dict(t=t, y=x, rho=np.linspace(0.26, 0.86, 16), weight=np.ones((81, 16)) / 16)
        self.b = dict(t=t[::2], y=x[::2].copy())

    def test_sampling_alias(self):
        self.a["y"][1, :, 1] = 3.0
        early = errors(self.a, self.b, 4, True)
        self.assertEqual(early["te"], 0.0)
        self.assertAlmostEqual(early["dense_te"], 1.0)
        self.assertAlmostEqual(errors(self.a, self.b, 80, True)["dense_te"], np.sqrt(4.0 / 80))
        self.assertIsNone(errors(self.a, self.b, 80, False)["dense_te"])

    def test_no_initial_or_missing_target(self):
        self.b["y"][1, 0, 0] += 4.0
        self.assertAlmostEqual(errors(self.a, self.b, 4, True)["ti"], 1.0 / np.sqrt(2.0))
        self.b["t"] = self.b["t"].copy()
        self.b["t"][1] = 2.001
        with self.assertRaises(AssertionError):
            errors(self.a, self.b, 4, True)

    def test_output_shape(self):
        self.assertEqual(
            [len(set(expected(k))) for k in ["native", "expanded", "physical"]], [48, 360, 480]
        )
        with self.assertRaises(ValueError):
            errors(self.a, {**self.b, "y": np.zeros_like(self.b["y"])}, 4, False)
        self.a["weight"][0] = 0.0
        with self.assertRaises(ValueError):
            errors(self.a, self.b, 4, False)


if __name__ == "__main__":
    unittest.main()
