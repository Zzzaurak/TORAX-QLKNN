"""Independent geometric projections and paired sampling use the registered experiment."""

import unittest

import numpy as np

from four import audit_geometry_fit as audit
from four import geometry_fit as train


class ScoreTests(unittest.TestCase):
    def test_draws(self):
        self.assertEqual(audit.MODELS, train.MODELS)
        self.assertEqual(
            {str(v): audit.paired(v) for v in audit.SEEDS},
            train.schedules(302209, 7871),
        )

    def test_motion(self):
        x = np.ones((2, 16, 3))
        y = x.copy()
        w = np.ones((2, 16)) / 16
        x[1, :, 1] = 0.5
        y[1, :, 1] = 1.5
        row = audit.score(x, y, w)
        self.assertEqual(row["te"], 1.0)
        change = audit.moves(x, y, w)
        self.assertEqual(change["projection"], -1.0)
        self.assertEqual(change["ratio"], 2.0)
        np.testing.assert_allclose(change["ratio"] * change["signal"], row["te"])
        with self.assertRaises(AssertionError):
            audit.score(x, y, w / 2)
