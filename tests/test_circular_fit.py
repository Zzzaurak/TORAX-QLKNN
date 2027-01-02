import unittest

import numpy as np

from four import circular_fit as f
from four import circular_windows as w


class PairTests(unittest.TestCase):
    def test_order(self):
        for s in f.SEEDS:
            old = None
            for k, n in w.NODES.items():
                p = f.indices(k, s)
                np.testing.assert_array_equal(p, f.indices(k + "_keep", s))
                if old is not None:
                    np.testing.assert_array_equal(p[:, :128], old)
                old = p[:, :128]
                self.assertTrue((old >= 0).all() and old.max() < 302209)
                counts = np.bincount(p[:, 128:].ravel() - 302209)
                self.assertEqual(len(counts), n * 17)
                self.assertGreater(counts.min(), 0)
                self.assertLessEqual(counts.max() - counts.min(), 1)

    def test_shape(self):
        self.assertEqual(len(set(f.MODELS)), 37)
        self.assertEqual(len(set(w.CASES)), 7)
        with self.assertRaises(ValueError):
            f.indices("unknown", f.SEEDS[0])
