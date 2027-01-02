import unittest

import numpy as np

from four import audit_circular as audit
from four import geometry_fit as baseline


class TemporalAudit(unittest.TestCase):
    def test_paired(self):
        for n in audit.SIZES.values():
            actual = {str(seed): audit.order(seed, n * 17) for seed in audit.a.SEEDS}
            self.assertEqual(actual, baseline.schedules(302209, n * 17))
        self.assertEqual(len(audit.MODELS), 37)
        self.assertEqual(len(set(audit.REPEATS.values())), 7)
        self.assertEqual(len(audit.LEVELS), 7)

    def test_circular_free(self):
        t = np.r_[np.arange(0.0, 2.0, 1 / 64), np.arange(2.0, 81.0, 1.0)]
        c = np.column_stack([t[:-1], t[1:], np.diff(t), np.ones((len(t) - 1, 2))])
        self.assertEqual(audit.timing("free", c), 41)
        c[-1, 1] = 79.9
        with self.assertRaises(ValueError):
            audit.timing("free", c)
