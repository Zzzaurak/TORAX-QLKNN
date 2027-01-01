"""The portable verifier accounts for every level, model and time horizon."""

import unittest
from itertools import product

from four import audit_fit
from four.design import SEEDS
from four.fit_design import CELLS, label


class Coverage(unittest.TestCase):
    def test_expected(self):
        self.assertEqual(audit_fit.ORDERS, SEEDS)
        self.assertEqual(audit_fit.CELLS, tuple(map(label, CELLS)))
        models = tuple(label(c, s) for c, s in product(CELLS, SEEDS))
        self.assertEqual(audit_fit.INDIVIDUAL, models)
        power = set(audit_fit.expected(False))
        complete = set(audit_fit.expected(True))
        self.assertEqual((len(power), len(complete)), (448, 768))
        self.assertTrue(power < complete)
        self.assertEqual(len({x[:3] for x in complete}), 304)
        self.assertEqual(sum(r[1] == "native" for r in complete), 64)
        self.assertTrue(all(x[1] == "mean" for x in complete - power))
