"""Keep the two published heat-source reference levels intact."""

import unittest

import numpy as np

from four import heat_location as heat
from four import location_refinement as study


class Refinement(unittest.TestCase):
    def test_exact_parent_nodes_and_restore(self):
        expected = heat.CORES.copy()
        for case in study.CASES:
            original = heat.contract(case, 2, "a", "b")
            result = study.plan(case, original)
            self.assertEqual(result["inputs"], original["inputs"])
            self.assertEqual(result["ranks"], 12)
            self.assertEqual(result["grid"][764], 2.0)
            self.assertEqual(len(result["grid"]), 925)
            self.assertEqual(result["grid"][-1], 4.0)
            np.testing.assert_allclose(
                result["grid"][::2], original["grid"], rtol=0, atol=1.0e-11
            )
            self.assertEqual(expected, heat.CORES)
            original["solver_after"] = [30, 15]
            with self.assertRaises(ValueError):
                study.plan(case, original)
            self.assertEqual(expected, heat.CORES)
        with self.assertRaises(ValueError):
            study.plan("wave", heat.contract("wave", 2, "a", "b"))
