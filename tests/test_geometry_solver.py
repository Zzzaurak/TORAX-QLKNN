"""Independent four-second grid prefixes for the magnetic geometry comparison."""

import unittest

import numpy as np

from four import matched
from four.geometry_solver import short_grids
from four.regimes import time_grid


class GeometryTest(unittest.TestCase):
    def test_only_the_physical_prefix(self):
        previous = matched.time_grid
        with self.assertRaises(ArithmeticError), short_grids():
            for n in (1, 2):
                full = time_grid(n)
                np.testing.assert_array_equal(matched.time_grid(n), full[full <= 4])
            raise ArithmeticError
        self.assertIs(matched.time_grid, previous)
