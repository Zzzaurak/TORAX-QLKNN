"""The six parameter averages use complete, identical-layout five-order groups."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four.transfer_average import GROUPS, MODE, array_file, mean_parameters


class AverageTransfer(unittest.TestCase):
    def test_all_six_and_equal_weight(self):
        self.assertEqual(GROUPS, ("NoneOld", "NoneMix", "OldOld", "OldMix", "MixOld", "MixMix"))
        self.assertEqual(MODE, "twice")
        values = [{"x": np.array([i - 1.0, 2.0]), "y": np.array([i * i * 1.0])} for i in range(5)]
        out = mean_parameters(values)
        np.testing.assert_array_equal(out["x"], [1.0, 2.0])
        np.testing.assert_array_equal(out["y"], [6.0])
        with self.assertRaises(ValueError):
            mean_parameters(values[:4])

    def test_shape_dtype_and_finite(self):
        normal = {"layer": np.ones((2, 3))}
        for bad in (
            {"other": normal["layer"]},
            {"layer": np.zeros((3, 2))},
            {"layer": np.full((2, 3), np.nan)},
            {"layer": np.ones((2, 3), dtype=np.float32)},
        ):
            with self.assertRaises(ValueError):
                mean_parameters([normal] * 4 + [bad])

    def test_existing_network_must_match(self):
        with TemporaryDirectory() as p:
            file = Path(p) / "MixOld.npz"
            v = {"w": np.ones((3, 4))}
            array_file(file, v)
            np.testing.assert_array_equal(array_file(file, v)["w"], v["w"])
            with self.assertRaises(AssertionError):
                array_file(file, {"w": np.zeros((3, 4))})
            with self.assertRaises(ValueError):
                array_file(file, {"q": v["w"]})
