"""The calibration supplement never treats a change of physical settings as power."""

import unittest

import numpy as np

from four.audit_calibration import GROUPS, at_times, expected
from four.transfer_average import GROUPS as MODELS


class TransferCalibrationTest(unittest.TestCase):
    def test_comparisons(self):
        self.assertEqual(set(GROUPS), set(MODELS))
        old, all_rows = expected(False), expected(True)
        self.assertEqual((len(old), len(all_rows)), (240, 720))
        self.assertTrue(old < all_rows)
        self.assertEqual({r[2] for r in all_rows - old}, {"raw", "offset20"})
        self.assertEqual({r[0] for r in old}, {"19", "17", "21", "23"})
        self.assertIn(("17", "OldOld", "linear", 1, 80), old)
        self.assertIn(("circular", "MixOld", "raw", 2, 4), all_rows)

    def test_no_interpolated_outputs(self):
        t = np.linspace(0, 80, 321)
        np.testing.assert_array_equal(at_times(t), np.arange(0, 321, 8))
        with self.assertRaises(AssertionError):
            at_times(np.delete(t, 8))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            at_times(t[::-1])
