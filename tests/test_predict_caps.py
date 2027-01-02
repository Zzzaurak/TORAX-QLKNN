"""Verify the native replay grid before accepting any temperature score."""

import unittest

import numpy as np

from four.power_anchors import truth
from four.predict_caps import LATER, check, extract
from multistep.files import EX, read
from multistep.metrics import UNITS
from multistep.protocol import TIMES


def replay(cap):
    t = np.r_[np.arange(128) / 64.0, np.arange(2.0, 80.0, cap), 80.0]
    calls = np.column_stack([t[:-1], t[1:], np.diff(t)])
    return {
        "internal_state": np.ones((len(t), 25, 3)),
        "internal_t": t,
        "targets": np.searchsorted(t, TIMES),
        "calls": calls,
    }


class NativeReplay(unittest.TestCase):
    def test_caps(self):
        for cap in LATER:
            check(replay(cap), cap)
        with self.assertRaises(AssertionError):
            check(replay(0.5), 0.25)
        with self.assertRaises(ValueError):
            check(replay(0.25), 0.375)
        x = replay(0.25)
        x["calls"][100, 2] = 0.25
        with self.assertRaises(AssertionError):
            check(x, 0.25)
        x = replay(1.0)
        x["internal_state"][0, 2, 1] = np.nan
        with self.assertRaises(ValueError):
            check(x, 1.0)

    def test_scored_mask_and_units(self):
        x = replay(0.25)
        w = np.array(read(EX / "checks/training_windows.json")["weight"])
        y = truth(19)[0].copy()
        y[1:] += np.array([0.01, 0.05, 0.03])
        engine = x["internal_state"][x["targets"]]
        engine[:, w > 0] = y * UNITS
        x["internal_state"][x["targets"]] = engine
        rows, z, _ = extract(x, w, 19)
        self.assertEqual(len(rows), 656)
        np.testing.assert_allclose(z, [0.01, 0.05, 0.03], atol=1.0e-13)
        self.assertAlmostEqual(rows[16]["raw_Te_keV"] - rows[16]["reference_Te_keV"], 0.05)
