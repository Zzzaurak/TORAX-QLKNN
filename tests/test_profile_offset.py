"""Training-only output calibration and direct, independent readback."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four.audit_offsets import check_row, coefficient, rebuild, required
from four.offset_scores import metrics
from four.profile_offset import (
    SIZE,
    TIMES,
    TRAIN,
    apply,
    fraction,
    read_anchor,
    variants,
)


class TrainingOffset(unittest.TestCase):
    def setUp(self):
        self.w = np.full(SIZE[:2], 1 / 16)
        self.base = np.full((3, *SIZE), 4.0)
        self.y = self.base.copy()
        self.z = self.base.copy()
        self.z[1, 1:] += 0.25
        self.y[1, 1:] += np.array([0.1, -0.1, 0.4])
        self.raw = self.z[1].copy()
        self.data = {
            "powers": np.array(TRAIN),
            "t": TIMES,
            "truth": self.y,
            "prediction": self.z,
            "weight": self.w,
            "rho": np.arange(16) * 0.04 + 0.26,
            "fraction": np.array([0.4, 0.0, 1.0]),
            "model": "test",
        }

    def test_clips_one_direction_and_recovers_curvature(self):
        np.testing.assert_allclose(fraction(self.y, self.z, self.w), [0.4, 0.0, 1.0])
        np.testing.assert_allclose(coefficient(self.data), [0.4, 0.0, 1.0])
        np.testing.assert_array_equal(fraction(self.y, self.base, self.w), np.zeros(3))

    def test_forecasts_do_not_change_the_fit(self):
        d = self.raw.copy()
        before = self.data["fraction"].copy()
        for power in (19, 17, 21, 23, None):
            r = variants(self.y, self.z, self.w, d, power)
            b = rebuild(self.data, d, str(power), before)
            self.assertEqual(set(r), set(b))
            self.assertEqual(len(r), 2 if power is None else 5)
            for name, values in r.items():
                np.testing.assert_allclose(values, b[name])
                np.testing.assert_array_equal(values[0], d[0])
            np.testing.assert_array_equal(d, self.raw)
            np.testing.assert_array_equal(self.data["fraction"], before)
        np.testing.assert_allclose(r["offset20"], self.y[1])

    def test_cannot_use_training_as_control_or_change_the_domain(self):
        with self.assertRaises(ValueError):
            variants(self.y, self.z, self.w, self.raw, 18)
        with self.assertRaises(ValueError):
            variants(self.y, self.z, self.w, self.raw[:, :15], 19)
        with self.assertRaises(AssertionError):
            fraction(self.y, self.z, self.w * 2)
        bad = self.raw.copy()
        bad[-1, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            variants(self.y, self.z, self.w, bad, 19)

    def test_offset_outputs_are_not_clipped(self):
        v = self.raw.copy()
        v[2, 0, 0] = 0.01
        r = variants(self.y, self.z, self.w, v, 17)
        q = metrics(r["offset20"], self.y[0], self.w, 4)
        self.assertFalse(q["positive"])
        self.assertLess(q["minimum"], 0.0)

    def test_metrics_exclude_selected_events_without_changing_full_score(self):
        p = self.base[0].copy()
        p[[1, 10, 11], :, 1] += 1
        p[-1, :, 2] += 0.25
        row = metrics(p, self.base[0], self.w, 80)
        self.assertEqual(row["te_no_events"], 0.0)
        self.assertEqual(row["ne_to78"], 0.0)
        self.assertAlmostEqual(row["te"], np.sqrt(3 / 40))
        self.assertAlmostEqual(row["ne"], np.sqrt(0.25**2 / 40))
        r = {k: str(v) for k, v in row.items()}
        self.assertLess(check_row(r, {"w": self.w, "t": TIMES, "y": self.base[0]}, p, 80), 1.0e-12)
        r["te"] = "0"
        with self.assertRaises(AssertionError):
            check_row(r, {"w": self.w, "t": TIMES, "y": self.base[0]}, p, 80)

    def test_archive_and_time_axis(self):
        for n in (160, 320, 480):
            self.assertEqual(len(required(n)), n)
        with self.assertRaises(ValueError):
            required(479)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "avgA.npz"
            np.savez(path, **self.data)
            a = read_anchor(path)
            t = np.arange(81)
            raw = {"t": t, "y": self.raw[t // 2]}
            results = apply(a, raw, 23)
            np.testing.assert_array_equal(results["raw"], self.raw)
            raw["t"] = t.astype(float)
            raw["t"][20] += 0.01
            with self.assertRaises(AssertionError):
                apply(a, raw, 23)
            self.data["fraction"][0] = 1.0
            np.savez(path, **self.data)
            with self.assertRaises(AssertionError):
                read_anchor(path)
