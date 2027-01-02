"""Portable responses use equal time weighting and the treated geometry's volumes."""

import unittest

import numpy as np

from four import audit_location as study
from four.external_contrasts import NAMES
from four.heat_location import limits


def mock(geometry=True):
    rho = (2 * np.arange(25) + 1) / 50
    data = {"rho": rho}
    for j in (1, 2):
        t = limits(j)[0]
        n = len(t)
        data["t" + str(j)] = t
        data["y" + str(j)] = np.ones((n, 25, 3))
        data["volume" + str(j)] = np.ones((n, 25))
        data["flux" + str(j)] = np.ones((n, 17, 3))
        data["raw" + str(j)] = np.ones((n, 17, 12))
        if geometry:
            for i in range(len(NAMES)):
                data[f"s{j}_{i}"] = np.ones((n, 16, 3))
    for i in range(len(NAMES)):
        data[f"clock{i}"] = np.r_[np.arange(128) / 64, 2.0, 3.0, 4.0]
        data[f"i{i}"] = np.ones((131, 16, 3))
    return data


class Location(unittest.TestCase):
    def test_both_margins(self):
        q = np.array([2.0, 0.0])
        a = np.array([-1.0, 1.0])
        w = np.array([0.25, 0.75])
        s = study.measure(a, q, q, w)
        self.assertAlmostEqual(s["gain"], -0.5)
        self.assertAlmostEqual(s["to_zero_gain"], 0.5)
        self.assertAlmostEqual(s["to_equal_error"], 1.0)
        self.assertAlmostEqual(s["error"], np.sqrt(3.0))
        with self.assertRaises(ValueError):
            study.measure(a, q, q, 2 * w)
        self.assertIsNone(study.measure(q, 0 * q, q, w)["gain"])

    def test_weighting(self):
        t = np.array([0.0, 0.125, 0.25, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(study.integrate(t) @ t, 2.0)
        np.testing.assert_array_equal(study.times(t), [3, 5])
        coarse = np.array([0.0, 2.0, 4.0])
        x = study.interpolate(t, coarse, coarse[:, None, None] * 4.0)
        np.testing.assert_allclose(x[:, 0, 0], 4 * t)
        with self.assertRaises(ValueError):
            study.times(np.array([0.0, 1.0, 4.0]))

    def test_implicit_and_matched(self):
        self.assertEqual(NAMES, study.MODELS)
        q = mock()
        self.assertTrue(study.validate(q, {"failed": []}, True)["passed"])
        q["raw1"][1, 1, 7] = 2.0
        with self.assertRaises(AssertionError):
            study.validate(q, {"failed": []}, True)
        q = mock(False)
        del q["i0"], q["clock0"]
        self.assertEqual(study.validate(q, {"failed": ["i0"]}, False)["failed"], 1)
        with self.assertRaises(ValueError):
            study.validate(q, {"failed": []}, False)

    def test_combination_terms(self):
        values = {
            ("standard", "A"): 1.0,
            ("standard", "B"): 3.0,
            ("displaced", "A"): 7.0,
            ("displaced", "B"): 5.0,
        }
        self.assertAlmostEqual(study.interaction(values, "A", "B", float), 4.0)
        values["standard", "A"] = None
        self.assertIsNone(study.interaction(values, "A", "B", lambda x: x))

    def test_correction_uses_fixed_location_only(self):
        q = mock(False)
        q["y1"][1:] *= 4.0
        q["y2"][1:] *= 5.0
        for i in range(len(NAMES)):
            q["i" + str(i)][1:] *= 3.0
        other = mock(False)
        for i in range(len(NAMES)):
            other["i" + str(i)][1:] *= 2.0
        bank = {("displaced", c): other for c in study.BACKGROUNDS}
        quality = {k: {"passed": True} for k in bank}
        bank["displaced", "control"] = q
        records = []
        study.profiles(bank, quality, records)
        self.assertEqual(len(records), 444)
        for row in records:
            self.assertAlmostEqual(
                row["te"], {"raw": 1.0, "corrected": 3.0, "static": 4.0}[row["kind"]]
            )
