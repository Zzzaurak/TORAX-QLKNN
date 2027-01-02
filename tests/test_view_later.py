"""Validate field order, global vs per-time reductions and paired CPU controls."""

import unittest

import numpy as np

from four import view_later as v


class View(unittest.TestCase):
    def test_error_path(self):
        raw = np.ones((41, 16, 3))
        train = np.stack([raw, raw, raw])
        ref = raw.copy()
        ref[1:11] += [0.1, 0.2, 0.3]
        z = {
            "train": train,
            "train_avgA_one": train,
            "raw_avgA_one_17": raw,
            "w_17_2": np.ones((41, 16)) / 16,
            "y_17_2": ref,
        }
        out = v.entries(z, "avgA", "one", np.ones(3), 17, 2)
        self.assertEqual(len(out["series"]), 3)
        self.assertEqual(len(out["scores"]), 5)
        for k in v.CURVES:
            np.testing.assert_allclose(out["scores"][k], [0.05, 0.10, 0.15])
            np.testing.assert_allclose(
                out["series"][k][1], np.r_[np.full(10, 0.2), np.zeros(30)]
            )

    def test_controls_and_optional_view(self):
        self.assertIsNone(v.contents(None, None, None))
        data = {}
        previous = {}
        calibrated = {}
        for mw in v.HELD:
            for j in (1, 2):
                for name in v.MODELS:
                    data[f"{name}/one/{mw}/{j}"] = {
                        "scores": {key: [0.1, 0.2, 0.3] for key in v.METHODS}
                    }
                previous[f"{mw}/{j}/80"] = [
                    {key: [0.2, 0.1, 0.3, 0.25] for key in v.METHODS} for _ in v.FILES
                ]
                calibrated[f"{mw}/{j}/80"] = [
                    {key: [0.2, 0.1, 0.3] for key in v.METHODS} for _ in v.MODELS[1:]
                ]
        old = {"scores": previous}
        tr = {"models": v.MODELS[1:], "calibrated": calibrated}
        v.linked(data, old, tr)
        with self.assertRaises(ValueError):
            v.linked(data, old, None)
        data["avgA/one/17/1"]["scores"]["raw"] = [0.2, 0.1, 0.3]
        with self.assertRaises(AssertionError):
            v.linked(data, old, tr)
