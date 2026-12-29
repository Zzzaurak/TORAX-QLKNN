"""Numerical checks for exported QLKNN heads, no TORAX or Pickle execution needed."""

from __future__ import annotations

import unittest

import numpy as np

from multistep.export_points import scaling, score_points, unpack
from multistep.files import EX, load_arrays, read
from multistep.point_model import FEATURES, HEADS, OUTPUTS, predict, shapes


def toy(variant="mlp"):
    model = dict(
        architecture=np.array(variant),
        features=np.array(FEATURES),
        outputs=np.array(OUTPUTS),
        heads=np.array(HEADS),
        x_scale=np.ones((8, 9)),
        x_shift=np.zeros((8, 9)),
        y_scale=np.ones(8),
        y_shift=np.zeros(8),
        eps=np.array(1e-6),
    )
    for layer, spec in shapes(variant).items():
        for attr, shape in spec.items():
            model[f"{layer}.{attr}"] = np.zeros((8, *shape))
    if "layernorm" in variant:
        model["HiddenNorm.scale"].fill(1)
    model["Dense_3.bias"][:, 0] = [2, -1, 3, -2, 6, 7, -4, -0.5]
    return model


class PointModel(unittest.TestCase):
    def test_original_validation_loss_and_tree(self):
        init = read(EX / "checks/initialization.json")["weights"]["point"]
        file = EX / "weights/B.pkl"
        key = dict(sha256=init["digest"], tree=init["parameters"])
        weights = unpack(file, "mlp", key)
        model = dict(**scaling(), **weights, architecture="mlp")
        data = load_arrays(EX / "data/point_val.npz")
        score = score_points(model, data)
        expected = read(EX / "results/B_DONE.json")["validation_score"]
        self.assertAlmostEqual(score["loss"], 0.1 * expected, places=13)
        with self.assertRaisesRegex(ValueError, "parameter tree"):
            unpack(file, "mlp", dict(key, tree="not-the-expected-weights"))

    def test_ratio_signs_and_zero_readout(self):
        expected = np.array([[2, -2, 6, 0, 0, 0, 0, -0.5]])
        for variant in ("mlp", "layernorm", "residual", "layernorm_residual"):
            model = toy(variant)
            y = predict(model, np.ones((1, 9)))
            np.testing.assert_array_equal(y, expected)
            if "residual" in variant:
                model["CorrectionOut.bias"][0, 0] = 1
                model["y_scale"][0] = 2
                model["y_shift"][0] = -1
                np.testing.assert_array_equal(predict(model, np.ones((1, 9))), expected)
                model["CorrectionOut.bias"][3, 0] = 3
                np.testing.assert_array_equal(predict(model, np.ones((1, 9)))[:, 3:6], [[1, 6, 7]])

    def test_hidden_normalization(self):
        model = toy("layernorm")
        model["Dense_2.bias"][0, :64] = 0.8
        model["Dense_2.bias"][0, 64:] = -0.8
        model["Dense_3.kernel"][0, 3, 0] = 1
        model["HiddenNorm.scale"][0, 3] = 1.5
        model["HiddenNorm.bias"][0, 3] = 0.1
        x = np.tanh(0.8)
        y = predict(model, np.zeros((1, 9)))
        self.assertAlmostEqual(y[0, 0], 2 + 0.1 + 1.5 * x / np.sqrt(x * x + 1e-6), places=13)

    def test_masked_targets(self):
        state = toy()
        x = np.ones((2, 9))
        y = predict(state, x)
        y[0, 0] = np.nan
        mask = np.isfinite(y)
        data = dict(X=x, Y=y, mask=mask, scales=np.ones(8), feature_names=FEATURES, output_names=OUTPUTS)
        self.assertEqual(score_points(state, data)["loss"], 0)
        mask[1, 0] = False
        with self.assertRaises(ValueError):
            score_points(state, data)

    def test_contract_rejects_wrong_columns_or_bad_weights(self):
        model = toy()
        for x in (np.array([1]), np.ones((1, 10)), np.full((1, 9), np.nan), np.ones((1, 9), complex)):
            with self.assertRaises(ValueError):
                predict(model, x)
        with self.assertRaises(ValueError):
            predict(dict(model, features=FEATURES[::-1]), np.ones((1, 9)))
        model["Dense_2.bias"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            predict(model, np.ones((1, 9)))


if __name__ == "__main__":
    unittest.main()
