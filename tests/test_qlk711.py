"""Pure-data tests run under the release analysis lock. Runtime tests require the training lock."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qlk711.dataset import quadrature
from qlk711.flux import fit_scales, flatten


class FineData(unittest.TestCase):
    def test_quadrature_linear_and_equal_power(self):
        t = np.array([0.0, 0.02, 0.5, 7.0, 79.8, 80.0])
        u = np.arange(0, 81, 2)
        for v in (t, u):
            q = quadrature(v)
            self.assertTrue((q > 0).all())
            self.assertAlmostEqual(q @ v, 40.0)
            self.assertAlmostEqual(q.sum(), 1.0)
        xs = [
            (np.zeros((len(v), 17, 10)), np.ones((len(v), 17, 3)) * k, quadrature(v))
            for v, k in [(t, 1), (u, 3)]
        ]
        s = fit_scales(xs)
        np.testing.assert_allclose(s, np.sqrt(5.0))
        f = flatten(xs, s)
        np.testing.assert_allclose(np.mean(f.y * f.weight[:, None], axis=0), [2.0] * 3)
        np.testing.assert_allclose(f.weight.reshape(-1, 17).sum(0), len(t) + len(u))

    def test_bad_times(self):
        for a in [
            [1, 2, 80],
            [0, 2, 1, 80],
            [0.0, 0.0, 80.0],
            [0, 1, 79.99],
            [0, np.nan, 80],
            [0, 80, 81],
        ]:
            with self.assertRaises(ValueError):
                quadrature(a)

    def test_signed_and_outer_scale(self):
        y = np.ones((2, 17, 3)) * -2
        y[:, -1] = 1e4
        y[:, 1] = 0
        x = [(np.zeros((2, 17, 10)), y, quadrature([0, 80]))]
        s = fit_scales(x)
        np.testing.assert_allclose(s[:-1], 2.0)
        np.testing.assert_allclose(s[-1], 1.0e4)
        self.assertEqual(flatten(x, s).y[0, 0], -2.0)


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("jax", "optax", "torax", "fusion_surrogates")),
    "needs TORAX training environment",
)
class RolloutDesign(unittest.TestCase):
    def test_channel_map(self):
        from qlk711.network import combine

        order = ["qi_itg", "qe_itg", "pfe_itg", "qe_tem", "qi_tem", "pfe_tem", "qe_etg", "gamma_max"]
        out = {k: np.array([[v + 1.0]]) for v, k in enumerate(order)}
        np.testing.assert_allclose(combine(out), [[6.0, 6 + 7 / 3, 9.0]])

    def test_coverage(self):
        from qlk711.warm import plan_epochs

        a, _ = plan_epochs(302209)
        for z in a:
            self.assertEqual(z.shape, (1181, 256))
            np.testing.assert_array_equal(np.sort(z[z >= 0]), np.arange(302209))

    def test_numeric_snapshots(self):
        from qlk711.network import load, parameter_shapes, save

        for v in ["mlp", "layernorm", "layernorm_residual", "residual"]:
            p = {
                layer: {k: np.zeros(shape) for k, shape in specs.items()}
                for layer, specs in parameter_shapes(v).items()
            }
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                path = root / "snapshot.npz"
                s = save(path, p, v)
                self.assertEqual(load(root, s).keys(), p.keys())
                path.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    load(root, s)

    def test_schedule_and_padding(self):
        from multistep.protocol import plan_at
        from qlk711.protocol import base_arms, schedule711
        from qlk711.rollout import padded

        arrays, _ = schedule711(302209)
        self.assertEqual(len(base_arms()), 12)
        self.assertEqual(len(set(map(tuple, arrays["starts"]))), 99)
        self.assertEqual(sum(a.method.segments * 120 for a in base_arms()), 8040)
        for a in base_arms():
            plan = plan_at(a.method, arrays, 7)
            n = a.method.segments
            i, r, w = padded(*plan)
            self.assertEqual(len(i), 15)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertTrue((w[n:] == 0).all())
            np.testing.assert_array_equal(r[:n], plan.resets)

    def test_dual_selection(self):
        from multistep.protocol import CANDIDATES
        from qlk711.protocol import choose, winners

        rows = [
            dict(
                power=19,
                update=i,
                score=0.1 + i / 2000,
                complete=True,
                end_s=80,
                metrics=dict(te_keV=1 - i / 150, score=0.1 + i / 2000),
                snapshot={},
            )
            for i in CANDIDATES
        ]
        rows[-1].update(complete=False, end_s=78, score=None)
        result = choose(rows)
        self.assertEqual(result["score"]["update"], 0)
        self.assertEqual(result["te"]["update"], 100)
        self.assertIsNone(winners({"arm": result}, 0.09)["te_under_baseline"])
        rows[2]["power"] = 21
        with self.assertRaises(ValueError):
            choose(rows)


if __name__ == "__main__":
    unittest.main()
