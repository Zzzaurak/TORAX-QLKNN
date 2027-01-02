"""Within-grid closure diagnostics independent of the TORAX driver."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four import audit_channels as a
from four import channel_paths as b
from multistep.files import save_arrays, sha, table, write


class ChannelPaths(unittest.TestCase):
    def test_weights(self):
        t = np.linspace(78.0, 80.0, 65)
        v = np.array([0.1, 0.9])
        for name, center in zip(a.SCOPES, [80.0, 80.0, 79.0, 78.5, 79.5], strict=True):
            w = a.quadrature(name, t, v)
            np.testing.assert_allclose(w.sum(axis=0), v)
            np.testing.assert_allclose((t[:, None] * w).sum(), center)
        with self.assertRaises(AssertionError):
            a.quadrature("early", np.linspace(78.0, 80.0, 64), v)

    def test_fixed_product_and_reverse(self):
        u = np.array([[[1.0, 2.0, 6.0], [1.0, 4.0, 3.0]]])
        v = np.array([[[1.0, 3.0, 4.0], [1.0, 4.0, 3.0]]])
        w = np.array([[0.25, 0.75]])
        m, parts = a.difference(u, v, v, w)
        self.assertEqual(m["before"], 0.5)
        self.assertEqual(m["after"], 0)
        self.assertEqual(m["density"], -0.5)
        self.assertEqual(m["cosine"], -1.0)
        np.testing.assert_array_equal(parts, [[0.0, 0.0], [-0.5, 0.0]])
        back, reversed_parts = a.difference(v, u, v, w)
        self.assertEqual(back["change"], 0.5)
        np.testing.assert_array_equal(reversed_parts, -parts)

    def test_fixed_density_and_zero(self):
        u = np.ones((2, 3, 3))
        w = np.full((2, 3), 1 / 6)
        v = u.copy()
        v[..., 1] *= 1.5
        delta, parts = a.difference(u, v, u, w)
        self.assertIsNone(delta["cosine"])
        np.testing.assert_allclose(parts.sum(axis=1), [0.5, 0])
        same, both = a.difference(u, u, u, w)
        self.assertEqual(same["change"], 0)
        np.testing.assert_array_equal(both, 0)

    def test_random(self):
        rng = np.random.default_rng(10)
        w = rng.uniform(0, 1, size=(15, 16))
        x, y, z = rng.uniform(0.1, 30, size=(3, *w.shape, 3))
        record, radial = a.difference(x, y, z, w / w.sum())
        np.testing.assert_allclose(record["change"], radial.sum(), atol=1.0e-14)
        x[0, 1, 2] = 0
        with self.assertRaises(ValueError):
            a.difference(x, y, z, w / w.sum())

    def test_portable_and_corruption(self):
        with TemporaryDirectory() as td:
            p = Path(td)
            initial = np.ones((25, 3))
            data = {
                "rho": np.arange(25) / 25 + 0.02,
                "volume": np.arange(1.0, 26.0),
                "start": initial,
                "target": initial,
            }
            for n in a.STEPS:
                time = np.linspace(78, 80, n + 1)
                data[f"t_{n}"] = time
                for i, k in enumerate(a.CELLS):
                    data[f"{k}_{n}"] = initial[None, :, :] + (time[:, None, None] - 78) * i
            for mw in a.POWERS:
                save_arrays(p / f"{mw}.npz", **data)
            rows = a.compute(p)
            self.assertTrue(all(r["passed"] and r["peak"] == 0.0 for r in rows["grids"]))
            np.testing.assert_allclose(
                [
                    r["te"]
                    for r in rows["metrics"]
                    if r["key"] == "FN" and r["window"] == "endpoint"
                ],
                2.0,
            )
            for k, values in rows.items():
                table(p / (k + ".csv"), values)
            proof = {
                "paths": {fp.name: sha(fp) for fp in p.glob("*.npz")},
                "tables": {k: sha(p / (k + ".csv")) for k in rows},
                "audit": sha(Path(a.__file__)),
            }
            write(p / "manifest.json", proof)
            a.verify(p)
            grids = [
                {
                    "mw": r["power"],
                    "upper": r["upper"],
                    "lower": r["upper"] // 2,
                    "passes": r["passed"],
                    "key": r["key"],
                    "peak": r["peak"],
                    "complete": True,
                }
                for r in rows["grids"]
            ]
            end = [
                {
                    "mw": r["power"],
                    "n": r["steps"],
                    "key": r["key"],
                    "complete": True,
                    **{f: r[f] for f in a.FIELDS},
                }
                for r in rows["metrics"]
                if r["window"] == "archive"
            ]
            table(p / "endpoint.csv", end)
            table(p / "grids.csv", grids)
            b.crosscheck(p, rows)
            with self.assertRaises(ValueError):
                a.verify(p)
            end[0]["ne"] += 0.5
            table(p / "endpoint.csv", end)
            with self.assertRaises(AssertionError):
                b.crosscheck(p, rows)
