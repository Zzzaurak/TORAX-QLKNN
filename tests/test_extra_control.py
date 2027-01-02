"""Check that extra meshes are nested and use the registered history."""

import unittest
from unittest import mock

import numpy as np

from four import extra_control as run


class MeshTests(unittest.TestCase):
    def test_midpoint(self):
        t = np.array([24.0, 24.125, 25, 25.5, 26])
        d = run.bisect(t)
        np.testing.assert_array_equal(d[::2], t)
        np.testing.assert_array_equal(d[1::2], [24.0625, 24.5625, 25.25, 25.75])
        for bad in (
            [24.0],
            [24.0, 24.0],
            [26.0, 25.0],
            [24.0, np.nan],
            [2.0, np.nextafter(2.0, 3.0)],
        ):
            with self.assertRaises((RuntimeError, ValueError)):
                run.bisect(bad)

    def test_plan(self):
        x = {"setup": {"driver": "abc"}}
        with mock.patch.object(
            run.restart, "binding", return_value={"restart": "same"}
        ) as bind:
            cfg = run.plan(None, x, "u512-10")
            np.testing.assert_array_equal(cfg["targets"], np.linspace(24.0, 26.0, 513))
            self.assertEqual(cfg["stabilizer"], [10, 5])
            bind.assert_called_once_with(None, "control", 24, 2, 12, "abc", x)
            with mock.patch.object(
                run.base, "schedule", return_value=np.linspace(24.0, 26.0, 245)
            ) as grid:
                tag = run.plan(None, x, "a488-30")
                grid.assert_called_once_with("a244")
                self.assertEqual(len(tag["targets"]), 489)
                self.assertEqual(tag["stabilizer"], [30, 15])

    def test_paired_fields_and_nonuniform_grid(self):
        from four import audit_control_mesh as audit

        p = {"rho": (np.arange(25) + 0.5) / 25, "volume": np.ones(25)}
        q = {}
        done = {}
        for name, n in [
            ("u64-10", 64),
            ("a244", 244),
            ("u256-10", 256),
            ("a244-10", 244),
            ("a244-30", 244),
        ]:
            p[name + "_t"] = np.linspace(24.0, 26.0, n + 1)
            p[name + "_y"] = np.ones((n + 1, 25, 3))
        for b, k in audit.PAIRS:
            t = q[k + "_t"] = run.bisect(p[b + "_t"])
            q[k + "_y"] = np.ones((len(t), 25, 3))
            done[k] = True
        q["u512-10_y"][-1, :, 1] += 0.25
        tables = audit.compute(p, q, done)
        self.assertEqual(len(tables["distance"]), 84)
        self.assertFalse(tables["checks"][0]["passed"])
        self.assertAlmostEqual(tables["checks"][0]["peak"], 0.2)
        self.assertAlmostEqual(tables["checks"][0]["end_te"], 0.25)
        q["a488-30_t"][1] += 0.0001
        with self.assertRaises(AssertionError):
            audit.compute(p, q, done)
        for s in ("_t", "_y"):
            del q["a488-30" + s]
        done["a488-30"] = False
        tables = audit.compute(p, q, done)
        self.assertIsNone(tables["checks"][2]["passed"])
        self.assertEqual(len(tables["distance"]), 60)
