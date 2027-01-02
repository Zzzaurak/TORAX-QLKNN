"""Paired effects of the external controls and the three training axes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four.external_contrasts import (
    NAMES,
    checked,
    comparisons,
    response,
    scenarios,
    weighted,
)
from multistep.files import sha


class ExternalContrasts(unittest.TestCase):
    def test_response_components(self):
        q = np.array([3.0, 4.0])
        r = response(2 * q + np.array([-4.0, 3.0]), q, 0.75 * q)
        self.assertAlmostEqual(r["gain"], 2.0)
        self.assertAlmostEqual(r["grid_ratio"], 0.25)
        self.assertAlmostEqual(r["relative"], np.sqrt(2))
        self.assertAlmostEqual(r["orthogonal"], 5.0)
        self.assertAlmostEqual(r["along"], 5.0)
        self.assertAlmostEqual(response(-q, q, q)["gain"], -1.0)
        self.assertEqual(response(q * 0, q, q)["relative"], 1.0)
        for sig in (q * 0, q * 1.0e-16):
            t = response(q, sig, sig)
            for key in ("relative", "orthogonal", "gain", "along", "grid_ratio"):
                self.assertIsNone(t[key])
            self.assertAlmostEqual(t["error"], 5.0)
        for sig in [q[:1], q * np.nan]:
            with self.assertRaises(ValueError):
                response(q, sig, q)

    def test_employ_target_weights(self):
        d = np.arange(18.0).reshape((3, 2, 3))
        w = np.sqrt(np.array([[0.2, 0.8], [0.5, 0.5]]) / 2)
        values = {("t", "model"): d, ("q", "model"): d**2}
        x = weighted(values, "model", "t", "q", slice(1, 3), 1, w)
        np.testing.assert_allclose(x / w, [[-42.0, -90.0], [-156.0, -240.0]])
        y = weighted(values, "model", "t", None, slice(1, 3), 1, w)
        np.testing.assert_allclose(y / w, [[7.0, 10.0], [13.0, 16.0]])

    def test_design(self):
        axes = list(comparisons())
        self.assertEqual(len(set(NAMES)), 18)
        self.assertEqual(len(axes), 25)
        self.assertEqual(len({(a, b) for _, a, b in axes}), 25)
        self.assertTrue(all(a in NAMES and b in NAMES and a != b for _, a, b in axes))
        for i, k in enumerate(("training", "pre", "method")):
            edges = [(a.split("-"), b.split("-")) for name, a, b in axes if name == k]
            self.assertEqual(len(edges), 4)
            for a, b in edges:
                self.assertNotEqual(a.pop(i), b.pop(i))
                self.assertEqual(a, b)
        cases = set(scenarios())
        self.assertEqual(len(cases), 21)
        self.assertIn(("current", "boundary"), cases)
        self.assertIn(("circular", "jprofile"), cases)
        self.assertNotIn(("control", "control"), cases)

    def test_must_match_file(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            f = p / "proof.csv"
            f.write_text("a")
            files = {f.name: sha(f)}
            self.assertEqual(checked(p, files, f.name), f)
            with self.assertRaises(ValueError):
                checked(p, {}, f.name)
            f.write_text("b")
            with self.assertRaises(ValueError):
                checked(p, files, f.name)
