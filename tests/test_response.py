"""Only the drive changes. Common bias and response error have distinct interpretations."""

import unittest
from types import SimpleNamespace

import numpy as np

from four.power_response import changed, check_drive, result
from four.response_scores import compare
from multistep.metrics import UNITS


def pair():
    base = np.full((25, 3), 2.0) * UNITS
    weight = np.zeros(25)
    weight[6:22] = 1 / 16
    return {"up": base * 1.2, "down": base * 0.8}, weight


class ResponseTest(unittest.TestCase):
    def test_schedule(self):
        cfg = {"sources": {"generic_heat": {"P_total": 20.0e6, "width": 0.13}}}
        for direction, target in (("up", 24.0), ("down", 16.0)):
            raw = changed(cfg, direction)["sources"]["generic_heat"]
            self.assertEqual(raw["width"], 0.13)
            self.assertEqual(
                raw["P_total"],
                {"0": 20e6, "22": 20e6, "24": target * 1.0e6, "80": target * 1.0e6},
            )

            def provider(t, end=target):
                heat = SimpleNamespace(P_total=np.interp(t, [22, 24], [20, end]) * 1e6)
                return SimpleNamespace(sources={"generic_heat": heat})

            data = check_drive(
                SimpleNamespace(runtime_params_provider=provider), direction
            )
            self.assertEqual(len(data), 8)
            self.assertEqual(data[4][1], (target + 20) * 0.5e6)
        self.assertEqual(cfg["sources"]["generic_heat"]["P_total"], 20.0e6)
        with self.assertRaises(ValueError):
            changed(cfg, "neutral")

    def test_bias(self):
        r, w = pair()
        b = {k: y + 0.1 * UNITS for k, y in r.items()}
        e = result(b, r, w)
        np.testing.assert_allclose(e["signal"], 0.8)
        np.testing.assert_allclose(e["gain"], 1.0)
        np.testing.assert_allclose(e["response"], 0.0, atol=1.0e-12)
        np.testing.assert_allclose(e["common"], 0.1)
        np.testing.assert_allclose(e["rms"], 0.1)

    def test_sign(self):
        r, w = pair()
        y = {"up": r["down"], "down": r["up"]}
        e = result(y, r, w)
        np.testing.assert_allclose(e["gain"], -1.0)
        np.testing.assert_allclose(e["rms"], 0.8)
        np.testing.assert_allclose(e["common"], 0.0, atol=1.0e-15)
        np.testing.assert_allclose(e["response"], 1.6)

    def test_failure(self):
        r, w = pair()
        z = compare(
            "control", {4: r, 8: r}, {"up": None, "down": None}, "avgD", 1.0, w, True
        )
        self.assertEqual(len(z), 6)
        self.assertTrue(all(not a["complete"] and "response" not in a for a in z))
