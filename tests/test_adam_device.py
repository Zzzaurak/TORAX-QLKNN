"""No mixing of devices within a matched pair and no silent drop of an optimizer control."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from four.adam_device import LAST, SEEDS, labels, proof, source, validate


class DisplacementOrder(unittest.TestCase):
    def test_matched_history_does_not_require_identical_solver_paths(self):
        import numpy as np

        from four.startup_replica import run_pair

        step = {
            "power": 18,
            "update": 1,
            "start": 20,
            "steps": [{"accepted": 1}, {"accepted": 1}],
            "loss": [0.1],
        }
        a = (None, {"x": np.array([0.5])}, [step])
        b = [None, {"x": np.array([0.25])}, [{**step, "steps": [{"accepted": 2}, {"accepted": 1}]}]]
        change = run_pair(a, b)
        self.assertEqual(change["parameter_gap"], 0.25)
        self.assertEqual(change["steps_changed"], 1)
        b[2][0]["power"] = 20
        with self.assertRaises(ValueError):
            run_pair(a, b)

    def test_device_is_the_only_difference(self):
        a = {"steps": 120, "env": {"backend": "gpu", "device": "a", "x64": True, "version": "v"}}
        b = {"steps": 120, "env": {"backend": "cpu", "device": "b", "x64": True, "version": "v"}}
        validate(a, b)
        for wrong in [
            dict(b, steps=100),
            dict(b, env=dict(b["env"], version="w")),
            dict(b, env=dict(b["env"], x64=False)),
            a,
        ]:
            with self.assertRaises(ValueError):
                validate(a, wrong)

    def test_one_complete_order_selected_only_with_a_receipt(self):
        self.assertEqual(len(labels([LAST])), 12)
        self.assertEqual(len(set(labels(SEEDS))), 60)
        with TemporaryDirectory() as d:
            base = Path(d)
            self.assertIsNone(proof(base))
            self.assertEqual(source(base, LAST), base / "post_adam")
            alt = base / "adam_cpu"
            alt.mkdir()
            (alt / "receipt.json").write_text("{}")
            self.assertEqual(source(base, LAST), alt / "post_adam")
            for seed in SEEDS[:-1]:
                self.assertEqual(source(base, seed), base / "post_adam")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                proof(base)
            with self.assertRaisesRegex(ValueError, "Unknown"):
                source(base, 123)


if __name__ == "__main__":
    unittest.main()
