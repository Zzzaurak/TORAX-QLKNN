"""No mixing of devices within a matched pair and no silent drop of an optimizer control."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from four.adam_device import LAST, SEEDS, labels, proof, source, validate


class DisplacementOrder(unittest.TestCase):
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
