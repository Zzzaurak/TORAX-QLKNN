"""Order pairs and model sets stay identical through the aggregate evaluation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four.design import SEEDS
from four.fit_design import CELLS, label
from four.fit_export import KEYS, members
from four.fit_forecast import CASES, LIMITS, arguments
from multistep.files import save_arrays, sha


class Evaluation(unittest.TestCase):
    def test_roles(self):
        bank = {label(c, s): s for c in CELLS for s in SEEDS}
        mean = dict.fromkeys(KEYS, 0)
        self.assertEqual(LIMITS, {"twice": {"start": 1 / 64, "cap": 1.0}})
        self.assertEqual(len(CASES), 14)
        self.assertEqual(len(KEYS), 8)
        for key in CASES:
            models = arguments(key, bank, mean)
            self.assertEqual(len(models), 48 if key.isdecimal() else 8)
            self.assertTrue(set(mean) <= set(models))
        with self.assertRaises(ValueError):
            arguments("20", bank, mean)

    def test_member_binding(self):
        with TemporaryDirectory() as src:
            cell = CELLS[0]
            lookup = {}
            expected = []
            for i, s in enumerate(SEEDS):
                fp = Path(src) / (str(s) + ".npz")
                save_arrays(fp, x=np.full(8, float(i)))
                expected.append(sha(fp))
                lookup[label(cell, s)] = (
                    fp.parent,
                    {"file": fp.name, "sha256": expected[-1]},
                )
            result, hashes = members(lookup, cell)
            self.assertEqual(hashes, expected)
            np.testing.assert_array_equal(result["x"], np.full(8, 2.0))
            save_arrays(fp, x=np.full(8, -1.0))
            with self.assertRaises(ValueError):
                members(lookup, cell)
