"""Check the six unseen combinations without a plasma solver."""

import unittest
from copy import deepcopy

import numpy as np

from four import reference, scenario
from four.boundary import alternate
from four.heat_location import (
    BACKGROUNDS,
    CORES,
    combined,
    configured,
    contract,
    limits,
    physical,
    settings,
)
from multistep.files import REF, read


class Combinations(unittest.TestCase):
    def test_displacement_only(self):
        config = read(REF / "20MW/configuration.json")
        original = deepcopy(config)
        self.assertEqual(len(set(BACKGROUNDS)), 6)
        for case in BACKGROUNDS:
            prior = (alternate if case == "boundary" else settings)(config, case)
            value = combined(config, case)
            late = combined(config, case, True)
            self.assertEqual(physical(late), physical(value))
            self.assertEqual(late["solver"]["chi_pereverzev"], 10.0)
            self.assertEqual(late["solver"]["D_pereverzev"], 5.0)
            self.assertEqual(value["sources"]["generic_heat"]["gaussian_location"], 0.32)
            prior["sources"]["generic_heat"]["gaussian_location"] = 0.32
            self.assertEqual(prior, value)
        self.assertEqual(original, config)
        with self.assertRaises(ValueError):
            combined(config, "location")

    def test_reference_design(self):
        first, second = limits(1), limits(2)
        np.testing.assert_allclose(first[0], second[0][::2], atol=1e-13)
        self.assertEqual(first[1] * 2, second[1])
        for level in CORES:
            info = contract("wave", level, "exe", "env")
            self.assertEqual(info["ranks"], 6 * level)
            self.assertEqual(info["steps"], 231 * level)
            self.assertEqual(info["grid"][info["index"]], 2.0)
            self.assertEqual(info["grid"][-1], 4.0)

    def test_isolated_setup(self):
        for module in (scenario, reference):
            original = module.settings
            with self.assertRaises(RuntimeError), configured(module):
                self.assertIsNot(module.settings, original)
                raise RuntimeError
            self.assertIs(original, module.settings)
