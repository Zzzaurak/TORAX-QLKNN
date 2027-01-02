"""Whole channels are exchanged after modal reconstruction."""

import unittest
from itertools import product

import numpy as np

from four import neural_channels as c
from four.integrators import State, controller


class Routing(unittest.TestCase):
    def test_all_masks(self):
        # Inputs stand in for reconstructed modes, including distinct values
        # for two networks even at the same feature vector.
        keys = c.OUTPUTS
        a = {k: np.array([i + 1.0]) for i, k in enumerate(keys)}
        b = {k: np.array([100.0 - i]) for i, k in enumerate(keys)}

        def transport(m):
            return np.array(
                [
                    m["qi_itg"] + m["qi_tem"],
                    m["qe_tem"] + m["qe_itg"] + m["qe_etg"] / 3,
                    m["pfe_tem"] + m["pfe_itg"],
                ]
            )

        for code in c.MASKS:
            result = c.combine(a, b, code)
            np.testing.assert_array_equal(
                transport(result),
                np.stack([transport([a, b][int(i)])[j] for j, i in enumerate(code)]),
            )
            for i, group in enumerate(c.CHANNELS):
                for k in group:
                    self.assertIs(result[k], [a, b][int(code[i])][k])
        with self.assertRaises(ValueError):
            c.combine(a, b, "00")
        del b["pfe_itg"]
        with self.assertRaises(ValueError):
            c.combine(a, b, "010")

    def test_counts(self):
        self.assertEqual(len(list(product(c.PAIRS, c.MASKS, c.SCHEDULES, c.native.POWERS))), 384)

    def test_accepted_steps(self):
        def advance(s, h):
            return State(None, s.t + h, s.profiles + 1.0, 1, 1)

        start = State(None, 0.0, np.ones((25, 3)))
        for spec, n in zip(c.SCHEDULES.values(), (55, 440), strict=True):
            z = controller(start, advance, spec, np.ones(25) / 25, np.ones(3))
            self.assertEqual(c.check(z, spec)["calls"], n)
            z["calls"][0, 2] *= 0.5
            with self.assertRaises(AssertionError):
                c.check(z, spec)
