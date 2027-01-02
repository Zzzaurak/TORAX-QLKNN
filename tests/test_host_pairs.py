"""Fixed input and root pairing for cross-machine comparisons."""

import unittest
from copy import deepcopy

import numpy as np

from four.host_pairs import cross
from four.replay_scheduling import paired_runs


class HostPairTest(unittest.TestCase):
    def setUp(self):
        obs = {
            "k": np.linspace(0.05, 2.0, 16),
            "gam": np.zeros((2, 17, 16)),
            "ome": np.zeros((2, 17, 16)),
            "flux": np.ones((3, 17)),
            **{m: np.zeros(17) for m in ("ITG", "TEM", "ETG")},
        }
        self.refs = {
            i: ({"rho": np.arange(7, 24) * 0.04}, obs["flux"], obs["flux"])
            for i in range(1, 7)
        }
        self.a = {
            (mode, name, n): (i, deepcopy(obs))
            for mode, name, series in paired_runs()
            for n, i in enumerate(series, 1)
        }
        self.b = deepcopy(dict(reversed(list(self.a.items()))))
        self.key = ("static", "forward2", 3)

    def test_order_and_sign(self):
        item = self.b[self.key][1]
        item["flux"][1, 2] += 1
        item["ITG"][2] = 1
        item["gam"][1, 2, 4] = 1.25
        out = cross(self.refs, self.a, self.b)
        self.assertEqual(len(out["host_pairs"]), 48)
        (row,) = [r for r in out["host_pairs"] if r["flagged"]]
        self.assertEqual((row["mode"], row["sequence"], row["step"]), self.key)
        self.assertEqual(row["call"], 3)
        self.assertAlmostEqual(row["electron_rel"], 1 / np.sqrt(17))
        self.assertEqual(
            (row["branch_fields"], row["flux_fields"], row["mode_points"]), (1, 1, 1)
        )
        (face,) = out["host_faces"]
        self.assertEqual((face["face"], face["ITG"], face["electron"]), (9, 1.0, 1.0))
        (wave,) = out["host_modes"]
        self.assertEqual((wave["face"], wave["column"], wave["b_gam1"]), (9, 5, 1.25))

    def test_same_counts_different_trial(self):
        self.b["static", "extra", 1] = self.b.pop(self.key)
        with self.assertRaisesRegex(ValueError, "run keys"):
            cross(self.refs, self.a, self.b)

    def test_same_index_shift_in_both_is_invalid(self):
        for jobs in (self.a, self.b):
            jobs[self.key] = (4, jobs[self.key][1])
        with self.assertRaisesRegex(ValueError, "input indices"):
            cross(self.refs, self.a, self.b)
