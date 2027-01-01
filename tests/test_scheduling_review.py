"""Root exchange is immaterial but a new unstable branch must be reported."""

import unittest

import numpy as np

from four.replay_scheduling import paired_runs
from four.scheduling_review import evaluate, inspect, roots


def observation():
    out = {k: np.zeros(17) for k in ("ITG", "ETG", "TEM")}
    out["flux"] = np.zeros((3, 17))
    out["k"] = np.arange(1.0, 17.0)
    out["gam"] = np.zeros((2, 17, 16))
    out["ome"] = np.zeros((2, 17, 16))
    return out


class SchedulingReviewTest(unittest.TestCase):
    rho = np.arange(7, 24) * 0.04

    def test_frequency_stays_paired_with_corresponding_growth_rate(self):
        a = observation()
        a["gam"][:, 16, 3] = [0.2, 0.3]
        a["ome"][:, 16, 3] = [0.1, -0.8]
        b = {k: (v[::-1].copy() if k in ("gam", "ome") else v.copy()) for k, v in a.items()}
        np.testing.assert_array_equal(roots(a), roots(b))
        counts, faces, modes = inspect({}, a, b, self.rho)
        self.assertEqual((counts["mode_points"], faces, modes), (0, [], []))
        b["gam"][:, 16, 3] = a["gam"][:, 16, 3]
        b["flux"][1, 16] = 1.0
        b["TEM"][16] = 1.0
        counts, faces, modes = inspect({}, a, b, self.rho)
        self.assertEqual(
            (counts["mode_points"], counts["branch_fields"], counts["flux_fields"]), (1, 1, 1)
        )
        self.assertEqual((faces[0]["face"], modes[0]["column"], modes[0]["k"]), (23, 4, 4.0))
        self.assertAlmostEqual(modes[0]["rho"], 0.92)
        self.assertEqual((modes[0]["a_ome0"], modes[0]["b_ome0"]), (0.1, -0.8))

    def test_all_pairs_and_within_group_controls(self):
        a = observation()
        refs = {i: ({"rho": self.rho}, a["flux"], a["flux"]) for i in range(1, 7)}
        runs = {
            (mode, name, j): (i, observation())
            for mode, name, seq in paired_runs()
            for j, i in enumerate(seq, 1)
        }
        q = evaluate(refs, runs)
        self.assertEqual(
            [len(q[k]) for k in ("variations", "comparisons", "faces", "modes")], [12, 60, 0, 0]
        )
        runs["dynamic", "forward2", 5][1]["gam"][1, 16, 0] = 1.0
        q = evaluate(refs, runs)
        self.assertEqual(
            {(r["kind"], r["call"]) for r in q["modes"]}, {("within", 5), ("paired", 5)}
        )
        self.assertEqual(sum(r["mode_versions"] > 1 for r in q["variations"]), 1)
        self.assertTrue(all(r["same_server"] == r["n"] for r in q["variations"]))
