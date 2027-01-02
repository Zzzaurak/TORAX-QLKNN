import unittest

import numpy as np

from four import audit_ramp as score
from four import circular_penalty as fit
from four import circular_ramp as plan
from four import ramp_predict as driver
from four import response_nn


class TransferChallenge(unittest.TestCase):
    def test_design(self):
        self.assertEqual(score.MODELS, fit.MODELS)
        self.assertEqual(score.CASES, plan.CASES)
        original = response_nn.context
        with driver.experiment():
            self.assertIs(response_nn.context, plan.context)
            self.assertEqual(response_nn.DOC, plan.DOC)
        self.assertIs(response_nn.context, original)

    def test_pair(self):
        start = np.ones((25, 3)) * 3
        w = np.ones(25) / 25
        ref = {4: [start + 1, start - 1], 8: [start + 1, start - 1]}
        a, b = score.MODELS[0], score.CANDIDATE
        rows = []
        for case in score.CASES:
            for cap in score.CAPS:
                for label, model in [(a, [start, start]), (b, [start + 1, start - 1])]:
                    rows.extend(
                        score.pair_scores(case, label, cap, model, ref, start, w, True)
                    )
        (primary,) = [r for r in score.contrasts(rows) if r["primary"]]
        self.assertTrue(primary["simultaneous"])
        self.assertEqual(primary["candidate_rms"], 0.0)
        self.assertAlmostEqual(primary["base_response"], 2.0)
        self.assertAlmostEqual(primary["candidate_gain"], 1.0)
        rows[0]["hold"] = 2.0
        for r in rows:
            r["mesh_ratio"] = 1.0
        self.assertFalse(any(r["simultaneous"] for r in score.contrasts(rows)))
        bad = score.pair_scores("circular", a, 1.0, [start], ref, start, w, True)
        self.assertTrue(all(not r["complete"] and r["response"] is None for r in bad))

    def test_control(self):
        t = np.arange(22.0, 25.0)
        r = np.column_stack([t[:-1], t[1:], np.ones((2, 3)), np.zeros(2)])
        y = np.ones((2, 25, 3))
        self.assertEqual(score.work(y, r, 1.0).tolist(), [2, 2])
        other = r.copy()
        other[0, 3] += 1
        check = score.check_previous(y, r, y, other)
        self.assertTrue(check["same_grid"])
        self.assertFalse(check["same_counters"])
        with self.assertRaises((ValueError, AssertionError)):
            score.work(y, r, 0.125)
