import hashlib
import unittest

from four import audit_penalty as proof
from four import circular_fit as previous
from four import circular_penalty as fit


class Coverage(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(fit.MODELS, proof.MODELS)
        for window, n in [("full", 911), ("late", 129)]:
            for seed in proof.a.SEEDS:
                data = previous.indices(window + "_keep", seed).astype("<i4")
                self.assertEqual(
                    hashlib.sha256(data.tobytes()).hexdigest(),
                    proof.indices(seed, n * 17),
                )
        self.assertEqual(len(proof.REPEATS), 13)
        self.assertEqual(proof.REPEATS["full1_avg"], "full_keep_avg")
        self.assertEqual(proof.REPEATS["late1_3"], "late_keep3")

    def test_independent_constraints(self):
        base = {"p19": 1.0, "powers": 1.0, "tail": 1.0, "restart": 1.0, "signal": 0.5}
        a = {**base, "tail": 0.75, "restart": 0.75, "powers": 1.05}
        self.assertTrue(proof.decision(a, base)["all_ok"])
        self.assertFalse(proof.decision(a, base)["beats_hold"])
        for k, v in [
            ("p19", 1.051),
            ("powers", 1.051),
            ("tail", 0.751),
            ("restart", 0.751),
        ]:
            self.assertFalse(proof.decision({**a, k: v}, base)["all_ok"])
        self.assertFalse(proof.decision({**a, "restart": 0.5}, base)["beats_hold"])
