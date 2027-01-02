"""Do not mix the anchor device, weights, protocol or clocks."""

import unittest

from four.apply_later import DOC, controls, sha


class Bind(unittest.TestCase):
    def test_caps(self):
        env = {"x64": True, "backend": "gpu"}
        proof = {"env": env, "protocol": sha(DOC), "models": {"OldOld": {"weight": "a"}}}
        for dt, name in ((2, "two"), (1, "one"), (0.5, "half"), (0.25, "quarter")):
            self.assertEqual(controls("a", env, proof, dt), ("OldOld", name))
        for args in [
            ("b", env, proof, 1),
            ("a", env, proof, 0.125),
            ("a", dict(env, backend="cpu"), proof, 0.25),
            ("a", env, {**proof, "protocol": "x"}, 1),
            ("a", env, {**proof, "models": {**proof["models"], "copy": {"weight": "a"}}}, 0.5),
        ]:
            with self.assertRaises(ValueError):
                controls(*args)
