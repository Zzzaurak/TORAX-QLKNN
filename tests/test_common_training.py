"""Actual time sharing must start at zero and leave independent trials unchanged."""

import unittest

import numpy as np

from four import common_training as joint


class Pair:
    def __init__(self, retreat=True):
        self.retreat = retreat
        self.now = [0.0, 0.0]
        self.target = [None, None]

    def __call__(self, op, values):
        result = []
        for i, x in enumerate(values):
            if x is None:
                result.append(None)
            elif op == "reset":
                self.now[i] = 0.0
                result.append((0.0, np.ones((25, 3))))
            elif op == "try":
                t = self.now[i]
                if self.retreat and i == 1 and t in (0.0, 2.0):
                    x = min(0.0625, x)
                self.target[i] = t + x
                result.append((t + x, 2, 1, np.full((25, 3), 1 + (t + x) * (i + 1))))
            else:
                assert op == "accept"
                self.now[i] = self.target[i]
                result.append(self.now[i])
        return result


class ClockTests(unittest.TestCase):
    def test_shared_includes_startup(self):
        s = joint.SCHEMES["regular"]
        e = Pair()
        a, b = [joint.solve(e, 19, s, k) for k in joint.MODES]
        joint.verify(a, s, "free")
        joint.verify(b, s, "shared")
        self.assertEqual(joint.prefix(a, b), 0)
        self.assertEqual(b[0]["internal_t"][1], 0.0625)
        self.assertEqual(a[0]["internal_t"][1], 0.125)
        self.assertEqual(joint.work(b[1])["rejected"], 2)
        b[0]["attempts"][0, 6] = 1
        with self.assertRaises((AssertionError, ValueError)):
            joint.verify(b, s, "shared")

    def test_no_retreat(self):
        for s, count in zip(joint.SCHEMES.values(), [55, 440], strict=True):
            a, b = [joint.solve(Pair(False), 21, s, k) for k in joint.MODES]
            joint.verify(a, s, "free")
            joint.verify(b, s, "shared")
            self.assertEqual(joint.prefix(a, b), count)
            b[1]["internal_state"][-1, 6, 1] += 1.0
            with self.assertRaises(AssertionError):
                joint.prefix(a, b)
