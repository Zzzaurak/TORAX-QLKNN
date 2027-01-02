import unittest

from four import review_extensions as r


class SelectTests(unittest.TestCase):
    def test_validation_first(self):
        rows = [
            {
                "sampler": s,
                "strategy": "mean",
                "val_score": v,
                "val_ne": n,
                "val_te": t,
                "te": h,
            }
            for s, v, n, t, h in [
                ("A", 0.1, 2, 2, 1),
                ("D", 0.05, 3, 0.5, 5),
                ("E", 0.08, 1, 1, 4),
            ]
        ]
        self.assertEqual(r.pick(rows, "guarded")["sampler"], "E")
        self.assertEqual(r.pick(rows, "te")["sampler"], "D")
        with self.assertRaises(ValueError):
            r.pick(rows[1:], "te")

    def test_missing_rows(self):
        with self.assertRaises(ValueError):
            r.report([[], [], [], [], [], [], []])
