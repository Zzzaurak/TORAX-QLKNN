"""Score reductions are paired over the same reference, orders, and powers."""

import unittest

import numpy as np

from four import audit_sampled as sampled


class Sampled(unittest.TestCase):
    def test_volume_and_first_frame(self):
        a = np.ones((41, 16, 3))
        b = a.copy()
        b[0] = 50.0
        b[10, 2, 1] = 3.0
        w = np.ones((41, 16)) / 16
        gap = sampled.profile_gap(a, b, w)
        self.assertEqual((gap["peak_te"], gap["peak_time"]), (0.5, 20))
        self.assertAlmostEqual(gap["te"], 0.5 / np.sqrt(40.0))
        w[12] *= 0.99
        with self.assertRaises(AssertionError):
            sampled.scores(b - a, w)

    def test_all_models_are_fixed(self):
        rows = []
        for mw in sampled.POWERS:
            values = {"group": "average", "order": -1, "mw": mw}
            for i, name in enumerate(sampled.MODELS):
                for index, mode in enumerate(sampled.LATER):
                    s = 5 * i + index
                    rows.append(
                        {
                            **values,
                            "name": name,
                            "setting": mode,
                            "published_te": s,
                            "archive_te": s,
                            "independent_te": s,
                            "delta_te": 0,
                        }
                    )
            for method in ("a", "d"):
                for scheme in ("regular", "compact"):
                    for o in range(5):
                        old = int(method == "a")
                        rows.append(
                            {
                                "group": "primary",
                                "mw": mw,
                                "order": o,
                                "name": method,
                                "setting": scheme,
                                "archive_te": old,
                                "published_te": old,
                                "independent_te": 1 - old,
                                "delta_te": 1 - 2 * old,
                            }
                        )
        table = sampled.combined(rows)
        self.assertEqual(
            sum(x["rank_archive"] != x["rank_independent"] for x in table), 4
        )
        self.assertEqual(max(r["rank_archive"] for r in table), 28)
        rows.pop()
        with self.assertRaises(ValueError):
            sampled.combined(rows)
