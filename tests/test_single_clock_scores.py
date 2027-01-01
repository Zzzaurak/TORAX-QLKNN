"""Check that individual and paired trajectories are kept separate."""

import unittest
from itertools import product

from four.paired_clock_scores import CAPS, PAIRS
from four.single_clock import LATER, STARTS
from four.single_clock_scores import FIELDS, MODELS, POWERS, compare


def tables():
    powers = set(POWERS)
    independent = {
        (k, n, m, t): dict.fromkeys(FIELDS, float(n))
        for k, n, m, t in product(MODELS, STARTS, powers, LATER)
    }
    paired = {
        (pair, m, t, j): dict.fromkeys(
            FIELDS, float(PAIRS[pair][j][1]) if t == "free" else float(2 - j)
        )
        for pair, m, t, j in product(PAIRS, powers, ("free", *CAPS), (0, 1))
    }
    return independent, paired


class Scoring(unittest.TestCase):
    def test_direction(self):
        ind, pair = tables()
        vals = compare(ind, pair)
        self.assertEqual(len(vals["scores"]), 224)
        r = next(
            r
            for r in vals["joint"]
            if r["pair"] == "startup"
            and r["sample"] == "repeat"
            and r["cap"] == "one"
            and r["metric"] == "te_keV"
        )
        self.assertEqual(
            (r["device_gap"], r["delta"], r["matched_delta"], r["difference"]),
            (0.0, 64.0, -1.0, -65.0),
        )

    def test_failed_interval(self):
        ind, pair = tables()
        ind["NoneOld", 128, 17, "one"] = None
        z = compare(ind, pair)
        bad = [r for r in z["joint"] if not r["complete"]]
        self.assertEqual(len(bad), 2 * len(FIELDS))
        self.assertTrue(all("delta" not in r for r in bad))
        del ind["NoneOld", 128, 17, "one"]
        with self.assertRaises(ValueError):
            compare(ind, pair)
