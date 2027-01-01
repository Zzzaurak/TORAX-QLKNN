"""The training order is the paired unit of the two additional transfer evaluations."""

import unittest
from itertools import product

from four.transfer_steps import COUNTS, METRICS, NAMES, POWERS, SEEDS, group


def records():
    return {
        (k, n, s, p): dict.fromkeys(METRICS, float(p + n / 128 + SEEDS.index(s) + NAMES.index(k)))
        for k, n, s, p in product(NAMES, COUNTS.values(), SEEDS, POWERS)
    }


class TransferSteps(unittest.TestCase):
    def test_compare(self):
        groups, pairs = group(records())
        self.assertEqual(len(groups), 60)
        self.assertEqual(len(pairs), 5 * 2 * 8 * len(METRICS))
        item = next(
            r
            for r in groups
            if r["power"] == "test" and r["model"] == NAMES[0] and r["steps"] == 64
        )
        self.assertAlmostEqual(item["te_keV"], 61 / 3 + 2.5)
        self.assertEqual(item["completed"], 15)
        self.assertTrue(
            all(r["complete"] and r["difference"] > 0 and r["wins"] == 0 for r in pairs)
        )

    def test_incomplete(self):
        z = records()
        k = ("MixOld", 128, SEEDS[1], 17)
        z[k] = None
        cells, pairs = group(z)
        skipped = [r for r in cells if r["completed"] != r["attempted"]]
        self.assertEqual(len(skipped), 2)
        self.assertTrue(all("te_keV" not in r for r in skipped))
        for r in pairs:
            bad = (
                "MixOld" in (r["candidate"], r["control"])
                and r["steps"] == 128
                and r["power"] in (17, "test")
            )
            self.assertEqual(not r["complete"], bad)
        del z[k]
        with self.assertRaises(ValueError):
            group(z)


if __name__ == "__main__":
    unittest.main()
