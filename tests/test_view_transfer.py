"""All transfer comparisons keep the complete sample and common settings."""

import unittest

from four import audit_calibration
from four.audit_transfer import expected
from four.view_native import NEW
from four.view_transfer import calibrations, cases


def cases_table(physical):
    native = {"cases": {}}
    rows = []
    for k, c, n, level, end in sorted(expected(physical)):
        peak = 0.02 if end == 80 else 0.005
        native["cases"][f"{c}/{level}/{end}"] = {"peak": peak, "passed": peak < 0.01}
        value = int(c) if c.isdigit() else 1
        rows.append(
            {
                "case": c,
                "model": k,
                "level": str(level),
                "steps": str(n),
                "end": str(end),
                "peak": str(peak),
                "passed": str(peak < 0.01),
                **dict.fromkeys(NEW, str(value)),
            }
        )
    return rows, native


class TransferViewTest(unittest.TestCase):
    def test_test_mean_and_missing_experiments(self):
        for full in (False, True):
            rows, native = cases_table(full)
            info = cases(rows, full, native)
            self.assertEqual(len(info), 45 if full else 5)
            self.assertEqual(len(info["test"]), 18)
            self.assertAlmostEqual(info["test"][7][0], (17 + 21 + 23) / 3)
            if full:
                key = "boundary/2/4"
                self.assertEqual([r is None for r in info[key]], [True, False, True] * 6)
                native["cases"][key]["peak"] = 0.0001
                with self.assertRaisesRegex(ValueError, "grids"):
                    cases(rows, full, native)

    def test_incomplete_or_repeated(self):
        rows, native = cases_table(False)
        for q in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                cases(q, False, native)

    def test_failed_correction_is_never_averaged(self):
        rows = []
        for case, k, tag, j, n in audit_calibration.expected(True):
            ok = (case, k, tag, j) != ("21", "MixOld", "shrink", 1)
            rows.append(
                {
                    "model": k,
                    "case": case,
                    "method": tag,
                    "level": j,
                    "end": n,
                    "positive": str(ok),
                    "ti": 1,
                    "te": 2,
                    "ne": 3,
                }
            )
        values = calibrations(rows)
        self.assertEqual(len(values), 50)
        self.assertIsNone(values["test/1/80"][4]["shrink"])
        self.assertEqual(values["test/2/80"][4]["shrink"], [2, 1, 3])
        self.assertEqual(set(values["jprofile/1/4"][4]), {"raw", "offset20"})
        with self.assertRaises(ValueError):
            calibrations(rows[:-1])
