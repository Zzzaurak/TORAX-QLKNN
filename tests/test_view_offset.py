"""Viewer compares like quantities and keeps rejected estimates out of the mean."""

import tempfile
import unittest
from pathlib import Path

from four.audit_offsets import required
from four.view_native import FILES
from four.view_offset import FIELDS, NUMBERS, check_sources, pack
from multistep.files import sha


def example(count):
    native = {"cases": {}, "powers": {n: [[1.0, 9.0, 2.0, 3.0]] * 12 for n in NUMBERS}}
    rows = []
    for c, k, q, j, n in sorted(required(count)):
        y = 1.0 if q == "raw" else 0.01 * int(c) if c.isdigit() else 0.04
        vals = dict(zip(FIELDS, [y, 2.0, 3.0, 0.42], strict=True))
        row = {
            "case": float(c) if c.isdigit() else c,
            "model": k,
            "method": q,
            "level": j,
            "end": n,
            "positive": True,
            **vals,
        }
        if c not in NUMBERS:
            row.update(peak=0.001 if n == 4 else 0.2, passed=n == 4)
            native["cases"][f"{c}/{j}/{n}"] = {
                "peak": row["peak"],
                "passed": row["passed"],
                "values": [[1.0, 9.0, 2.0, 3.0]] * 12,
            }
        rows.append(row)
    return native, rows


class OffsetView(unittest.TestCase):
    def test_transfer_proof_is_separate_from_four_power_receipts(self):
        power = {stem: key for key, stem in FILES.items()}
        check_sources({"native": power}, power, None)
        with tempfile.TemporaryDirectory() as folder:
            profiles = Path(folder)
            proof = profiles / "proof.json"
            proof.write_text('{"end":18}')
            sources = {"native": power, "transfer": sha(proof)}
            receipts = {**power, "physical": sha(proof)}
            check_sources(sources, receipts, profiles)
            self.assertNotIn("physical", power)
            for wrong in (power, {**receipts, "physical": "other"}, {**receipts, "primary": ""}):
                with self.assertRaisesRegex(ValueError, "Native paths"):
                    check_sources(sources, wrong, profiles)
            with self.assertRaisesRegex(ValueError, "transfer"):
                check_sources(sources, power, None)
            proof.write_text('{"end":80}')
            with self.assertRaisesRegex(ValueError, "transfer"):
                check_sources(sources, receipts, profiles)

    def test_join_and_unweighted_power_average(self):
        for count, total in ((160, 10), (320, 30), (480, 50)):
            n, r = example(count)
            q = pack(r, n)
            self.assertEqual(len(q), total)
            self.assertEqual(len(q["test/2/80"]), len(FILES))
            self.assertAlmostEqual(q["test/2/80"][2]["shrink"][0], 0.61 / 3)
            self.assertAlmostEqual(q["19/1/80"][1]["linear"][0], 0.19)
            if count > 160:
                self.assertEqual(q["control/2/4"][3]["offset20"], [0.04, 2.0, 3.0])

    def test_do_not_average_failed_scores(self):
        n, r = example(160)
        one = next(
            x
            for x in r
            if x["case"] == 17
            and x["level"] == 1
            and x["model"] == "avgA"
            and x["method"] == "residual"
        )
        one["positive"] = False
        result = pack(r, n)
        self.assertIsNone(result["test/1/80"][2]["residual"])
        self.assertIsNotNone(result["test/2/80"][2]["residual"])

    def test_reject_wrong_models_or_grid(self):
        n, r = example(480)
        with self.assertRaises(ValueError):
            pack(r[:-1], n)
        with self.assertRaises(ValueError):
            pack([r[1], *r[1:]], n)
        n["cases"]["boundary/1/4"]["passed"] = False
        with self.assertRaises(ValueError):
            pack(r, n)
        n, r = example(160)
        n["powers"]["23"][10] = [0.0, 2.0, 3.0, 4.0]
        with self.assertRaises(AssertionError):
            pack(r, n)
