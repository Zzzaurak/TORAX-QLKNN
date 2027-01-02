"""Check the small public aggregates and 19 MW selection without training."""

import io
import unittest
from contextlib import redirect_stdout

from four import review


class Summaries(unittest.TestCase):
    def setUp(self):
        self.tables = {k: review.read(review.BASE / (k + ".csv")) for k in review.TABLES}

    def test_numbers(self):
        with redirect_stdout(io.StringIO()) as stream:
            picked, n, start, end, share, both, short, best, post, cal = review.evaluate(
                self.tables
            )
        self.assertEqual(picked, ("D", "pcgrad", 120))
        self.assertEqual((n, both, short), (5, 35, 0))
        self.assertAlmostEqual(start, 0.059206, 6)
        self.assertAlmostEqual(end, 0.056582, 6)
        self.assertAlmostEqual(share, 0.9742, 4)
        self.assertEqual(
            (best["model"], best["steps"], best["cap"]), ("OldOld", "128", "quarter")
        )
        self.assertEqual((post["model"], cal["model"]), ("MixOld", "avgA"))
        for phrase in ("4.43%", "0.044257", "0.034404", "24.97%", "1.44%", "0/28"):
            self.assertIn(phrase, stream.getvalue())

    def test_duplicate(self):
        self.tables["sensitivity"][0] = self.tables["sensitivity"][1]
        with self.assertRaises(ValueError):
            review.evaluate(self.tables)

    def test_contamination(self):
        x = self.tables["validation"]
        x[0]["power"] = "21"
        with self.assertRaises(ValueError):
            review.choose(x)

    def test_gradient_totals(self):
        for k in ("full_en_neg", "post_en_neg", "te_adam_opposed"):
            for row in self.tables["training"]:
                self.assertLessEqual(int(row[k]), 600)
                self.assertGreaterEqual(int(row[k]), 0)
        for r in self.tables["calibration"]:
            self.assertAlmostEqual(
                float(r["te"]), sum(float(r[f"te_{m}"]) for m in review.TEST) / 3, 11
            )

    def test_small_files(self):
        root = review.BASE.parent.parent
        for page in (review.BASE / "README.md", root / ".github/README.md"):
            import re

            for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
                if "://" not in link:
                    self.assertTrue((page.parent / link).is_file(), link)
        for name, rows in self.tables.items():
            self.assertEqual(review.encode(rows), (review.BASE / (name + ".csv")).read_text())
