"""Every research model is named by the frozen design, independent of test metrics."""

import unittest
from collections import Counter

from four.model_check import validate
from four.research_models import STAGES, layout


class FollowupModels(unittest.TestCase):
    def test_inventory_is_complete(self):
        all_models = set()
        for stage, n in zip(STAGES, [20, 30, 60], strict=True):
            items = list(layout(stage))
            self.assertEqual(len(items), n)
            self.assertEqual(sorted(Counter(r[3] for r in items).values()), [n // 5] * 5)
            for name, a, b, seed, warm, window, cap in items:
                self.assertNotIn(name, all_models)
                all_models.add(name)
                row = {
                    "family": stage,
                    "key": name,
                    "order": str(seed),
                    "sampler": a,
                    "method": b,
                    "rewarm": warm,
                    "windows": window,
                    "startup_s": str(cap),
                    "update": "120",
                }
                validate(row)
                for bad in (
                    {"key": "../" + name},
                    {"order": "0"},
                    {"startup_s": "1."},
                    {"update": "80"},
                ):
                    with self.assertRaises(ValueError):
                        validate({**row, **bad})
        self.assertEqual(len(all_models), 110)

    def test_invalid_family(self):
        with self.assertRaises(ValueError):
            list(layout("unrecorded"))


if __name__ == "__main__":
    unittest.main()
