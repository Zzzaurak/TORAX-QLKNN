"""Independent numerical checks for signed heat responses, meshes, and forecast work."""

import unittest

import numpy as np

from four import audit_response as audit
from four import conditional, response_scores
from multistep.metrics import UNITS


def string_row(row):
    return {k: "" if v is None else str(v) for k, v in row.items()}


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        self.w = np.zeros(25)
        self.w[6:22] = np.arange(1, 17) / 136
        self.base = np.full((25, 3), 2.0)

    def test_interior_mesh_excursion(self):
        x = np.broadcast_to(self.base, (129, 25, 3)).copy()
        y = np.broadcast_to(self.base, (257, 25, 3))
        x[20, 4, 2] *= 1.25
        vol = np.arange(1.0, 26.0)
        row = string_row(
            conditional.refinement(
                {"t": np.linspace(22, 24, 129), "y": x * UNITS},
                {"t": np.linspace(22, 24, 257), "y": y * UNITS},
                {"weight": self.w, "volume": vol[None, :]},
            )
        )
        self.assertEqual(float(row["at_end"]), 0)
        self.assertGreater(float(row["peak"]), 0.01)
        self.assertFalse(audit.compare_grids(row, {4: x, 8: y}, vol, self.w))
        with self.assertRaises(ValueError):
            audit.compare_grids({**row, "passed": "True"}, {4: x, 8: y}, vol, self.w)

    def test_path(self):
        x = np.stack([self.base, self.base])
        records = np.array([[22, 23, 1, 5, 1, 0], [23, 24, 1, 3, 1, 0]], float)
        np.testing.assert_array_equal(audit.neural(records, x, 1, self.base), [2, 8])
        invalid = records.copy()
        invalid[0, 3] = 1.5
        with self.assertRaises(ValueError):
            audit.neural(invalid, x, 1, self.base)
        with self.assertRaises(AssertionError):
            audit.neural(records, x, 0.5, self.base)

    def test_pair_and_zero_signal(self):
        pattern = np.linspace(0.05, 0.3, 25)[:, None]
        ref = {
            lv: {"up": self.base, "down": self.base - pattern * [0.1, 0.4, 0] * lv / 8}
            for lv in audit.LEVELS
        }
        model = {"up": self.base + 0.04, "down": self.base + pattern}
        z = {
            k: {"y": v[None] * UNITS, "records": np.array([[22, 24, 2, 3, 1, 0]])}
            for k, v in model.items()
        }
        actual = response_scores.compare(
            "current",
            {lv: {s: v * UNITS for s, v in r.items()} for lv, r in ref.items()},
            z,
            "avgA",
            1,
            self.w,
            True,
        )
        rows = {(q["level"], q["field"]): string_row(q) for q in actual}
        refs = {lv: list(r.values()) for lv, r in ref.items()}
        audit.check_rows(rows, list(model.values()), refs, [2, 6], self.w, True)
        self.assertEqual(rows[8, "ne"]["response_over_signal"], "")
        self.assertLess(float(rows[4, "te"]["gain"]), 0)
        rows[4, "te"]["gain"] = "1.0"
        with self.assertRaises(AssertionError):
            audit.check_rows(rows, list(model.values()), refs, [2, 6], self.w, True)

    def test_incomplete_not_imputed(self):
        ref = {lv: {"up": self.base, "down": self.base - 0.1} for lv in audit.LEVELS}
        actual = response_scores.compare(
            "control",
            {lv: {s: v * UNITS for s, v in r.items()} for lv, r in ref.items()},
            {"up": None, "down": None},
            "avgD",
            1,
            self.w,
            False,
        )
        rows = {(q["level"], q["field"]): string_row(q) for q in actual}
        refs = {lv: list(r.values()) for lv, r in ref.items()}
        audit.check_rows(rows, None, refs, [0, 0], self.w, False)
        rows[8, "te"]["response"] = "0"
        with self.assertRaises(ValueError):
            audit.check_rows(rows, None, refs, [0, 0], self.w, False)
