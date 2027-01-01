"""Viewer state must keep correction, averaging, mesh and profile roles distinct."""

import unittest

from four import audit_fit, view_fit


def rows():
    results = []
    for case, kind, name, level, end in audit_fit.expected(True):
        v = {"native": 10, "member": 20, "mean": 30}[kind] + (
            0 if case in audit_fit.SCENARIOS else int(case)
        )
        a = {k: str(float(v)) for k in view_fit.METRICS}
        results.append(
            {
                "case": case,
                "kind": kind,
                "model": name,
                "level": str(level),
                "end": str(end),
                "mesh_peak": "0.002" if end == 4 else "0.02",
                "mesh_pass": str(end == 4),
                "complete": "True",
                **a,
            }
        )
    return results


class FitView(unittest.TestCase):
    def test_counts(self):
        d = view_fit.forecasts(rows(), True)
        self.assertEqual(len(d["values"]), 50)
        self.assertEqual(len(d["orders"]), 5)
        t = d["values"]["test/2/80"][3]
        self.assertAlmostEqual(t["native"][0], 10 + 61 / 3)
        self.assertAlmostEqual(t["individual"][0], 20 + 61 / 3)
        self.assertAlmostEqual(t["mean"][0], 30 + 61 / 3)
        self.assertEqual(set(d["values"]["current/1/4"][0]), {"mean"})
        self.assertEqual(d["peaks"]["control/4"], 0.002)

    def test_failure(self):
        a = rows()
        bad = next(
            r
            for r in a
            if r["case"] == "17" and r["kind"] == "member" and r["level"] == "1"
        )
        bad["complete"] = "False"
        t = view_fit.forecasts(a, True)["values"]
        self.assertIsNone(t["test/1/80"][0]["individual"])
        self.assertIsNotNone(t["test/2/80"][0]["individual"])
        self.assertIsNotNone(t["test/1/80"][0]["native"])
        with self.assertRaises(ValueError):
            view_fit.forecasts(a + [a[0]], True)
        with self.assertRaises(ValueError):
            view_fit.forecasts(a[1:], True)
