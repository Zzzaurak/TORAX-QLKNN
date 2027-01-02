"""Tests for task coverage, source guards and the original power snapshot controls."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four import audit_dispatch as audit
from four import audit_snapshots as snapshot
from four import dispatch_build as build
from four import dispatch_probe as probe
from four import dispatch_snapshots as source


def scan():
    fields = {k: np.ones(v) for k, v in audit.SHAPES.items()}
    fields["k"] = np.arange(1, 17) / 10
    fields["counts"] = np.array([1, 6, 6, *([1] * 272)], dtype=np.int64)
    return fields


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = (
            build.ROOT / "coursework/vendor/QuaLiKiz/src" / build.MODULE
        ).read_text()

    def test_isolated_patch(self):
        for mode in ("trace", "checked"):
            new = build.instrument(self.src, mode)
            self.assertEqual(new.count("tq_enter(NoTask)=tq_enter(NoTask)+1"), 3)
            self.assertEqual(new.count("CALL MPI_ALLREDUCE(tq_enter"), 1)
            self.assertIn("Complete0=.FALSE.", new)
            self.assertLess(
                new.index("Complete0=.FALSE."),
                new.index("    !Initialize for all procs"),
            )
            self.assertEqual(
                new.split("  SUBROUTINE DistriTask(")[0],
                self.src.split("  SUBROUTINE DistriTask(")[0],
            )
            self.assertEqual(
                new.split("  END SUBROUTINE DistriTask")[1],
                self.src.split("  END SUBROUTINE DistriTask")[1],
            )
            self.assertEqual(
                "CALL MPI_ABORT(MPI_COMM_WORLD,72,ierr)" in new, mode == "checked"
            )
            self.assertEqual("QLK_TRACE_DELAY" in new, mode == "trace")

    def test_different_solve_entry_rejected(self):
        with self.assertRaises(ValueError):
            build.instrument(
                self.src.replace("CALL calc(iradcoord, iwavenum)", "CALL calc(i,j)"),
                "trace",
            )
        with self.assertRaises(ValueError):
            build.instrument(self.src, "unverified")

    def test_observed(self):
        x = scan()["counts"]
        line = "QLK_COVERAGE 272 1 6 6 1 0" + " 1" * 272
        np.testing.assert_array_equal(
            probe.parse(["with unrelated output", line], "reset"), x
        )
        self.assertIsNone(probe.parse(["ordinary run"], "stock"))
        self.assertIsNone(probe.parse([], "checked"))
        for group, lines in [
            ("reset", [line, line]),
            ("reset", [line[:-2]]),
            ("late", [line]),
            ("stock", [line]),
            ("static", []),
        ]:
            with self.assertRaises(ValueError):
                probe.parse(lines, group)

    def test_unseen_with_zero_output(self):
        x, y = scan(), scan()
        y["counts"][2] = 7
        y["counts"][8] = 0
        x["gam"][:, 5, 0] = x["ome"][:, 5, 0] = 0
        y["gam"][:, 5, 0] = y["ome"][:, 5, 0] = 0
        self.assertEqual(audit.inspect(y)["missing"], 1)
        self.assertEqual(audit.compare(x, y)["exact"], 51)
        (row,) = audit.detail(x, y)
        self.assertTrue(
            row["zero_before"] and row["zero_after"] and row["allocated_first"]
        )
        self.assertEqual((row["task"], row["face"], row["wave"]), (6, 12, 1))

    def test_last_task_and_duplicates(self):
        x, y = scan(), scan()
        y["counts"][-1] = 0
        y["counts"][3] = 3
        x["ome"][0, -1, -1] = 4
        result = audit.inspect(y)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["duplicates"], 2)
        a, b = audit.detail(x, y)
        self.assertEqual(a["task"], 1)
        self.assertEqual(
            (b["task"], b["face"], b["wave"], b["root_gap"]), (272, 23, 16, 3.0)
        )
        self.assertEqual(audit.compare(x, y)["root_changes"], 1)

    def test_counts_without_trace(self):
        values = scan()
        del values["counts"]
        self.assertEqual(audit.inspect(values, False)["missing"], "")
        with self.assertRaises(ValueError):
            audit.inspect(values)
        values = scan()
        values["counts"][7] = -1
        with self.assertRaises(ValueError):
            audit.inspect(values)

    def test_table_edit(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "output.csv"
            records = [{"case": "x", "err": 0.002}]
            audit.verify_table(path, records, True)
            path.write_text("case,err\nx,0.003\n")
            with self.assertRaises(ValueError):
                audit.verify_table(path, records, True)

    def test_original_threshold(self):
        target = np.zeros((3, 17))
        target[:, 0] = 1.0
        y = target.copy()
        y[2, 3] = 1.0e-4
        self.assertFalse(snapshot.discrepancy(y, target)["flagged"])
        y[2, 3] *= 1.01
        self.assertTrue(snapshot.discrepancy(y, target)["flagged"])
        self.assertEqual(snapshot.discrepancy(y, target)["changed_faces"], "10")
        y[2, 3] = 9.0e-10
        self.assertTrue(snapshot.discrepancy(y, target)["close"])
        self.assertFalse(snapshot.discrepancy(y, target)["exact"])

    def test_union_no_duplicates(self):
        z = {k: np.ones((41, 3, 17)) for k in ("portable", "target", "flux")}
        z["exception"] = np.zeros(41, dtype=bool)
        z["exception"][0] = True
        z["portable"][3, 1, 2] = 1.001
        z["flux"][[3, 40], 2, 5] = 0.7
        self.assertEqual(source.picked(z), (0, 6, 80))
        z["flux"][21, 1, 3] = 1.000001
        self.assertEqual(source.picked(z), (0, 6, 80))
