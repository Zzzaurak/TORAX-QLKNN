import unittest

import numpy as np

from four import audit_circular as audit
from four import geometry_fit as baseline


class TemporalAudit(unittest.TestCase):
    def test_paired(self):
        for n in audit.SIZES.values():
            actual = {str(seed): audit.order(seed, n * 17) for seed in audit.a.SEEDS}
            self.assertEqual(actual, baseline.schedules(302209, n * 17))
        self.assertEqual(len(audit.MODELS), 37)
        self.assertEqual(len(set(audit.REPEATS.values())), 7)
        self.assertEqual(len(audit.LEVELS), 7)

    def test_circular_free(self):
        t = np.r_[np.arange(0.0, 2.0, 1 / 64), np.arange(2.0, 81.0, 1.0)]
        c = np.column_stack([t[:-1], t[1:], np.diff(t), np.ones((len(t) - 1, 2))])
        self.assertEqual(audit.timing("free", c), 41)
        c[-1, 1] = 79.9
        with self.assertRaises(ValueError):
            audit.timing("free", c)

    def test_receipts_use_model_keys(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from four import circular_report as report
        from multistep.files import save_arrays, seal, sha

        with TemporaryDirectory() as temp:
            base = Path(temp)
            folder = base / "predict/p17"
            folder.mkdir(parents=True)
            cfg = {"env": {"backend": "cpu"}}
            seal(folder / "setup.json", cfg)
            sig = sha(folder / "setup.json")
            blob = folder / "initial.npz"
            save_arrays(
                blob,
                initial=np.ones((25, 3)),
                calls=np.zeros((0, 5)),
                y=np.zeros((0, 25, 3)),
            )
            entry = folder / "initial.json"
            seal(
                entry,
                {
                    "setup": sig,
                    "label": "initial",
                    "steps": 0,
                    "complete": False,
                    "data": sha(blob),
                },
            )
            seal(
                folder / "done.json", {"setup": sig, "trials": {"initial": sha(entry)}}
            )
            meta = {"predictions": {"p17": {"initial": "a"}}}
            with (
                patch.object(report.windows, "CASES", ("p17",)),
                patch.object(report.fit, "MODELS", ("initial",)),
                patch.object(report.pred, "signature", return_value=cfg),
            ):
                trial = report.forecasts(base, base, {}, meta)
                self.assertFalse(trial["p17"]["models"]["initial"]["complete"])
                blob.write_bytes(b"not an array")
                with self.assertRaisesRegex(ValueError, "Changed block"):
                    report.forecasts(base, base, {}, meta)
