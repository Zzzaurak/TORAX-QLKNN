"""The mixed pool and old-only control must each exhaust a permutation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four.design import INITIAL, SEEDS
from four.expansion import EPOCHS, UPDATES, paired_stream
from four.rewarm import planned, verify_pair
from multistep.files import ROOT, read, sha, write


class PairedSchedules(unittest.TestCase):
    def check_passes(self, indices, rows):
        for start in range(0, len(indices), rows):
            block = indices[start : start + rows]
            self.assertTrue(np.all((0 <= block) & (block < rows)))
            self.assertEqual(np.count_nonzero(np.bincount(block)), len(block))

    def test_misaligned_passes(self):
        rng = np.random.default_rng(335)
        for rows in (1, 3, 9, 13, 16, 21, 31, 39):
            for width in (2, 8, 16):
                count = 37 * width + 3
                series = paired_stream(rng, rows, count, width)
                kept = np.arange(count) % width < width // 2
                self.check_passes(series, rows)
                self.check_passes(series[kept], rows)

    def test_controls_really_cover_all_original_and_new_rows(self):
        n, m = (302209, 151130), (338555, 169320)
        for seed in SEEDS:
            old, baseline = planned(seed, n, m, "old")
            mix, trial = planned(seed, n, m, "mix")
            for j, width in enumerate((256, 128)):
                a, b = old[j], mix[j]
                half = width // 2
                self.assertEqual(a.shape, (EPOCHS, UPDATES, width))
                np.testing.assert_array_equal(a[:, :, :half], b[:, :, :half])
                self.check_passes(a.ravel(), n[j])
                self.check_passes(b[:, :, :half].ravel(), n[j])
                self.check_passes(b[:, :, half:].ravel() - n[j], m[j])
                self.assertEqual(baseline[j]["retained_sha256"], trial[j]["retained_sha256"])
                self.assertEqual(baseline[j]["old_range"], [8, 9])
                self.assertEqual(trial[j]["old_range"], [4, 5])
                self.assertEqual(trial[j]["extra_range"], [3, 4])
                self.assertEqual(trial[j]["old_unique"], n[j])
                self.assertEqual(trial[j]["extra_unique"], m[j])
                self.assertEqual(trial[j]["extra_examples"], EPOCHS * UPDATES * half)

    def test_changed_receipt_is_rejected(self):
        n, m = [302209, 151130], [338555, 169320]
        seed = SEEDS[0]
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("old", "mix"):
                d = base / "rewarm" / name
                d.mkdir(parents=True)
                setup = {
                    "initial": INITIAL,
                    "regime": name,
                    "extra_code": {k: sha(ROOT / k) for k in ("four/expansion.py", "four/rewarm.py")},
                    "training": {
                        "old_rows": n,
                        "extra_rows": m if name == "mix" else [0, 0],
                        "original": {},
                    },
                }
                write(d / "setup.json", setup)
                validation = d / f"s{seed}_val.npz"
                validation.write_bytes(b"test")
                write(
                    d / f"s{seed}.json",
                    {
                        "seed": seed,
                        "setup": sha(d / "setup.json"),
                        "updates": EPOCHS * UPDATES,
                        "coverage": planned(seed, n, m, name)[1],
                        "profiles": sha(validation),
                    },
                )
            verify_pair(base, seed)
            file = base / "rewarm/mix" / f"s{seed}.json"
            val = read(file)
            val["coverage"][0]["retained_sha256"] = "changed"
            write(file, val)
            with self.assertRaisesRegex(ValueError, "Continuation coverage"):
                verify_pair(base, seed)

    def test_invalid_schedule(self):
        for rows, count, width in ((0, 10, 4), (3, 0, 4), (3, 5, 3), (3, 5, 0)):
            with self.assertRaises(ValueError):
                paired_stream(np.random.default_rng(20), rows, count, width)
        with self.assertRaises(ValueError):
            planned(SEEDS[0], (1, 2), (3, 4), "invalid")
