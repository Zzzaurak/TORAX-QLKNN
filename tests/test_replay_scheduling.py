"""Guard the paired 19 MW repeatability experiment without MPI."""

import struct
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from four.replay_scheduling import (
    FIELDS,
    MODES,
    SWITCH,
    fingerprint,
    paired_runs,
    permitted,
    schedule,
    spectra,
)


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.inputs = self.root / "input"
        self.inputs.mkdir()
        for i in range(52):
            (self.inputs / f"{i}.bin").write_bytes(struct.pack("d", float(i)))
        (self.inputs / SWITCH).write_bytes(struct.pack("d", 0.0))
        self.original = fingerprint(self.root)

    def test_paired_and_balanced(self):
        rows = list(paired_runs())
        sizes = Counter((mode, i) for mode, _, seq in rows for i in seq)
        for mode in MODES:
            self.assertEqual([sizes[mode, i] for i in range(1, 7)], [2, 2, 2, 2, 14, 2])
        self.assertEqual(len(rows), 18)
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(left[1:], right[1:])
            self.assertEqual({left[0], right[0]}, set(MODES))

    def test_one_switch(self):
        schedule(self.root, self.original, "dynamic")
        self.assertEqual(fingerprint(self.root), self.original)
        schedule(self.root, self.original, "static")
        now = fingerprint(self.root)
        self.assertEqual([k for k, v in self.original.items() if now[k] != v], [SWITCH])
        self.assertEqual((self.inputs / SWITCH).read_bytes(), struct.pack("d", 1.0))
        with self.assertRaisesRegex(ValueError, "original schedule"):
            permitted(now, "dynamic")

    def test_drift_or_shared_file_rejected(self):
        with self.assertRaises(ValueError):
            schedule(self.root, self.original, "automatic")
        (self.root / "external").hardlink_to(self.inputs / SWITCH)
        with self.assertRaisesRegex(ValueError, "private"):
            schedule(self.root, self.original, "static")
        (self.inputs / "22.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Input changed"):
            schedule(self.root, self.original, "dynamic")

    def test_wavenumber_page_order_and_stale_data(self):
        for key, rel in FIELDS.items():
            path = self.root / rel
            path.parent.mkdir(exist_ok=True)
            np.savetxt(
                path,
                np.arange(34 * 16).reshape(34, 16)
                if key in ("gam", "ome")
                else np.arange(16 if key == "k" else 17),
            )
        y = spectra(self.root, {})
        self.assertEqual(y["gam"][1, 16, 2], 33 * 16 + 2)
        self.assertEqual(y["ome"][0, 6, 15], 6 * 16 + 15)
        with self.assertRaisesRegex(ValueError, "Stale"):
            spectra(self.root, {"k": (self.root / FIELDS["k"]).stat().st_mtime_ns})
        np.savetxt(self.root / FIELDS["gam"], np.zeros((16, 34)))
        with self.assertRaisesRegex(ValueError, "shape"):
            spectra(self.root, {})
