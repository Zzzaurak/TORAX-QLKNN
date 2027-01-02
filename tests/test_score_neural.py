"""Additivity and schedule-independent verification for the neural interventions."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four import audit_neural as a
from four import neural_channels as n
from multistep.files import save_arrays, sha, table, write


class PairedEffects(unittest.TestCase):
    def test_factorial(self):
        # Linear RMSE dependence plus an explicit two-channel interaction.
        t = {}
        for code in a.MASKS:
            i, e, p = map(int, code)
            t[code] = np.full(40, (30 - i - e * 2 - p * 3 - i * p * 4) ** 2)
        q, f = a.additive(t)
        np.testing.assert_allclose([q[k] for k in a.CHANNELS], [3, 2, 5])
        np.testing.assert_allclose(f[0], [3 / 40, 2 / 40, 5 / 40])
        self.assertEqual(q["total"], 10)
        self.assertEqual(q["only_particle"], 3)
        self.assertEqual(q["max_ion"], 5)
        self.assertEqual(q["min_ion"], 1)

    def test_frames(self):
        rng = np.random.default_rng(7)
        t = {k: rng.random(40) for k in a.MASKS}
        t["110"] *= 0
        t["010"] *= 0
        q, f = a.additive(t)
        d = np.sqrt(t["000"].mean()) - np.sqrt(t["111"].mean())
        self.assertAlmostEqual(q["total"], d)
        self.assertAlmostEqual(f.sum(), d)
        inv = {k: t[f"{7 - int(k, 2):03b}"] for k in a.MASKS}
        _, reverse = a.additive(inv)
        np.testing.assert_allclose(f, -reverse, atol=1.0e-15)
        del t["101"]
        with self.assertRaises(ValueError):
            a.additive(t)

    def test_native_constants(self):
        for l, r in (
            (n.PAIRS, a.PAIRS),
            (n.native.POWERS, a.POWERS),
            (tuple(n.SCHEDULES), a.SCHEMES),
            (n.MASKS, a.MASKS),
        ):
            self.assertEqual(l, r)
        np.testing.assert_array_equal(np.array(a.STEPS)[~a.windows("te")["omit20_22"]], [20, 22])
        np.testing.assert_array_equal(np.array(a.STEPS)[~a.windows("ne")["stop78"]], [80])

    def test_profiles(self):
        self.assertEqual(
            sum(a.active_control(*k) for k in product(a.PAIRS, a.MASKS, a.SCHEMES)), 12
        )
        good = np.ones((41, 16, 3))
        w = np.full((41, 16), 1 / 16)
        z = {}
        records = {}
        for mw, grid in product(a.POWERS, a.GRIDS):
            z[f"rho_{mw}"] = np.linspace(0.26, 0.86, 16)
            ref = a.reference_key(mw, grid)
            z[ref] = good
            z[ref + "_weight"] = w
        for pair, mw, s, mask in product(a.PAIRS, a.POWERS, a.SCHEMES, a.MASKS):
            k = a.names(pair, mw, s, mask)
            z[k] = good.copy()
            z[k][1:] += mask.count("0")
            if a.active_control(pair, mask, s):
                z["previous_" + k] = z[k]
            records[k] = {
                "fine": [mask.count("0")] * 3,
                "complete": True,
                "calls": 100,
                "inner": 350,
            }
        out = a.compute(z, records, a.PAIRS)
        self.assertEqual([len(v) for v in out.values()], [768, 480, 11520, 48, 3072])
        with TemporaryDirectory() as td:
            d = Path(td)
            save_arrays(d / "profiles.npz", **z)
            for k, rows in out.items():
                table(d / (k + ".csv"), rows)
            meta = {
                "profiles": sha(d / "profiles.npz"),
                "audit": sha(Path(a.__file__)),
                "pairs": list(a.PAIRS),
                "records": records,
                "tables": {k: sha(d / (k + ".csv")) for k in out},
            }
            write(d / "manifest.json", meta)
            a.verify(d)
            (d / "controls.csv").write_text("wrong header")
            with self.assertRaises(ValueError):
                a.verify(d)
        records = {k: v for k, v in records.items() if k.startswith("p0_")}
        z = {k: v for k, v in z.items() if k.startswith(("target", "rho", "p0_", "previous_p0"))}
        bad = a.names("0", 19, "regular", "010")
        records[bad] = {"complete": False, "reason": "forced"}
        with self.assertRaises(ValueError):
            a.compute(z, records, ["0"])
        del z[bad]
        out = a.compute(z, records, ["0"])
        self.assertEqual([len(v) for v in out.values()], [128, 70, 1680, 8, 448])
