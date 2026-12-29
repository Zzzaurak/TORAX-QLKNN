"""Fast pure NumPy checks; the real JAX acceptance checks live in multistep.checks."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.archive import archived_ensemble, reference
from multistep.explorer import data_for_explorer, render
from multistep.files import (
    EX,
    ROOT,
    load_arrays,
    output,
    read,
    seal,
    training_inputs,
    writer,
)
from multistep.metrics import Profiles, pooled, volume_weights
from multistep.protocol import (
    CANDIDATES,
    EXTRA,
    FIRST,
    FULL,
    TRAIN,
    UPDATES,
    Method,
    plan_at,
    schedule,
    select,
    starts,
)
from multistep.report import coverage, decompose
from multistep.selection import lock, validate_steps


class Design(unittest.TestCase):
    def setUp(self):
        self.archive = load_arrays(EX / "checks/paired_schedule.npz")
        self.arrays, self.rng = schedule(self.archive)

    def test_native_and_common_boundaries(self):
        for k, n in [(2, 117), (4, 111), (8, 99)]:
            native = starts(k, common=False)
            self.assertEqual(len(native), n)
            self.assertEqual(native[-1], (22, 80 - 2 * k))
            self.assertEqual(starts(k), starts(2))
            self.assertEqual(starts(k)[-1], (22, 64))
            self.assertTrue(set(starts(k)).issubset(native))
            self.assertEqual({mw for mw, t in native}, set(TRAIN))
            self.assertTrue(all(t % 2 == 0 and t + 2 * k <= 80 for mw, t in native))
        self.assertEqual(len(starts(2)), 99)
        self.assertEqual(
            [sum(m.segments * UPDATES for m in methods) for methods in (FIRST, EXTRA, FULL)],
            [2520, 5520, 8040],
        )
        self.assertEqual(
            {m.name: m.matched_update for m in FIRST if m.matched_update},
            {"multi2": 120, "multi4": 60, "multi8": 30, "equal2": 80},
        )

    def test_schedule_is_paired_and_deterministic(self):
        arrays, rng = schedule(self.archive)
        self.assertEqual(self.rng, rng)
        for key, v in self.arrays.items():
            np.testing.assert_array_equal(v, arrays[key])
        np.testing.assert_array_equal(arrays["point"], self.archive["point"])
        self.assertEqual(arrays["point"].shape, (120, 256))
        self.assertEqual(len(set(arrays["windows"][:99])), 99)
        np.testing.assert_array_equal(arrays["starts"], np.array(starts(2))[arrays["windows"]])
        self.assertTrue(arrays["reset"][0].all())
        self.assertFalse(arrays["reset"][-1].any())
        np.testing.assert_allclose(arrays["probability"], (120 - np.arange(1, 121)) / 119, atol=1e-15)
        self.assertEqual(int(arrays["reset"][:, 0].sum()), 57)
        self.archive["point"][11, 0] += 1
        with self.assertRaises(AssertionError):
            schedule(self.archive)

    def test_coverage_counts_every_label(self):
        rows = coverage(self.arrays)
        self.assertEqual([r["labels_2_20"] for r in rows], [57, 75, 131, 192])
        self.assertEqual([r["last_label_s"] for r in rows], [80, 68, 72, 80])
        for row in rows:
            self.assertEqual(sum(n for k, n in row.items() if k.startswith("labels_")), 120 * row["k"])
            self.assertEqual([row[f"windows_{p}MW"] for p in TRAIN], [39, 40, 41])

    def test_masks_and_loss_weights(self):
        for k in (2, 4, 8):
            reset = Method("single", k).plan()
            free = Method("multi", k).plan()
            sampler = Method("scheduled", k)
            self.assertEqual(reset, plan_at(sampler, self.arrays, 0))
            self.assertEqual(free, plan_at(sampler, self.arrays, 119))
            for i in range(120):
                plan = plan_at(sampler, self.arrays, i)
                self.assertEqual(plan.resets[1:], tuple(self.arrays["reset"][i, : k - 1]))
            mixed = Method("equal", k).plan()
            self.assertEqual(mixed.indices, free.indices + reset.indices[1:])
            self.assertEqual(mixed.resets, free.resets + reset.resets[1:])
            self.assertAlmostEqual(sum(mixed.weights), 1.0)
            self.assertEqual(len(mixed.weights), 2 * k - 1)
            self.assertEqual(mixed.weights[0], 1 / k)
            # For any per-segment losses, including a common first loss.
            a, b = np.random.default_rng(0).normal(size=(2, k))
            b[0] = a[0]
            self.assertAlmostEqual(np.dot(mixed.weights, np.r_[a, b[1:]]), (a.mean() + b.mean()) / 2)

    def test_invalid_modes_and_masks(self):
        for mode, k in (("other", 2), ("single", 1), ("multi", 16)):
            with self.assertRaises(ValueError):
                Method(mode, k)
        for mask in ((), (True,), (1, 1, 1)):
            with self.assertRaises(ValueError):
                Method("scheduled", 4).plan(mask)
        with self.assertRaises(ValueError):
            Method("equal", 2).plan((True,))
        with self.assertRaises(ValueError):
            plan_at(FIRST[0], self.arrays, -1)

    def test_training_does_not_need_test_references(self):
        inputs = training_inputs()
        self.assertFalse(any("deliverables" in k or "point_test" in k for k in inputs))
        self.assertEqual(len([p for p in inputs if "/references/" in p]), 4)
        self.assertIn("qlk_experiments/weights/B.pkl", inputs)


class Integrity(unittest.TestCase):
    def test_validation_only_earliest_tie(self):
        vals = [dict(power=19, update=i, score=0.3, complete=True, end_s=80) for i in CANDIDATES]
        self.assertEqual(select(vals)["update"], 0)
        vals[0].update(score=0.01, complete=False, end_s=76)
        vals[1]["score"] = float("nan")
        self.assertEqual(select(vals[::-1])["update"], 40)
        with self.assertRaises(ValueError):
            select([*vals, dict(vals[1], update=30, score=0.0)])
        with self.assertRaises(ValueError):
            select(vals[:-1])
        with self.assertRaises(ValueError):
            select([dict(v, complete=False) for v in vals])
        with self.assertRaises(ValueError):
            select([dict(v, power=17) for v in vals])

    def test_all_durations_and_caps(self):
        def row(goal, n):
            return dict(
                ok=True,
                goal=goal,
                stop=goal,
                accepted=n,
                dt=[2.0 / n] * n,
                codes=[0] * n,
                inner=[1] * n,
                outer=[1] * n,
                sawtooth=[False] * n,
            )

        for n in (1, 16, 17, 128):
            validate_steps([row(2, n)], [2], 128)
        for r in (
            row(2, 17),
            dict(row(2, 1), dt=[1.999]),
            dict(row(2, 1), codes=[1]),
            dict(row(2, 1), dt=[float("nan")]),
            dict(row(2, 1), ok=False),
            row(4, 1),
        ):
            with self.assertRaises(ValueError):
                validate_steps([r], [2], 16)
        with self.assertRaises(ValueError):
            validate_steps([row(2, 1)], [2, 4], 16)

    def test_fail_closed_and_atomic(self):
        with TemporaryDirectory() as tmp:
            out = output(Path(tmp) / "run")
            with self.assertRaises(ValueError):
                lock(out, False, verify_only=True)
            with self.assertRaises(ValueError):
                output(ROOT / "runs")
            p = out / "config.json"
            seal(p, dict(value=1))
            seal(p, dict(value=1))
            with self.assertRaises(ValueError):
                seal(p, dict(value=2))
            with self.assertRaises(RuntimeError):
                with writer(p) as stream:
                    stream.write(b"interrupted")
                    raise RuntimeError()
            self.assertEqual(read(p), dict(value=1))


class PhysicsMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grid, truth = reference(17)
        scales = np.array(read(EX / "checks/training_windows.json")["scales"])
        cls.profiles = Profiles(17, **grid, scales=scales, prediction=truth, reference=truth)

    def test_perturbations(self):
        r = self.profiles
        y = r.prediction.copy()
        y[1:, 0, :] += r.scales
        y[1:, -1, :] += r.scales
        self.assertEqual(replace(r, prediction=y).score()[0]["score"], 0)
        y[1:11, :, 0] += r.scales[0]
        perturbed = replace(r, prediction=y)
        scores, trace = perturbed.score()
        self.assertAlmostEqual(scores["score"], 1 / 12)
        self.assertAlmostEqual(scores["early_2_20"], 1 / 3)
        self.assertEqual(scores["late_22_80"], 0)
        self.assertEqual(trace.shape, (40,))
        self.assertAlmostEqual(scores["ti_keV"], r.scales[0] / 2)
        self.assertAlmostEqual(perturbed.ensemble(r).score()[0]["score"], 1 / 48)
        self.assertAlmostEqual(pooled([scores, r.score()[0]])["score"], 1 / 24)

    def test_error_breakdown_squares_before_pooling(self):
        rows, frames = [], []
        for p, amount in [(17, 1.0), (21, 2.0), (23, 3.0)]:
            for method, scale in [("first", amount), ("second", 0.0)]:
                y = self.profiles.reference.copy()
                y[1:11, :, 0] += scale * self.profiles.scales[0]
                metrics, trace = replace(self.profiles, prediction=y).score()
                rows.append(dict(method=method, power=p, **metrics))
                frames.extend(
                    dict(method=method, power=p, time_s=2 * (i + 1), score=value)
                    for i, value in enumerate(trace)
                )
        delta = (1 + 4 + 9) / (12 * 3)
        contrast = dict(baseline="first", method="second", delta=delta, early_delta=4 * delta, late_delta=0.0)
        row = decompose(contrast, rows, frames, self.profiles.scales)
        self.assertAlmostEqual(row["ion"], delta)
        self.assertAlmostEqual(row["early"], delta)
        self.assertEqual(row["electron"], 0.0)
        self.assertEqual(row["lower_score_frames"], 30)
        self.assertEqual(row["lower_score_powers"], 3)

    def test_alignment_guards(self):
        r = self.profiles
        self.assertEqual(np.count_nonzero(volume_weights(r.rho, r.volume_m3)[0]), 16)
        with self.assertRaises(ValueError):
            replace(r, prediction=r.prediction[:-1])
        with self.assertRaises(AssertionError):
            replace(r, t_s=r.t_s + 2)
        with self.assertRaises(AssertionError):
            replace(r, prediction=r.prediction * 1.001)
        with self.assertRaises(ValueError):
            r.ensemble(replace(r, power=21))
        with self.assertRaises(AssertionError):
            r.ensemble(replace(r, rho=r.rho + 0.001))
        with self.assertRaises(AssertionError):
            r.ensemble(replace(r, scales=r.scales * 1.005))
        with self.assertRaises(AssertionError):
            Profiles.from_arrays(dict(r.arrays(), fields=["Ti", "Te", "ne19"]))
        y = r.reference.copy()
        y[1:] *= 1.002
        with self.assertRaises(AssertionError):
            r.ensemble(replace(r, reference=y))

    def test_offline_profiles_and_score_export(self):
        predictions = {}
        for power in (17, 21, 23):
            grid, truth = reference(power)
            y = truth.copy()
            y[1:, :, 2] += 1e18
            run = Profiles(power, **grid, scales=self.profiles.scales, prediction=y, reference=truth)
            predictions[("multi2", power)] = (run, 2.5, 42)
        rows = dict(summary=[dict(method="multi2", val_score=0.05)], costs=[])
        data = data_for_explorer(rows, predictions)
        self.assertEqual(data["default"], "multi2")
        for power in (17, 21, 23):
            raw = data["powers"][str(power)]
            frames = raw["methods"]["multi2"]
            difference = np.asarray(frames["profiles"]) - np.asarray(raw["reference"])
            self.assertEqual(difference.shape, (40, 25, 3))
            np.testing.assert_allclose(difference[..., 2], 0.1, atol=1e-9)
            np.testing.assert_allclose(np.asarray(frames["rmse"])[:, 2], 0.1, atol=1e-14)
            np.testing.assert_allclose(frames["trace"], predictions[("multi2", power)][0].score()[1])
        with TemporaryDirectory() as tmp:
            render(Path(tmp), data)
            html = (Path(tmp) / "index.html").read_text()
            payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
            self.assertEqual(json.loads(payload), data)
            self.assertNotIn("<script src=", html)

    def test_archived_ensemble(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            archived_ensemble(p)
            observed = [
                Profiles.from_arrays(load_arrays(p / f"archived_ensemble_{power}.npz"))
                for power in (17, 21, 23)
            ]
            self.assertAlmostEqual(
                pooled([r.score()[0] for r in observed])["score"], 0.0563622136402783, places=11
            )


if __name__ == "__main__":
    unittest.main()
