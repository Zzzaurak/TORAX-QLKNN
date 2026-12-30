"""Pure-data tests run under the release analysis lock. Runtime tests require the training lock."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qlk711.dataset import quadrature
from qlk711.flux import fit_scales, flatten


class FineData(unittest.TestCase):
    def test_time_segments_reproduce_the_flux_metric(self):
        from qlk711.flux_audit import grids

        t = np.arange(0.0, 80.25, 0.25)
        y = np.random.default_rng(3).normal(size=(len(t), 17, 3))
        s = np.ones((17, 3))
        blocks = {
            k: m
            for k, m, n in grids(y + t[:, None, None], y, s, quadrature(t), t, np.arange(0, len(t), 8))
        }
        for field, v in blocks["all17"].items():
            z = (2 * blocks["onset17"][field] + 78 * blocks["later17"][field]) / 80.0
            np.testing.assert_allclose(v, z)
        np.testing.assert_allclose(blocks["all17"]["mae"], 40.0)
        np.testing.assert_allclose(blocks["anchors16"]["mae"], 41.0)

    def test_quadrature_linear_and_equal_power(self):
        t = np.array([0.0, 0.02, 0.5, 7.0, 79.8, 80.0])
        u = np.arange(0, 81, 2)
        for v in (t, u):
            q = quadrature(v)
            self.assertTrue((q > 0).all())
            self.assertAlmostEqual(q @ v, 40.0)
            self.assertAlmostEqual(q.sum(), 1.0)
        xs = [
            (np.zeros((len(v), 17, 10)), np.ones((len(v), 17, 3)) * k, quadrature(v))
            for v, k in [(t, 1), (u, 3)]
        ]
        s = fit_scales(xs)
        np.testing.assert_allclose(s, np.sqrt(5.0))
        f = flatten(xs, s)
        np.testing.assert_allclose(np.mean(f.y * f.weight[:, None], axis=0), [2.0] * 3)
        np.testing.assert_allclose(f.weight.reshape(-1, 17).sum(0), len(t) + len(u))

    def test_bad_times(self):
        for a in [
            [1, 2, 80],
            [0, 2, 1, 80],
            [0.0, 0.0, 80.0],
            [0, 1, 79.99],
            [0, np.nan, 80],
            [0, 80, 81],
        ]:
            with self.assertRaises(ValueError):
                quadrature(a)

    def test_signed_and_outer_scale(self):
        y = np.ones((2, 17, 3)) * -2
        y[:, -1] = 1e4
        y[:, 1] = 0
        x = [(np.zeros((2, 17, 10)), y, quadrature([0, 80]))]
        s = fit_scales(x)
        np.testing.assert_allclose(s[:-1], 2.0)
        np.testing.assert_allclose(s[-1], 1.0e4)
        self.assertEqual(flatten(x, s).y[0, 0], -2.0)


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("jax", "optax", "torax", "fusion_surrogates")),
    "needs TORAX training environment",
)
class RolloutDesign(unittest.TestCase):
    def test_paired_time_orders(self):
        from qlk711.grid import paired_order

        idx = paired_order(151130)
        self.assertEqual(idx.shape, (3, 1181, 128))
        for row in idx:
            np.testing.assert_array_equal(np.sort(row[row >= 0]), np.arange(151130))
            self.assertEqual(np.count_nonzero(row == -1), 38)

    def test_channel_map(self):
        from qlk711.network import combine

        order = ["qi_itg", "qe_itg", "pfe_itg", "qe_tem", "qi_tem", "pfe_tem", "qe_etg", "gamma_max"]
        out = {k: np.array([[v + 1.0]]) for v, k in enumerate(order)}
        np.testing.assert_allclose(combine(out), [[6.0, 6 + 7 / 3, 9.0]])

    def test_coverage(self):
        from qlk711.warm import plan_epochs

        a, _ = plan_epochs(302209)
        for z in a:
            self.assertEqual(z.shape, (1181, 256))
            np.testing.assert_array_equal(np.sort(z[z >= 0]), np.arange(302209))

    def test_numeric_snapshots(self):
        from qlk711.network import load, parameter_shapes, save

        for v in ["mlp", "layernorm", "layernorm_residual", "residual"]:
            p = {
                layer: {k: np.zeros(shape) for k, shape in specs.items()}
                for layer, specs in parameter_shapes(v).items()
            }
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                path = root / "snapshot.npz"
                s = save(path, p, v)
                self.assertEqual(load(root, s).keys(), p.keys())
                path.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    load(root, s)

    def test_schedule_and_padding(self):
        from multistep.protocol import plan_at
        from qlk711.protocol import base_arms, schedule711
        from qlk711.rollout import padded

        arrays, _ = schedule711(302209)
        self.assertEqual(len(base_arms()), 12)
        self.assertEqual(len(set(map(tuple, arrays["starts"]))), 99)
        self.assertEqual(sum(a.method.segments * 120 for a in base_arms()), 8040)
        for a in base_arms():
            plan = plan_at(a.method, arrays, 7)
            n = a.method.segments
            i, r, w = padded(*plan)
            self.assertEqual(len(i), 15)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertTrue((w[n:] == 0).all())
            np.testing.assert_array_equal(r[:n], plan.resets)

    def test_dual_selection(self):
        from multistep.protocol import CANDIDATES
        from qlk711.protocol import choose, winners

        rows = [
            dict(
                power=19,
                update=i,
                score=0.1 + i / 2000,
                complete=True,
                end_s=80,
                metrics=dict(te_keV=1 - i / 150, score=0.1 + i / 2000),
                snapshot={},
            )
            for i in CANDIDATES
        ]
        rows[-1].update(complete=False, end_s=78, score=None)
        result = choose(rows)
        self.assertEqual(result["score"]["update"], 0)
        self.assertEqual(result["te"]["update"], 100)
        self.assertIsNone(winners({"arm": result}, 0.09)["te_under_baseline"])
        rows[2]["power"] = 21
        with self.assertRaises(ValueError):
            choose(rows)


class StandaloneWeights(unittest.TestCase):
    def model(self, variant):
        from qlk711.point import FEATURES, OUTPUTS, TARGETS, TOTALS

        m = dict(
            variant=variant,
            features=FEATURES,
            targets=TARGETS,
            outputs=OUTPUTS,
            totals=TOTALS,
            input_mean=np.zeros(10),
            input_stddev=np.ones(10),
            target_mean=np.zeros(8),
            target_stddev=np.ones(8),
        )
        widths = (10, 133, 133, 133, 133, 133, 8)
        for i, (a, b) in enumerate(zip(widths, widths[1:])):
            m[f"Dense_{i}.kernel"] = np.zeros((a, b))
            m[f"Dense_{i}.bias"] = np.zeros(b)
        m["Dense_5.bias"] = np.array([2.0, 3.0, 4.0, 5.0, -6.0, -1.0, 7.0, -8.0])
        m.update(
            {
                "down.kernel": np.zeros((133, 32)),
                "down.bias": np.zeros(32),
                "up.kernel": np.zeros((32, 8)),
                "up.bias": np.zeros(8),
                "norm.scale": np.ones(133),
                "norm.bias": np.zeros(133),
            }
        )
        return m

    def test_ratios_clipping_sign_and_transport_factors(self):
        from qlk711.point import VARIANTS, predict

        for v in VARIANTS:
            net = self.model(v)
            values, total = predict(net, np.zeros((1, 10)))
            np.testing.assert_array_equal(values, [[2, 6, 14, 4, 20, -24, 0, 0]])
            np.testing.assert_array_equal(total, [[22, 10, -10]])
            net["up.bias"][5] = 7.0
            _, out = predict(net, np.zeros((1, 10)))
            np.testing.assert_array_equal(out, [[22, 12 if "residual" in v else 10, -10]])

    def test_input_guards(self):
        from qlk711.point import predict

        for v in [np.ones(10), np.ones((5, 9)), np.full((1, 10), np.nan)]:
            with self.assertRaises(ValueError):
                predict(self.model("mlp"), v)
        net = self.model("mlp")
        net["features"] = net["features"][::-1]
        with self.assertRaises(ValueError):
            predict(net, np.ones((1, 10)))


class MetricsTest(unittest.TestCase):
    def test_power_control_uses_only_two_training_profiles(self):
        from multistep.files import REF, load_arrays
        from multistep.metrics import FIELDS
        from qlk711.supplement import linear_profiles

        cases = linear_profiles()
        self.assertEqual(set(cases), {17, 21, 23})
        for mw, (left, right) in [(17, (18, 20)), (21, (20, 22)), (23, (20, 22))]:
            a, b = [load_arrays(REF / f"{w}MW/reference_2s.npz") for w in (left, right)]
            t = (mw - left) / (right - left)
            for i, k in enumerate(FIELDS):
                np.testing.assert_allclose(
                    cases[mw].prediction[:, :, i], (1 - t) * a[k] + t * b[k], rtol=1e-14
                )
        avg = np.mean([r.score()[0]["te_keV"] for r in cases.values()])
        self.assertAlmostEqual(avg, 0.03591861619769917, places=12)

    def test_supplement_requires_three_complete_powers(self):
        from qlk711.supplement import mean_controls

        data = {"groups": {"resolved": {"records": []}}}
        with self.assertRaises(ValueError):
            mean_controls(data, "resolved", "control", "linear", {17: None}, "candidate")

    def test_decomposition(self):
        from multistep.metrics import Profiles
        from qlk711.audit import decompose
        from qlk711.compare import paired, radial

        fields = np.ones((41, 25, 3))
        p = fields.copy()
        p[1:, :, 1] += 1.0
        p[1, :, 1] += 1.0
        run = Profiles(
            17,
            np.arange(0.0, 81.0, 2.0),
            np.arange(1, 50, 2) / 50,
            np.ones((41, 25)),
            np.ones(3),
            p,
            fields,
        )
        d, t = decompose(run)
        self.assertAlmostEqual(d["te_first_share"], 4 / 43)
        self.assertAlmostEqual(d["te_after_first"], 1.0)
        self.assertAlmostEqual(d["te_late"], 1.0)
        self.assertEqual(t[0]["time_s"], 2)
        self.assertEqual(len(t), 40)
        self.assertAlmostEqual(d["Te_contrib"], run.score()[0]["score"])
        diag, profile = radial(run)
        self.assertEqual(sum(r["scored"] for r in profile), 16)
        self.assertAlmostEqual(diag["te_first_mse_contribution"], 4 / 40)
        self.assertAlmostEqual(diag["te_rest_mse_contribution"], 39 / 40)
        self.assertAlmostEqual(diag["te_all"], np.sqrt(43 / 40))
        self.assertAlmostEqual(diag["te_nrmse_pct"], 100 * np.sqrt(43 / 40))
        info = dict(**run.score()[0], **diag, **d)
        self.assertEqual(paired(info, info)["te_gain_pct"], 0)

    def test_three_seed_pairs(self):
        from qlk711.compare import seed_summary

        schedules = ("matrix", "seed_20261311", "seed_20261412")
        registry = dict(receipts=dict.fromkeys(schedules), entries={}, fixed={})
        rows = {}
        for stage in schedules:
            for method, n in [("multi8", 1.0), ("single8", 2.0)]:
                name = stage + "." + method + ".score"
                registry["entries"][name] = dict(update=120, metrics=dict(score=0.1, te_keV=0.1))
                rows["main", name] = dict(score=n, te_keV=n, te_after_first=n, te_late=n)
        samples, sd, pairs = seed_summary(registry, rows)
        self.assertEqual([len(samples), len(sd), len(pairs)], [6, 2, 3])
        self.assertTrue(all(p["te_gain"] == 1 for p in pairs))
        self.assertTrue(all(p["score_sd"] == 0 for p in sd))

    def test_scheme_partition(self):
        from qlk711.schemes import own_setting, requested

        catalog = {
            "entries": {
                "warm.B": {},
                "matrix.single2.score": {},
                "startup.local2.score": {},
                "startup.guarded": {},
                "selected.total": {},
            }
        }
        self.assertNotIn("matrix.single2.score", requested(catalog, "startup"))
        self.assertNotIn("startup.local2.score", requested(catalog, "main"))
        self.assertIn("startup.guarded", requested(catalog, "main"))
        self.assertFalse(own_setting("startup.guarded", "main"))
        self.assertTrue(own_setting("warm.B", "main"))
        self.assertFalse(own_setting("warm.B", "half"))
        self.assertTrue(own_setting("startup.guarded", "startup"))

    def test_fine_start_is_separate(self):
        from qlk711.schemes import SCHEMES, own_setting, requested

        models = [
            "resolved.guarded",
            "longfit.guarded",
            "longfit.point",
            "resolved.best8.te",
            "resolved_20261311.best8.score",
            "warm.A",
            "selected.guarded",
            "startup.guarded",
        ]
        catalog = {"entries": dict.fromkeys(models)}
        for k in models[:5]:
            self.assertTrue(own_setting(k, "resolved"))
            self.assertFalse(own_setting(k, "main"))
        self.assertEqual(requested(catalog, "resolved"), sorted(models))
        self.assertEqual(SCHEMES["resolved"][0], {"0": 0.125, "2": 2.0})
        for scheme in SCHEMES:
            self.assertIn("resolved.guarded", requested(catalog, scheme))
            self.assertIn("warm.A", requested(catalog, scheme))
            if scheme != "resolved":
                self.assertNotIn("longfit.point", requested(catalog, scheme))
                self.assertNotIn("resolved.best8.te", requested(catalog, scheme))

    @unittest.skipUnless(importlib.util.find_spec("optax"), "requires training lock")
    def test_extended_controls_and_selection(self):
        from qlk711.longfit import names, order, select
        from qlk711.resolved import arms
        from qlk711.study import repeat_arms

        self.assertEqual(
            len(repeat_arms(None, dict.fromkeys(("guarded", "te", "total"), {"phase": "warm"}))), 12
        )

        self.assertEqual(len(arms()), 8)
        self.assertEqual(len(names()), 26)
        rows = {
            n: dict(
                name=n,
                power=19,
                score=0.2,
                metrics={"te_keV": 0.4},
                epoch=0 if n in ("B", "local") else 3,
                complete=True,
                end_s=80,
                valid_point=0.4,
            )
            for n in names()
        }
        rows["paired_q4_e3"].update(score=0.3, metrics={"te_keV": 0.02}, valid_point=0.01)
        rows["fine_q1_e6"].update(score=0.19, metrics={"te_keV": 0.36})
        rows["fine_q4_e24"].update(score=0.15, metrics={"te_keV": 0.37})
        self.assertEqual(select(rows)["guarded"], "fine_q1_e6")
        self.assertEqual(select(rows)["total"], "fine_q4_e24")
        self.assertEqual(select(rows)["point"], "paired_q4_e3")
        for data in order(17, 8, 2):
            self.assertEqual(np.count_nonzero(data < 0), 7)
            np.testing.assert_array_equal(np.sort(data[data >= 0]), np.arange(17))

    @unittest.skipUnless(importlib.util.find_spec("optax"), "requires training lock")
    def test_native_representative_precedence(self):
        from qlk711.evaluate import representatives

        def item(score):
            return dict(snapshot=dict(variant="mlp", sha256="same"), metrics=dict(score=score))

        catalog = {"entries": {"selected.total": item(2.0), "startup.guarded": item(1.0)}}
        self.assertEqual(representatives(catalog, "main")["same"]["name"], "selected.total")
        self.assertEqual(representatives(catalog, "startup")["same"]["name"], "startup.guarded")
        catalog["entries"]["warm.B"] = item(0.1)
        with self.assertRaises(AssertionError):
            representatives(catalog, "main")

    @unittest.skipUnless(importlib.util.find_spec("optax"), "requires training lock")
    def test_different_seeds_and_unchanged_budget(self):
        from qlk711.protocol import draw, schedule711
        from qlk711.startup import arms
        from qlk711.study import SEEDS, electron_controls

        a, b = [schedule711(302209, s)[0] for s in SEEDS]
        for item in ["point", "windows", "reset"]:
            self.assertFalse(np.array_equal(a[item], b[item]))
        for s in [a, b]:
            self.assertEqual(len(np.unique(s["windows"])), 99)
            self.assertTrue(np.all(s["reset"][0]))
            self.assertFalse(np.any(s["reset"][-1]))
        for arm in arms() + electron_controls("multi8"):
            self.assertEqual(
                len({int(x) for x in a["bias_order"] if x < arm.start_bias}), arm.start_bias
            )
            for i in range(120):
                power, t0 = draw(arm, a, i)
                self.assertIn(power, (18, 20, 22))
                self.assertLessEqual(t0 + 2 * arm.method.k, 80)


@unittest.skipUnless(importlib.util.find_spec("optax"), "requires training lock")
class ContinuedFit(unittest.TestCase):
    def test_anneal_boundaries_and_each_row_once(self):
        from qlk711.anneal import EPOCHS, RATES, indices, rate

        values = [rate(i) for i in range(EPOCHS[0] + 1, EPOCHS[-1] + 1)]
        self.assertAlmostEqual(values[0], RATES[0])
        self.assertAlmostEqual(values[-1], RATES[-1])
        self.assertTrue(np.all(np.diff(values) < 0))
        with self.assertRaises(ValueError):
            rate(EPOCHS[0])
        for n, w in [(302209, 256), (151130, 128)]:
            plan = indices(57, n, w)
            self.assertEqual(plan.shape, (1181, w))
            np.testing.assert_array_equal(np.sort(plan[plan >= 0]), np.arange(n))
            np.testing.assert_array_equal(plan, indices(57, n, w))
            self.assertFalse(np.array_equal(plan, indices(58, n, w)))

    def test_local_selection_constrained_to_19(self):
        from qlk711.anneal import choose

        def record(key, score, te, **kw):
            return dict(
                name=key,
                epoch=36,
                power=kw.get("power", 19),
                complete=kw.get("end", 80) == 80,
                end_s=kw.get("end", 80),
                score=score,
                metrics=dict(te_keV=te),
            )

        options = [
            record("first", 1.0, 0.4),
            record("fails", 0.2, 0.01, end=78),
            record("outside", 1.1, 0.1),
            record("second", 1.0, 0.3),
        ]
        self.assertEqual(choose(options, 1.0), "second")
        with self.assertRaises(ValueError):
            choose(options + [record("wrong", 0.1, 0.02, power=21)], 1.0)

    def test_common_update_for_all_seeds(self):
        from multistep.protocol import CANDIDATES
        from qlk711.refine import SCHEDULES, arms, paired_choice

        def record(seed, arm, i):
            value = 0.5
            if (arm, i) == ("fast8", 40):
                value = 0.05
            if (arm, i) == ("focus2", 80):
                value = 0.2
            score = 1.2 if (seed, arm, i) == (SCHEDULES[2], "fast8", 40) else 0.3
            return dict(
                power=19, update=i, score=score, metrics=dict(te_keV=value), complete=True, end_s=80
            )

        values = {
            (s, a.key, i): record(s, a.key, i) for s in SCHEDULES for a in arms() for i in CANDIDATES
        }
        rows, best, winner = paired_choice(values, 1.0)
        self.assertEqual(len(rows), 4 * len(CANDIDATES))
        self.assertEqual((winner["arm"], winner["update"]), ("focus2", 80))
        self.assertNotEqual(best["fast8"]["update"], 40)
        values[SCHEDULES[1], "focus2", 80].update(complete=False, end_s=70, score=None, metrics={})
        self.assertNotEqual(paired_choice(values, 1.0)[2]["update"], 80)
        values[SCHEDULES[1], "focus2", 80]["power"] = 17
        with self.assertRaises(ValueError):
            paired_choice(values, 1.0)

    def test_resume_ema_and_padding(self):
        import jax
        import jax.numpy as jnp
        import optax

        from qlk711.anneal import MOMENTUM, train_epoch
        from qlk711.flux import Batch

        class Toy:
            def total(self, p, x):
                return p["w"] * x

        data = Batch(jnp.ones((3, 3)), jnp.zeros((3, 3)), jnp.ones((3, 3)), jnp.ones(3))
        params = {"w": jnp.asarray(0.7)}
        tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam())
        state = (params, tx.init(params), params)
        run = train_epoch(Toy())
        ids = jnp.array([[0, 1], [2, -1]])
        once, trace = run(state, data, data, (ids, ids), 0.5, 0.01)
        one, _ = run(state, data, data, (ids[:1], ids[:1]), 0.5, 0.01)
        self.assertAlmostEqual(
            float(one[2]["w"]), float(params["w"] * MOMENTUM + one[0]["w"] * (1 - MOMENTUM)), places=6
        )
        two, _ = run(jax.device_put(jax.device_get(one)), data, data, (ids[1:], ids[1:]), 0.5, 0.01)
        for x, y in zip(jax.tree.leaves(once), jax.tree.leaves(two), strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-8)
        self.assertAlmostEqual(float(trace[0][-1]), float(np.arcsinh(one[0]["w"]) ** 2 / 2), places=6)


@unittest.skipUnless(importlib.util.find_spec("optax"), "requires training lock")
class FullTrajectory(unittest.TestCase):
    def test_evaluation_output_roundtrips_through_the_offline_viewer(self):
        import contextlib
        import io
        from unittest.mock import patch

        from multistep.files import sha, write
        from qlk711 import horizon
        from qlk711.supplement import full_training, linear_profiles

        # Exercise the real forecast writer, including its setup and receipt fields.
        cases = linear_profiles()
        metrics = cases[17].score()[0]
        steps = [
            dict(
                ok=True,
                goal=t,
                stop=t,
                accepted=1,
                dt=[2.0],
                codes=[0],
                inner=[1],
                outer=[1],
                sawtooth=[False],
            )
            for t in range(2, 81, 2)
        ]

        class Sim:
            validation = 19
            scale = cases[17].scales

            def test_reference(self, mw):
                return mw

            def predict(self, params, mw):
                p = cases.get(mw, cases[17])
                meta = dict(power=mw, metrics=p.score()[0], steps=steps, complete=True, end_s=80)
                return meta, p.prediction, p.reference

        with tempfile.TemporaryDirectory() as temp:
            root, extra = Path(temp) / "run", Path(temp) / "whole"
            fit = extra / "fit"
            write(root / "catalog.json", {"primary": True})
            write(fit / "design.json", {"catalog": sha(root / "catalog.json")})
            entries = {}
            for n in ("0", "60"):
                filename = f"params_{n}"
                (fit / filename).write_bytes(n.encode())
                snapshot = dict(file=filename, sha256=sha(fit / filename))
                entries[n] = dict(snapshot=snapshot, metrics=metrics)
            lock = dict(choice=0, design=sha(fit / "design.json"), entries=entries)
            write(fit / "lock.json", lock)
            with (
                patch.object(horizon, "seal_choices", return_value=lock),
                patch.object(horizon, "load", return_value=None),
                patch.object(horizon, "session", return_value=contextlib.nullcontext((None, None, {}))),
                patch.object(horizon, "Physics", return_value=Sim()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                horizon.evaluate(root, extra, "cpu")
            groups = {s: dict(records=[], sets={}) for s in ("resolved", "sharper", "explore")}
            groups["resolved"]["records"].append(metrics)
            data = dict(groups=groups, labels={})
            full_training(root, data, extra)
            self.assertEqual(data["fullModel"], "full.u0")
            self.assertEqual(
                [r["key"] for r in groups["horizon"]["records"]],
                ["full.u0", "full.u60", "analytic.power"],
            )
            for key in ("sharper", "explore"):
                self.assertEqual([r["key"] for r in groups[key]["records"]], ["full.u60"])
            write(root / "catalog.json", {"primary": False})
            with self.assertRaisesRegex(ValueError, "Wrong full-training"):
                full_training(root, data, extra)

    def test_terminal_comparator_does_not_replace_validation_choice(self):
        from qlk711.horizon_export import checkpoint

        lock = {"choice": 0, "entries": {"0": "origin", "60": "last"}}
        self.assertEqual(checkpoint(lock, terminal=True), (60, "last", "terminal"))
        self.assertEqual(checkpoint(lock), (0, "origin", "horizon"))
        del lock["entries"]["60"]
        with self.assertRaisesRegex(ValueError, "validation"):
            checkpoint(lock, terminal=True)
        self.assertEqual(checkpoint(lock), (0, "origin", "horizon"))

    def test_export_refuses_unsealed_run(self):
        from qlk711.horizon_export import package

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, "lock"):
                package(root / "unused", root / "incomplete", root / "destination")
            self.assertFalse((root / "destination").exists())

    def test_local_blocks_preserve_full_gradient_and_quadrature(self):
        import jax
        import jax.numpy as jnp

        from qlk711.flux import Batch, loss_vector
        from qlk711.horizon import blocks, full_local

        class Toy:
            def total(self, p, x):
                return p * x

        for n in (4, 7, 8):
            x = np.arange(n * 3).reshape(n, 3) / 10
            b = Batch(x, np.sin(x), np.maximum(0.2, x), np.linspace(0.5, 1.5, n))
            q = blocks(b, 4)
            net = Toy()
            loss, grad = full_local(net)(jnp.array(0.7), q)
            v, d = jax.value_and_grad(lambda p: loss_vector(net, p, b).mean())(jnp.array(0.7))
            np.testing.assert_allclose([loss, grad], [v, d], rtol=1e-5, atol=1e-8)

    def test_all_forty_states_contribute_to_gradient(self):
        import jax
        import jax.numpy as jnp

        from qlk711.horizon import functions

        class Toy:
            scale = jnp.ones(3)
            weight = jnp.array([0.2, 0.8])

            def _free(self, p, mw, initial):
                def advance(y, _):
                    y = y + p * mw
                    return y, y

                _, out = jax.lax.scan(advance, initial, None, length=40)
                return True, 80.0, out

        grad, _ = functions(Toy())
        x = jnp.zeros((2, 3))
        (v, _), g = grad(0.5, 2.0, x, jnp.zeros((40, 2, 3)))
        self.assertAlmostEqual(float(v), float(np.mean(np.arange(1, 41) ** 2)), places=3)
        self.assertAlmostEqual(float(g), float(v) * 4, places=2)

    def test_rule_keeps_validation_budget_and_can_retain_initial_weights(self):
        from qlk711.horizon import CHECKS, N, rate, select

        rows = [
            {
                "power": 19,
                "update": n,
                "complete": True,
                "end_s": 80,
                "score": 0.2 + n * 0.001,
                "metrics": {"te_keV": 0.1 - n * 0.001},
            }
            for n in CHECKS
        ]
        self.assertEqual(select(rows), 0)
        rows[2]["score"] = 0.198
        self.assertEqual(select(rows), 10)
        rows[2]["power"] = 17
        with self.assertRaises(ValueError):
            select(rows)
        self.assertTrue(np.all(np.diff([rate(n) for n in range(1, N + 1)]) < 0))


if __name__ == "__main__":
    unittest.main()
