"""Design, objective and numerical-controller tests, independent of the simulation environment."""

import unittest

import numpy as np

from four.balance import balance, cosine, initial, surgery
from four.design import SEEDS, TRAIN, WINDOWS, distribution, mask, plan, sample
from four.integrators import SCHEMES, State, controller, work
from four.metrics import dense, detail, pooled
from four.regimes import CASES, physical, settings, time_grid
from four.steps import select
from multistep.files import EX, REF, read
from multistep.metrics import Profiles
from multistep.protocol import TIMES


class PortableOutcomes(unittest.TestCase):
    def test_exact_metric_order_units_and_unscored_cells(self):
        from four.audit_outcomes import scores

        x = np.zeros((41, 25, 3))
        x[1:, 6] = [3, 4, 5e19]
        x[1:, 0] = [900, 900, 900e19]
        w = np.zeros((41, 25))
        w[:, 6] = 1.0
        scales = np.array([3, 4, 5e19])
        np.testing.assert_allclose(scores(x, scales, w), [1.0, 3.0, 4.0, 5.0])
        x[0, 16, 1] += 1
        with self.assertRaises(ValueError):
            scores(x, scales, w)

    def test_both_guards_precede_minimizing_the_score(self):
        from itertools import product

        from four.audit_outcomes import METHODS, SAMPLERS, SEEDS, STEPS, pick

        grid = {k: [2, 1, 1, 1] for k in product(SAMPLERS, METHODS, STEPS, SEEDS)}
        for s in SEEDS:
            grid["B", "mean", 20, s] = [0.7, 1, 1.1, 1]
            grid["C", "pcgrad", 40, s] = [0.6, 1, 0.8, 1.1]
            grid["D", "pcgrad", 60, s] = [0.9, 2, 0.8, 1]
        base, result, count = pick(grid)
        self.assertEqual(base, ("A", "mean", 120))
        self.assertEqual(result, ("D", "pcgrad", 60))
        self.assertEqual(count, 292)
        grid.pop(("A", "mean", 0, SEEDS[0]))
        with self.assertRaises(ValueError):
            pick(grid)


class OrderDispersion(unittest.TestCase):
    def test_subsets_act_on_profiles_before_rmse(self):
        from four.order_spread import subset_errors

        # Each ±2 member has RMSE 2, each ±1 member has RMSE 1.
        r = np.repeat(np.arange(-2, 3, dtype=float)[:, None, None, None], 3, axis=3)
        groups, center, variance = subset_errors(r, [[1.0]])
        self.assertEqual([len(subsets) for subsets, _ in groups], [5, 10, 10, 5, 1])
        np.testing.assert_array_equal(center, 0.0)
        np.testing.assert_array_equal(variance, 2.0)
        np.testing.assert_allclose(groups[0][1].mean(axis=0), 1.2)
        np.testing.assert_allclose(groups[1][1][0], 1.5)
        np.testing.assert_array_equal(groups[-1][1], 0.0)

    def test_unequal_volumes_and_time_means(self):
        from four.order_spread import subset_errors

        x = np.zeros((5, 2, 3, 3))
        x[:, 0, 2, 1] = 7.0
        x[:, 1, 1, 1] = np.arange(5)
        w = np.array([[0.5, 0.5, 0.0], [0.6, 0.4, 0.0]])
        groups, center, variance = subset_errors(x, w)
        np.testing.assert_allclose(center[:, 1], [0, 1.6])
        np.testing.assert_allclose(variance[:, 1], [0, 0.8])
        np.testing.assert_allclose(groups[-1][1][0, 1], np.sqrt(0.8))
        np.testing.assert_allclose(
            groups[1][1][:, 1] ** 2,
            [0.2 * ((i + j) / 2) ** 2 for i in range(5) for j in range(i + 1, 5)],
        )
        with self.assertRaises(ValueError):
            subset_errors(x[:4], w)
        with self.assertRaises(ValueError):
            subset_errors(x, 1 - w)
        x[0, 0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            subset_errors(x, w)


class DensityEnd(unittest.TestCase):
    def test_shorter_horizon_is_scored_on_each_series(self):
        from four.endpoints import endpoints

        values = np.arange(1, 41, dtype=float)

        def rms(x):
            return float(np.sqrt(np.mean(x**2)))

        row = dict(
            ne_1e19_m3=rms(values),
            ne_76_80=rms(values[-3:]),
            ne_80=values[-1],
            ne_2_68=rms(values[:34]),
        )
        v = endpoints(row)
        for t in (68, 74, 78, 80):
            self.assertAlmostEqual(v[t], rms(values[: t // 2]))
        with self.assertRaises(ValueError):
            endpoints(dict(row, ne_80=500.0))


class NumericArchive(unittest.TestCase):
    def test_interval_failure_is_retained_at_the_next_clean_endpoint(self):
        from four.audit_dataset import intervals

        def sample(n):
            return {
                "t": np.linspace(0, 4, n),
                "volume": np.ones((n, 25)),
                "indices": np.array([0, n // 2, n - 1]),
                "y": np.ones((n, 25, 3)),
            }

        a, b = sample(5), sample(9)
        a["y"][1, :, 1] *= 1.03
        rows = intervals("control", a, b)
        self.assertEqual(rows[0]["channel"], "te")
        self.assertAlmostEqual(rows[0]["peak"], 0.03)
        self.assertFalse(rows[0]["pass_interval"])
        self.assertTrue(rows[1]["pass_interval"])
        self.assertFalse(rows[1]["pass_to_here"])

    def test_flux_and_state_have_their_own_spectrum_indices(self):
        from four.audit_dataset import training

        x = np.zeros((4, 17, 10))
        y = np.ones((4, 17, 3))
        t = np.array([0.0, 0.5, 1.0, 2.0])
        iq = np.array([0, 3])
        face = np.arange(26) / 25
        number = np.array([1, 2, 4, 5])
        v = dict(
            x=x,
            y=y,
            t=t,
            anchors=iq,
            rho=face[7:24],
            spectrum=number,
            weight=np.array([0.125, 0.25, 0.375, 0.25]),
        )
        ref = dict(t=t, indices=iq, x=x[iq], flux=y[iq], rho_face=face, spectrum=number[iq])
        self.assertEqual(training(v, ref), 68)
        ref["spectrum"][-1] -= 1
        with self.assertRaises(AssertionError):
            training(v, ref)


class LocalIntegration(unittest.TestCase):
    def test_cap_only_changes_inside_declared_interval(self):
        from four.midpoint import LocalRefinement, compare

        def advance(s, h):
            return State(None, s.t + h, s.profiles.copy(), 2, 1)

        for name in ("resolved", "short"):
            basic = SCHEMES[name]
            path = LocalRefinement("fixed", basic.start)
            self.assertEqual(
                [path.fixed(t) for t in [0, 2, 13, 14, 27.9, 28, 78]],
                [basic.start, 2, 2, 0.125, 0.125, 2, 2],
            )
            s = State(None, 0.0, np.ones((25, 3)))
            a, b = (
                controller(s, advance, q, np.full(25, 1 / 25), np.ones(3)) for q in (basic, path)
            )
            self.assertEqual(compare(a, b), 0.0)
            self.assertEqual(len(b["calls"]) - len(a["calls"]), 105)
            b["internal_state"][b["targets"][7], 2, 0] += 0.5
            with self.assertRaises(ValueError):
                compare(a, b)


class RankReplay(unittest.TestCase):
    def test_reverse_scan_preserves_original_rank_at_the_boundary(self):
        from four.revisit import ranks_at

        records = [{"index": 4, "ranks": 12}, {"index": 11, "ranks": 6}]
        self.assertEqual(ranks_at([12, 11, 7, 5, 4, 0], 6, records), [6, 12, 12, 12, 6, 6])
        self.assertEqual(ranks_at([10, 7], 6, []), [6, 6])
        with self.assertRaises(ValueError):
            ranks_at([14, 8], 6, records[::-1])
        with self.assertRaises(ValueError):
            ranks_at([1, 0], 6, [{"index": 1, "ranks": 0}])


class InputDistance(unittest.TestCase):
    def test_same_time_and_face_differ_from_free_nearest_neighbor(self):
        from four.input_support import closest, tree

        query = np.zeros((2, 17, 10))
        s = np.ones(10)
        s[1] = 2.0
        first = np.zeros_like(query)
        first[:, :, 1] = 6.0
        first[0, 0, 1] = 0.0
        second = np.zeros_like(query)
        second[:, :, 2] = 2.5
        library = np.stack((first, second))
        d, delta = closest(query, library, s)
        self.assertEqual(d[0, 0], 0.0)
        self.assertEqual(d[0, 1], 2.5)
        self.assertEqual(d[1, 0], 2.5)
        np.testing.assert_allclose(d**2, np.sum(delta**2, axis=-1))
        nn = tree(library, s)
        np.testing.assert_array_equal(nn.query(query / s, workers=1)[0], np.zeros((2, 17)))
        with self.assertRaises(ValueError):
            closest(query, library, np.zeros_like(s))
        with self.assertRaises(ValueError):
            closest(query, library[:, :1], s)


class PhysicalCross(unittest.TestCase):
    def test_effects_average_only_the_matching_orders(self):
        from four.design import SAMPLERS, STRATEGIES
        from four.factor_windows import summarize

        cell = {
            (a, b, s): {"te": 10.0 + i + 0.5 * (a == "C") - 1.5 * (b == "pcgrad")}
            for a in SAMPLERS
            for b in STRATEGIES
            for i, s in enumerate(SEEDS)
        }
        cells, compared = summarize(cell, ("te",))
        self.assertEqual((len(cells), len(compared)), (42, 53))
        table = {r["candidate"]: r for r in compared}
        self.assertAlmostEqual(table["C"]["difference"], 0.5)
        self.assertAlmostEqual(table["pcgrad"]["difference"], -1.5)
        self.assertAlmostEqual(table["C-pcgrad"]["difference"], -1.0)
        self.assertEqual(table["C-pcgrad"]["wins"], 5)
        key = ("C", "pcgrad", SEEDS[2])
        cell[key] = None
        _, partial = summarize(cell, ("te",))
        self.assertEqual(
            {r["candidate"] for r in partial if not r["complete"]}, {"C", "pcgrad", "C-pcgrad"}
        )
        del cell[key]
        with self.assertRaises(ValueError):
            summarize(cell, ("te",))


class Contributions(unittest.TestCase):
    def test_additivity_and_removing_one_frame_without_refitting(self):
        from four.contributions import breakdown

        a = np.zeros((5, 4, 40, 3))
        b = np.zeros_like(a)
        a[..., 0, 1] = 40
        b[..., -1, 1] = 10
        a[..., :, 2] = 9
        x, y, by_time, removed = breakdown(a, b)
        np.testing.assert_allclose(by_time.sum(axis=-2), x - y)
        np.testing.assert_array_equal(by_time[..., 0], 0)
        np.testing.assert_allclose(by_time[..., 0, 1], 2 / 3)
        np.testing.assert_allclose(by_time[..., -1, 1], -1 / 6)
        np.testing.assert_allclose(removed[..., 0, 1], -np.sqrt(10 / 39))
        np.testing.assert_allclose(removed[..., -1, 1], np.sqrt(40 / 39))
        np.testing.assert_allclose(removed[..., 2], 3)
        for v in (a[..., :-1, :], -a, np.full_like(a, np.nan)):
            with self.assertRaises(ValueError):
                breakdown(a, v)

    def test_each_power_is_rooted_before_averaging(self):
        from four.contributions import breakdown, summarize

        a = np.zeros((5, 4, 40, 3))
        a[:, 0] = 10000
        a[:, 1] = 1
        a[:, 2] = 9
        a[:, 3] = 25
        bands, times = summarize(breakdown(a, np.zeros_like(a)), {})
        self.assertEqual(len(bands), 15)
        self.assertEqual(len(times), 600)
        self.assertEqual({r["gain"] for r in bands if r["group"] == "test"}, {3.0})
        self.assertEqual({r["gain"] for r in bands if r["group"] == "19"}, {100.0})
        self.assertTrue(all(r["omissions_improve"] == 40 for r in bands))


class NativeReplay(unittest.TestCase):
    def test_binding_preserves_model_and_controller_order(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from four.replay import settings as replay_settings

        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "sample.qlknn"
            model.write_bytes(b"first")
            config = replay_settings(model, [23, 17], ["resolved", "short"])
            self.assertEqual(config["powers"], [23, 17])
            self.assertEqual(config["rules"], ["resolved", "short"])
            self.assertEqual(config["controllers"]["short"]["start"], 1 / 32)
            self.assertEqual(config["controllers"]["resolved"]["start"], 1 / 8)
            self.assertEqual(config["controllers"]["short"]["cap"], 2)
            model.write_bytes(b"second")
            newer = replay_settings(model, [23, 17], ["resolved", "short"])
            self.assertNotEqual(config["model"], newer["model"])
            for powers, rules in (
                ([], ["short"]),
                ([17], []),
                ([24], ["short"]),
                ([17, 17], ["short"]),
                ([17], ["short", "short"]),
                ([19], ["missing"]),
            ):
                with self.subTest(powers=powers, rules=rules), self.assertRaises(ValueError):
                    replay_settings(model, powers, rules)


class Sampling(unittest.TestCase):
    def test_device_replica_requires_equal_protocol_and_every_checkpoint(self):
        from four.cpu_order import check_replica

        a = dict(rate=1.0e-6, env=dict(backend="gpu", device="gpu", x64=True))
        b = dict(rate=1.0e-6, env=dict(backend="cpu", device="cpu", x64=True))
        steps = [dict(update=n, params=1e-13, relative=1e-9) for n in range(0, 121, 20)]
        r = dict(environments=[a["env"], b["env"]], coverage=99, comparisons=steps)
        check_replica(a, b, r)
        with self.assertRaises(ValueError):
            check_replica(a, dict(b, rate=1e-5), r)
        with self.assertRaises(ValueError):
            check_replica(a, b, dict(r, comparisons=steps[:-1]))
        with self.assertRaises(ValueError):
            check_replica(a, dict(b, env=dict(b["env"], x64=False)), r)
        with self.assertRaises(ValueError):
            check_replica(a, b, dict(r, comparisons=[dict(s, params=1e-6) for s in steps]))

    def test_support_and_coverage(self):
        self.assertEqual(len(WINDOWS), 117)
        for seed in SEEDS:
            a = plan(seed)
            self.assertEqual(a["point"].shape, (120, 256))
            self.assertEqual(len(set(map(tuple, a["A"]))), 99)
            self.assertEqual(set(map(tuple, a["B"])), set(map(tuple, WINDOWS)))
            self.assertEqual(a["A"][:, 1].max() + 4, 68)
            for p in TRAIN:
                start = a["D"][a["D"][:, 0] == p, 1]
                labels = start[:, None] + np.array([2, 4])
                np.testing.assert_array_equal(np.bincount(((labels - 1) // 10).ravel()), np.full(8, 10))
            for window in a["D"].reshape(5, 24, 2):
                self.assertEqual(len(set((p, t // 10) for p, t in window)), 24)

    def test_weighted_replications(self):
        a = plan(SEEDS[0])
        loss = np.ones((3, 39))
        for k in ("C", "U", "E"):
            p = distribution(k, loss[0])
            self.assertAlmostEqual(p.sum(), 1)
            self.assertGreater(np.min(p), 0)
            self.assertAlmostEqual(p[-1] / p[0], 3 if k == "C" else 1)
            draws = [sample(k, a, loss, i) for i in range(120)]
            np.testing.assert_array_equal([x[0] for x in draws], a["B"][:, 0])
            self.assertTrue(set((x[0], x[1]) for x in draws).issubset(set(map(tuple, WINDOWS))))
        np.testing.assert_allclose(distribution("E", loss[0]), distribution("U", loss[0]))
        loss[0, 38] = 1e6
        self.assertGreater(distribution("E", loss[0])[-1], 0.65)
        with self.assertRaises(ValueError):
            distribution("E", -loss[0])

    def test_adapter_connectivity(self):
        split, shuffled = mask("heads"), mask("sparse")
        self.assertFalse(np.array_equal(split, shuffled))
        for axis in (0, 1):
            np.testing.assert_array_equal(split.sum(axis), shuffled.sum(axis))
        self.assertFalse(split[:11, [1, 2, 4, 5, 6]].any())
        self.assertFalse(shuffled[:, 7].any())


class Tasks(unittest.TestCase):
    def test_pcgrad_is_vector_projection(self):
        for n in range(15):
            rng = np.random.default_rng(n)
            g = rng.normal(size=(3, 8))
            if n == 0:
                g[0] = 0.0
            order = rng.random((3, 3)).argsort(axis=1)
            actual = g.copy()
            for i in range(3):
                for j in order[i]:
                    if i != j and actual[i] @ g[j] < 0:
                        actual[i] -= (actual[i] @ g[j]) / (g[j] @ g[j]) * g[j]
            m = surgery(g @ g.T, order)
            np.testing.assert_allclose(m @ g, actual, rtol=1e-12, atol=2e-15)
        np.testing.assert_allclose(cosine(np.zeros((3, 3))), np.zeros((3, 3)))

    def test_weighting_separates_local_and_profile_tasks(self):
        for method in ("gradnorm", "uncertainty", "pcgrad", "mean"):
            state = initial()
            norm = np.diag([0.2, 1.0, 2.0, 50.0])
            for i in range(120):
                coef, nxt, proj = balance(
                    method,
                    state,
                    norm,
                    norm,
                    np.array([0.01, 1.0, 10.0]),
                    np.ones(3),
                    np.tile(np.arange(3), (3, 1)),
                )
                self.assertAlmostEqual(coef.sum(), 1.0)
                self.assertTrue((coef > 0.0).all())
                self.assertEqual(nxt["iteration"], i + 1)
                if i == 0:
                    np.testing.assert_allclose(coef, [1 / 3] * 3)
                state = nxt
            if method == "uncertainty":
                self.assertLess(coef[2], coef[0])
            if method == "gradnorm":
                self.assertGreater(coef[2], coef[0])

    def test_conflict_is_detected(self):
        g = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0]])
        self.assertEqual(cosine(g @ g.T)[0, 1], -1.0)
        np.testing.assert_allclose(
            surgery(g @ g.T, np.tile(np.arange(3), (3, 1))) @ g, [[0.0, 0.0], [0.0, 0.0], [0.0, 2.0]]
        )


class ProjectedStep(unittest.TestCase):
    def test_cone_projection(self):
        from four.project import project

        rng = np.random.default_rng(805)
        for i in range(100):
            g = rng.normal(size=(3, 9))
            if i % 4 == 0:
                g[0] = 0
            if i % 7 == 0:
                g[2] = -2 * g[1]
            g *= np.array([1e4, 1, 1e-5])[:, None]
            d = rng.normal(size=9)
            alpha, ratio = project(g @ g.T, g @ d, np.linalg.norm(d))
            final = d + alpha @ g
            self.assertTrue(np.all(g @ final >= -1e-8))
            self.assertGreaterEqual(alpha.min(), -1e-8)
            np.testing.assert_allclose((g @ final) * alpha, 0.0, atol=1e-9)
            self.assertAlmostEqual(ratio, np.linalg.norm(final) / np.linalg.norm(d), places=10)
            self.assertAlmostEqual(final @ (d - final), 0.0, places=9)
        alpha, r = project(np.eye(3), np.array([-2.0, 1.0, -1.0]), np.sqrt(6.0))
        np.testing.assert_allclose(alpha, [2.0, 0.0, 1.0])
        self.assertAlmostEqual(r, 1 / np.sqrt(6.0))


class ScientificControls(unittest.TestCase):
    def test_validation_guard_and_tie_break(self):
        from four.freeze import choose

        def row(group, n, score, te=1.0, ne=1.0, complete=True):
            return dict(
                sampler=group,
                strategy="mean",
                update=n,
                score=score,
                te_keV=te,
                ne_1e19_m3=ne,
                complete=complete,
                power=19,
            )

        items = [
            row("A", 120, 1.0),
            row("B", 120, 0.8, ne=1.1),
            row("E", 120, 0.9),
            row("U", 60, 0.9),
            row("C", 60, 0.9),
            row("D", 120, 0.1, complete=False),
        ]
        selected, by_name = choose(items)
        self.assertEqual(selected["primary"], ("C", "mean", 60))
        self.assertEqual(selected["unrestricted"], ("B", "mean", 120))
        self.assertNotIn("D-mean", by_name)
        with self.assertRaises(ValueError):
            choose([*items, dict(items[0], power=21)])

    def test_two_units_of_replication(self):
        from four.evaluate import average

        rows = [
            dict(sampler="A", strategy="mean", seed=s, update=120, complete=i != 0)
            for i, s in enumerate(SEEDS)
        ]
        self.assertFalse(average(rows)[0]["complete"])
        with self.assertRaises(ValueError):
            average(rows[1:])

    def test_boundary_control(self):
        from four.boundary import alternate, forcing, times

        cfg = read(EX / "configs/baseline.json")
        c = alternate(cfg, "boundary")
        self.assertEqual(c["profile_conditions"]["I_p"], cfg["profile_conditions"]["I_p"])
        data, midpoint = forcing()
        self.assertLess(midpoint, 1e-6)
        for level in (1, 2):
            t = time_grid(level)
            for lo, hi, d in ((0.1, 0.3, data[0]), (0.3, 0.7, data[1])):
                exact = (3 + 6 * t / 80) * (lo + (hi - lo) * t / 80)
                matched = (3 + 7.5 * t / 80) * np.interp(t, times(), list(d.values()))
                np.testing.assert_allclose(matched, exact, rtol=1e-14)
        self.assertEqual(cfg["profile_conditions"]["n_e_right_bc"]["80"], 0.3)

    def test_regime_replacement(self):
        from four.expansion import batches, orders
        from four.physical_data import ALL, EXTERNAL, TRAIN_EXTRA

        self.assertFalse(set(TRAIN_EXTRA) & set(EXTERNAL))
        self.assertEqual(len(set(ALL)), 10)
        for seed in SEEDS:
            q = orders(seed)
            np.testing.assert_array_equal(q["origins"], plan(seed)["D"])
            np.testing.assert_array_equal(q["point"], plan(seed)["point"])
            np.testing.assert_array_equal(np.bincount(q["replaced"] + 1), [60, 12, 12, 12, 12, 12])
            for i in range(5):
                t = q["origins"][q["replaced"] == i, 1]
                self.assertEqual(set(t // 10), set(range(8)))
        a, b = batches(SEEDS[0], 150000, 170000, 128)
        np.testing.assert_array_equal(a[:, :, :64], b[:, :, :64])
        self.assertLess(a.max(), 150000)
        self.assertGreaterEqual(b[:, :, 64:].min(), 150000)
        self.assertLess(b.max(), 320000)

    def test_fortran_mode_and_main_ion(self):
        from four.probe_fortran import fluxes

        z = dict(
            mode=1,
            rho=np.arange(26) / 25.0,
            efi_GB=np.column_stack([np.ones(26), np.full(26, 100.0)]),
            efe_GB=np.full(26, 2.0),
            pfe_GB=np.full(26, -0.5),
        )
        np.testing.assert_array_equal(fluxes(z), np.tile([[1.0], [2.0], [-0.5]], (1, 17)))
        with self.assertRaises(ValueError):
            fluxes(dict(z, mode=2))

    def test_update_covariances(self):
        from four.audit import matrix

        record = dict(full=np.eye(4), trunk=0.8 * np.eye(4), last=0.2 * np.eye(4))
        self.assertEqual(matrix(record)["full_en"], 0)
        with self.assertRaises(ValueError):
            matrix(dict(record, last=2 * np.eye(4)))


class Diagnostics(unittest.TestCase):
    def test_forecast_response_is_an_independent_change(self):
        from four.regime_score import response

        truth = np.full((41, 25, 3), 2.0)
        ref = truth.copy()
        ref[1:, :, 1] += 0.25
        w = np.full((41, 25), 1 / 25)
        same = response(truth + 0.1, ref + 0.1, truth, ref, w)
        self.assertAlmostEqual(same["relative_te"], 0.0)
        self.assertAlmostEqual(same["signal_te"], 0.25)
        self.assertIsNone(same["relative_ti"])
        missed = response(truth, truth, truth, ref, w)
        self.assertAlmostEqual(missed["relative_te"], 1.0)

    def test_refinement_detects_hidden_excursion(self):
        from four.regime_score import pair_quality

        def solution(n):
            t = np.arange(40 * n + 1) * 2 / n
            return dict(
                t_s=t,
                rho=(0.5 + np.arange(25)) / 25,
                volume_m3=np.ones((len(t), 25)),
                anchors=np.arange(0, len(t), n),
                internal_state=np.ones((len(t), 25, 3)),
            )

        x, y = solution(2), solution(4)
        x["internal_state"][5, :, 1] = 1.0125
        r, v = pair_quality("example", x, y)
        self.assertTrue(r["pass_output"])
        self.assertFalse(r["pass_all"])
        self.assertEqual(r["first_exceed"], 5)
        self.assertEqual(sum(not s["passed"] for s in v), 1)
        self.assertAlmostEqual(r["peak_te"], 0.0125)

    def test_sign_flip_and_influence(self):
        from four.evidence import comparison
        from four.influence import contrast, details

        d = comparison([(1.0, 2.0)] * 5)
        q = comparison([(2.0, 3.0)] * 4 + [(10.0, 3.0)])
        self.assertEqual((q["first_four_value"], q["first_four_baseline"]), (2.0, 3.0))
        self.assertEqual((q["first_four_difference"], q["fifth_difference"]), (-1.0, 7.0))
        self.assertGreater(q["difference"], 0.0)
        self.assertEqual(d["flip_fraction"], 2 / 32)
        self.assertEqual(d["wins"], 5)
        self.assertEqual(d["reduction_pct"], 50.0)
        with self.assertRaises(ValueError):
            comparison([(1.0, 2.0)] * 4)
        a = np.ones((3, 40, 3))
        b = a.copy()
        b[-1, 11, 1] = 4.0
        self.assertEqual(contrast(b, a)["peak_fraction"], 1.0)
        self.assertAlmostEqual(details(b)["te_excluding_23_24"], 1.0)

    def test_fixed_program_and_ledger_agree(self):
        from four.fast import expand

        first = State(None, 0.0, np.full((25, 3), 2.0))

        def advance(s, h):
            return State(None, s.t + h, s.profiles / (1 + h * 0.01), 1, 1)

        w = np.ones(25) / 25
        scale = np.ones(3)
        z = controller(first, advance, SCHEMES["short"], w, scale)
        replay = expand(
            first.profiles,
            (40, len(z["calls"]), False, z["internal_state"][1:], z["calls"], z["targets"]),
            w,
            scale,
        )
        for k, x in z.items():
            np.testing.assert_allclose(replay[k], x, rtol=1e-14, atol=1e-15)
        with self.assertRaises(ArithmeticError):
            expand(first.profiles, (2, 3, True, None, None, None), w, scale)

    def test_startup_handoff_and_validation(self):
        from four.onset import candidates, choose_onset, integrate

        rule = candidates()
        self.assertEqual(len(rule), 58)

        def advance(s, h):
            return State(None, s.t + h, s.profiles / (1 + h * 0.05), 1, 1)

        for k in ("flat16", "grow128g1", "move512v4"):
            z = integrate(
                State(None, 0.0, np.ones((25, 3))), advance, rule[k], np.ones(25) / 25, np.ones(3)
            )
            np.testing.assert_array_equal(z["calls"][z["targets"][1] :, 2], np.full(39, 2.0))
        with self.assertRaises(ValueError):
            choose_onset([dict(power=23)])


class Integration(unittest.TestCase):
    def test_nested_real_grids(self):
        coarse, fine = time_grid(1), time_grid(2)
        self.assertEqual(len(coarse), 1992)
        np.testing.assert_array_equal(coarse, fine[::2])
        self.assertTrue(np.isin(TIMES, coarse).all())

    def test_physical_inputs_match(self):
        a = read(REF / "20MW/configuration.json")
        b = read(EX / "configs/baseline.json")
        for label in CASES:
            new = settings(a, label)
            self.assertEqual(physical(new), physical(settings(b, label)))
            if label != "control":
                self.assertNotEqual(physical(new), physical(a))
        h = settings(a, "wave")["sources"]["generic_heat"]["P_total"]
        self.assertAlmostEqual(np.trapezoid(list(h.values()), list(map(float, h))) / 80, 2e7)
        self.assertEqual(a["profile_conditions"]["psi_source"], "geometry")

    def test_causal_controllers(self):
        y = np.ones((25, 3))
        first = State(None, 0.0, y)

        # Backward Euler on a scalar decay has a closed solution.
        def advance(s, h):
            nh = h if s.t >= 2.0 else min(h, 0.0625)
            return State(None, s.t + nh, s.profiles / (1 + (0.08 if s.t < 2 else 0.8) * nh), 2, 1)

        for name in ("resolved", "default", "speed4", "double6", "fine"):
            d = controller(first, advance, SCHEMES[name], np.full(25, 1 / 25), np.ones(3))
            w = work(d)
            self.assertGreaterEqual(w["calls"], w["accepted"])
            if name == "double6":
                self.assertGreater(w["calls"], w["accepted"])
                self.assertGreater(w["rejected"], 0)
                take = d["attempts"][:, 6] == 1
                self.assertLessEqual(np.max(d["attempts"][take, 3:6]), 0.001)
            if name == "resolved":
                self.assertEqual(w["first_steps"], 32)
            np.testing.assert_allclose(d["internal_t"][d["targets"]], TIMES, rtol=0, atol=1.0e-8)

    def test_selection_does_not_use_testing(self):
        item = dict(
            power=19,
            name="a",
            complete=True,
            family="fixed",
            score=1.0,
            te_keV=2.0,
            dense_te=2.0,
            ne_1e19_m3=3.0,
            calls=40,
        )
        self.assertEqual(len(select([item], (50,))), 4)
        self.assertEqual(select([item], (39,)), [])
        with self.assertRaises(ValueError):
            select([dict(item, power=21)])

    def test_restart_cross_term_can_cancel_local_error(self):
        from four.restarts import decompose
        from multistep.metrics import UNITS

        w = np.ones(25) / 25
        target = np.tile(5 * UNITS, (25, 1))
        free = target + np.array([2.0, -1.0, 0.5]) * UNITS
        reset = target + np.array([1.0, -2.0, 1.0]) * UNITS
        result = decompose(free, reset, target, w, np.arange(25) / 25 + 0.02)
        for key in ("ti", "te", "ne"):
            self.assertAlmostEqual(
                result[key + "_free"] ** 2,
                result[key + "_reset"] ** 2 + result[key + "_previous"] ** 2 + result[key + "_cross"],
            )
        self.assertAlmostEqual(result["ne_cross"], -1.0)
        self.assertAlmostEqual(result["te_reset_bias"], -2.0)
        self.assertAlmostEqual(result["ne_free_r066"], 0.5)
        with self.assertRaises(ValueError):
            decompose(free, reset, target, np.r_[-0.1, 0.18, w[2:]], np.arange(25) / 25 + 0.02)

    def test_quad_neural_refinement(self):
        from four.mesh_review import grid
        from four.regime_score import pair_quality
        from four.regimes import time_grid

        def make(level, bias):
            time = time_grid(level)
            a = np.ones((len(time), 25, 3))
            a[1:, :, 1] += bias
            z = dict(internal_t=time, targets=np.searchsorted(time, TIMES), internal_state=a)
            return grid(z, level, np.ones(25), (np.arange(25) + 0.5) / 25)

        stats, blocks = pair_quality("neural", make(2, 0.005), make(4, 0.0))
        self.assertAlmostEqual(stats["peak_te"], 0.005)
        self.assertTrue(stats["pass_all"])
        self.assertEqual(len(blocks), 40)
        self.assertEqual(stats["fine"], 7964)

    def test_heat_particle_exchange_is_channelwise(self):
        from four.channel_results import attribution
        from four.channels import exchange

        network = np.zeros((17, 3))
        flux = np.arange(1.0, 52.0).reshape(17, 3)
        for key in ("NN", "FN", "NF", "FF"):
            combined = exchange(key, network, flux)
            np.testing.assert_array_equal(combined[:, :2], (flux if key[0] == "F" else network)[:, :2])
            np.testing.assert_array_equal(combined[:, 2], (flux if key[1] == "F" else network)[:, 2])
        with self.assertRaises(ValueError):
            exchange("FG", network, flux)
        effects = attribution(dict(NN=0.5, NF=0.1, FN=0.4, FF=0.05))
        self.assertAlmostEqual(effects["particle"], 0.375)
        self.assertAlmostEqual(effects["heat"], 0.075)
        self.assertAlmostEqual(effects["total"], 0.45)
        self.assertAlmostEqual(effects["interaction"], 0.05)
        self.assertEqual(effects["heat_given_N"] + effects["particle_given_F"], effects["total"])

    def test_leave_one_order_cannot_see_its_metric(self):
        from itertools import product

        from four.design import BUDGET, SAMPLERS, SEEDS, STRATEGIES
        from four.order_test import FIELDS, winner

        grid = []
        for a, b, s in product(SAMPLERS, STRATEGIES, SEEDS):
            values = dict.fromkeys(FIELDS, 2.0)
            if a == "D" and b == "mean":
                values = dict.fromkeys(FIELDS, 1.0 if s != SEEDS[-1] else 10.0)
            grid.append(
                dict(sampler=a, strategy=b, seed=s, update=BUDGET, power=19, complete=True, **values)
            )
        self.assertEqual(winner(grid, (BUDGET,), SEEDS)[0], ("A", "gradnorm", BUDGET))
        self.assertEqual(winner(grid, (BUDGET,), SEEDS[:-1])[0], ("D", "mean", BUDGET))
        with self.assertRaises(ValueError):
            winner([*grid, dict(grid[-1], power=23)], (BUDGET,), SEEDS[:-1])
        with self.assertRaises(ValueError):
            winner([*grid, grid[0]], (BUDGET,), SEEDS[:-1])

    def test_staged_transfer_only_reads_released_data(self):
        from four.expansion import CELLS, tasks

        self.assertEqual(tasks("check"), ())
        self.assertEqual(tasks("all"), CELLS)
        self.assertEqual(tasks("early"), (("none", "old"), ("old", "old")))
        self.assertEqual(tasks("windows"), (("none", "mix"), ("old", "mix")))
        self.assertEqual(tasks("flux"), (("mix", "old"), ("mix", "mix")))
        rest = tasks("windows") + tasks("flux")
        self.assertEqual(rest, tasks("rest"))
        self.assertCountEqual(tasks("early") + rest, CELLS)
        with self.assertRaises(ValueError):
            tasks("other")

    def test_transfer_matrix_unique_labels(self):
        from four.design import SAMPLERS, SEEDS, STRATEGIES
        from four.factor import NAMES, RULES, group_effects, tag

        self.assertEqual(len(NAMES) * len(RULES), 10)
        labels = {tag(a, b, s) for a in SAMPLERS for b in STRATEGIES for s in SEEDS}
        self.assertEqual(len(labels), 210)
        self.assertTrue(all(v.isalnum() for v in labels))
        with self.assertRaises(ValueError):
            group_effects([])

    def test_two_ratio_readout_does_not_change_heat(self):
        from four.readout import design, shift
        from qlk711.point import FEATURES, OUTPUTS, TARGETS, TOTALS, predict

        rng = np.random.default_rng(11)
        w = dict(
            variant="mlp",
            input_mean=np.zeros(10),
            input_stddev=np.ones(10),
            target_mean=np.ones(8),
            target_stddev=np.linspace(0.75, 2.0, 8),
            features=FEATURES,
            outputs=OUTPUTS,
            targets=TARGETS,
            totals=TOTALS,
        )
        for k in range(6):
            layer = f"Dense_{k}."
            n = 8 if k == 5 else 133
            w[layer + "kernel"] = rng.normal(size=(10 if k == 0 else 133, n)) * 0.07
            w[layer + "bias"] = rng.normal(size=n) * 0.01
        x = rng.normal(size=(16, 10))
        response, nominal = design(w, x)
        d = rng.normal(size=268) * 0.2
        changed = predict({**w, **shift(w, d)}, x)[1]
        np.testing.assert_array_equal(nominal[:, :2], changed[:, :2])
        np.testing.assert_allclose(changed[:, 2] - nominal[:, 2], response @ d, rtol=1e-10, atol=1e-12)

    def test_readout_guard_excludes_worse_temperature(self):
        from four.readout import INITIAL, select

        old = dict(
            power=19, rule="none", name=INITIAL, complete=True, score=0.1, te_keV=0.5, ne_1e19_m3=0.45
        )
        candidates = [dict(old, name=str(i), rule="all", te_keV=0.6, ne_1e19_m3=0.2) for i in range(23)]
        rows = [old, *candidates, dict(old, rule="late", name="joint", ne_1e19_m3=0.32)]
        self.assertEqual(select(rows)["primary"], "joint")
        self.assertEqual(select(rows)["all"], INITIAL)
        self.assertEqual(select(rows)["end"], INITIAL)
        with self.assertRaises(ValueError):
            select([*rows[:-1], dict(rows[-1], power=21)])

    def test_local_particle_head_is_zero_off_support_and_preserves_heat(self):
        from four.local_head import adjust, correction

        p = dict(
            centers=np.zeros((2, 10)),
            ratio=np.array([[0.2], [0.1]]),
            scales=np.ones(10),
            sigma=0.1,
            gain=0.5,
        )
        x = np.stack([np.zeros(10), np.full(10, 100.0)])
        d = correction(x, p)
        from four.particle_runtime import correction as standalone

        np.testing.assert_array_equal(standalone(x, p), d)
        self.assertEqual(d.shape, (2, 1))
        self.assertAlmostEqual(d[0, 0], 0.15 / 2.1)
        self.assertEqual(d[1, 0], 0.0)
        modes = dict(
            qi_itg=np.array([[2.0], [1.0]]),
            qe_tem=np.array([[1.0], [0.3]]),
            pfe_itg=np.zeros((2, 1)),
            pfe_tem=np.zeros((2, 1)),
            qe_itg=np.ones((2, 1)),
        )
        z = adjust(modes, d)
        for k in ("qi_itg", "qe_tem", "qe_itg"):
            np.testing.assert_array_equal(z[k], modes[k])
        np.testing.assert_allclose(z["pfe_itg"] + z["pfe_tem"], [[3 * 0.15 / 2.1], [0.0]])
        np.testing.assert_array_equal(correction(x, dict(p, gain=0.0)), np.zeros((2, 1)))

    def test_physical_relative_error_depends_on_comparison_state(self):
        from four.local_refine import discrepancy

        v = np.array([[2.0, 1.0], [2.0, 1.0]])
        x = np.ones((2, 2, 3))
        y = x.copy()
        y[0, 1, 2] += np.sqrt(3.0)
        actual = discrepancy(y, x, v)
        np.testing.assert_allclose(actual, [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        self.assertLess(discrepancy(x, y, v)[0, 2], 1.0)
        with self.assertRaises(ValueError):
            discrepancy(y, x[:1], v)

    def test_transfer_compares_only_orders_of_one_case(self):
        from four.grouped_transfer import classify, grouped

        self.assertEqual(classify("prend00"), ("prend00", 0))
        self.assertEqual(classify("krspan11"), ("krspan11", 0))
        self.assertEqual(classify("MixMix3"), ("MixMix", 3))
        items = []
        for case in ("wave", "current"):
            for k, shift in (("OldOld", 0.0), ("MixMix", 0.2)):
                for i in range(5):
                    items.append(
                        dict(
                            case=case,
                            grid="1",
                            method="short",
                            reliable=str(case == "wave"),
                            model=k + str(i),
                            errors=str(1.0 + i - shift),
                        )
                    )
        groups, pairs = grouped(items, ("errors",))
        self.assertEqual(len(pairs), 2)
        self.assertEqual(len(groups), 4)
        self.assertEqual(pairs[0]["wins"], 5)
        self.assertAlmostEqual(pairs[0]["difference"], -0.2)
        self.assertEqual(set(g["partition"] for g in groups), {"added", "held"})
        self.assertFalse(pairs[1]["reliable"])
        with self.assertRaises(ValueError):
            grouped(items[:-1], ("errors",))

    def test_reversal_keeps_each_face_and_training_case_separate(self):
        from four.recheck_head import encode

        xx = np.arange(3060.0).reshape(3, 6, 17, 10)
        y = np.arange(306.0).reshape(3, 6, 17)
        modes = {k: np.zeros((306, 1)) for k in ("qi_itg", "qe_tem", "pfe_itg", "pfe_tem")}
        modes["qi_itg"][:] = 1.0
        scales = np.ones(10)
        ref = encode(xx, y, modes, scales)
        check = encode(xx, y, modes, scales, reverse=True)
        np.testing.assert_array_equal(ref["ratio"].reshape(3, 6, 17), y / 2.0)
        np.testing.assert_array_equal(check["ratio"].reshape(3, 6, 17), y[:, ::-1, :] / 2.0)
        np.testing.assert_array_equal(check["centers"], ref["centers"])
        with self.assertRaises(ValueError):
            encode(xx[:2], y, modes, scales)

    def test_recheck_pairs_hold_apart_the_initial_optimizer_order(self):
        from four.head_results import METRICS, compare
        from four.recheck_head import METHODS, SCOPE

        labels = [f"A{i}{b}" for i in range(5) for b in ("base", "span", "reverse", "tail")]
        labels += [
            f"{k}{b}"
            for k in ("D0", "D1", "D2", "D3", "D4", "full", "average", "eight")
            for b in ("base", "tail")
        ]
        prior = []
        new = []
        for m in labels:
            sample = dict.fromkeys(METRICS, "1.")
            sample.update(complete="True", reliable="True")
            if m == "A0tail":
                sample["te_keV"] = "2."
            for rule in METHODS:
                for power in (19, 17, 21, 23):
                    prior.append(dict(**sample, power=str(power), method=rule, tag=m))
                for case in SCOPE:
                    for grid in (1, 2):
                        new.append(dict(**sample, case=case, method=rule, model=m, grid=grid))
        table, pairs = compare(prior, new)
        self.assertEqual(len(table), 1080)
        historic, old_pairs = compare(prior, [], prior_only=True)
        self.assertEqual(historic, [v for v in table if v["panel"] == "old"])
        self.assertEqual(old_pairs, [v for v in pairs if v["panel"] == "old"])
        with self.assertRaises(ValueError):
            compare(prior, new, prior_only=True)
        x = next(
            v
            for v in pairs
            if v["panel"] == "old"
            and v["case"] == "test"
            and v["metric"] == "te_keV"
            and v["training"] == "A"
            and v["challenger"] == "tail"
            and v["control"] == "base"
        )
        self.assertAlmostEqual(x["difference"], 0.2)
        self.assertAlmostEqual(x["other_delta"], 0.0)

    def test_last_time_can_reverse_mean_rmse(self):
        from four.head_timing import split

        before = np.ones((5, 3, 40))
        before[:, :, -1] = 16.0
        after = np.ones_like(before)
        after[:, :, -2] = 4.0
        stats, curve = split(before, after)
        self.assertEqual((stats["wins"], stats["to78_wins"]), (5, 0))
        self.assertLess(stats["candidate"], stats["baseline"])
        self.assertGreater(stats["to78_candidate"], stats["to78_baseline"])
        self.assertEqual(stats["to74_baseline"], stats["to74_candidate"])
        self.assertAlmostEqual(stats["net"], 12 / 55)
        self.assertAlmostEqual(stats["last"], 15 / 55)
        self.assertAlmostEqual(stats["before_end"], -3 / 55)
        self.assertEqual([v["t"] for v in curve], list(range(2, 81, 2)))
        with self.assertRaises(ValueError):
            split(before[:, :, :39], after[:, :, :39])

    def test_particle_gain_curve_holds_out_all_validation_values(self):
        from four.particle_gain import METHODS, ORDERS, POWERS, scale, summary

        head = dict(gain=np.float64(1.0), sigma=np.float64(0.04), ratio=np.ones((306, 1)))
        self.assertEqual(scale(head, 2)["gain"], 0.5)
        self.assertEqual(head["gain"], 1.0)
        np.testing.assert_array_equal(scale(head, 3)["ratio"], head["ratio"])
        with self.assertRaises(ValueError):
            scale(head, 4)
        fields = (
            "ti_keV",
            "te_keV",
            "ne_1e19_m3",
            "score",
            "ne_to_68",
            "ne_to_74",
            "ne_to_78",
            "ne_76_80",
            "ne_80",
        )
        rows = []
        for m in METHODS:
            for i in ORDERS:
                for power in POWERS:
                    for q in range(5):
                        v = 10 + q if power == 19 else 10 - q
                        rows.append(
                            dict(
                                method=m,
                                order=i,
                                power=power,
                                q=q,
                                complete=True,
                                **dict.fromkeys(fields, v),
                            )
                        )
        data = summary(rows)
        self.assertEqual(len(data), 450)
        self.assertTrue(all(v["wins"] == 5 for v in data if v["subset"] == "test" and v["gain"] > 0))
        self.assertTrue(all(v["wins"] == 0 for v in data if v["subset"] == "val"))
        with self.assertRaises(ValueError):
            summary(rows[:-1])

    def test_flux_audit_distinguishes_weak_channel_from_exact_replay(self):
        from four.revisit import compare

        p = np.ones((3, 17))
        q = p.copy()
        exact = compare(p, q)
        self.assertEqual(exact["exact"], 51)
        self.assertFalse(exact["flagged"])
        q[1, 4] += 8.0e-6
        small = compare(p, q)
        self.assertEqual(small["exact"], 50)
        self.assertFalse(small["strict"])
        self.assertFalse(small["flagged"])
        q[0, 7] += 1.0
        divergent = compare(p, q)
        self.assertTrue(divergent["flagged"])
        self.assertEqual((divergent["channel"], divergent["face"]), ("ion", 14))

    def test_density_contributions(self):
        y = np.ones((41, 25, 3))
        pred = y.copy()
        pred[-3:, :, 2] += 1e19
        p = Profiles(
            19,
            TIMES,
            (np.arange(25) + 0.5) / 25,
            np.ones((41, 25)),
            np.array([1.0, 1.0, 1e19]),
            pred,
            y,
        )
        v = pooled([detail(p)])
        self.assertAlmostEqual(v["ne_tail_share"], 1.0)
        self.assertAlmostEqual(v["ne_last_share"], 1 / 3)
        self.assertAlmostEqual(v["ne_76_80"], 1.0)
        self.assertAlmostEqual(v["ne_1e19_m3"], np.sqrt(0.075))
        self.assertAlmostEqual(dense(TIMES, pred, TIMES, y, p.rho, p.volume_m3)["dense_ne"], 0.25)


class VerifiedIntervals(unittest.TestCase):
    def test_conditional_scope_is_distinct_and_held_out(self):
        from four.conditional_results import read_plans

        for cases in ((), ("width",), ("current", "current")):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                read_plans(None, None, None, cases)

    def test_conditional_grid(self):
        from four import local_refine
        from four.conditional import grid, key, resolution

        for level in (4, 8, 16):
            t = grid(level)
            self.assertTrue(np.all(np.diff(t) > 0))
            np.testing.assert_array_equal(t[:: level // 2], time_grid(2))
            np.testing.assert_equal(
                [sum((t > x) & (t <= x + 2)) for x in (22, 78)], [level * 32, level * 64]
            )
            with resolution(level):
                np.testing.assert_array_equal(t, local_refine.time_grid(4))
            self.assertIs(local_refine.time_grid, time_grid)
        self.assertEqual(key("circular", 22, 4), "circular-22-4")
        with self.assertRaises(ValueError):
            key("density", 22, 4)

    def test_conditional_peak_and_endpoint(self):
        from four.conditional import endpoint, refinement

        volume = np.ones((3, 25))
        w = np.zeros(25)
        w[6:22] = 1 / 16
        y = np.broadcast_to([1.0, 2.0, 1.0e19], (5, 25, 3)).copy()
        a = dict(t=np.arange(3.0), y=y[::2].copy(), volume=volume, weight=w)
        b = dict(t=np.arange(5) * 0.5, y=y)
        self.assertTrue(refinement(a, b, a)["passed"])
        a["y"][1, 1, 1] += 1.0
        r = refinement(a, b, a)
        self.assertFalse(r["passed"])
        self.assertEqual(r["peak_te"], 0.1)
        self.assertEqual(r["when"], 1.0)
        self.assertEqual(r["end_te"], 0.0)
        a["y"][-1, 6, 2] += 1.0e19
        np.testing.assert_allclose(endpoint(a["y"][-1], y[-1], w), [0.0, 0.0, 0.25])

    def test_kernel_gradient(self):
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            self.skipTest("Needs JAX for derivative verification")
        from four.particle_fast import prepare
        from four.particle_runtime import correction

        rng = np.random.default_rng(65)
        head = dict(
            centers=rng.normal(size=(11, 10)),
            scales=rng.uniform(0.8, 2, 10),
            ratio=rng.normal(size=(11, 1)),
            sigma=np.asarray(0.65),
            gain=np.asarray(0.7),
        )
        x = head["centers"][:6] + 0.25 * rng.normal(size=(6, 10))
        d = rng.normal(size=(6, 10))
        h = 1.0e-5
        dy = (correction(x + h * d, head) - correction(x - h * d, head)) / (2 * h)
        dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
        for mat in (True, False):
            val, deriv = jax.jvp(
                prepare(head, matrix=mat),
                (jnp.asarray(x, dtype=dtype),),
                (jnp.asarray(d, dtype=dtype),),
            )
            tol = 1e-8 if jax.config.x64_enabled else 1e-5
            np.testing.assert_allclose(val, correction(x, head), atol=tol, rtol=tol)
            np.testing.assert_allclose(deriv, dy, atol=tol, rtol=tol)


class ElectronCorrection(unittest.TestCase):
    def test_heat_targets(self):
        from four.heat_fit import distance, indices, logratio

        q = np.array([-3.0, 0.0, 9.0, 100.0])
        f = np.array([0.0, 3.0, 9.0, 1.0])
        np.testing.assert_allclose(logratio(q, f), np.log([1.0, 0.5, 1.0, 2.0]))
        p = np.arange(20, dtype=float).reshape(2, 10) / 10
        rho = np.linspace(1, 3, 10)
        np.testing.assert_allclose(
            distance(p, p, rho), (((p[:, None] - p) / rho) ** 2).sum(axis=-1), atol=1e-12
        )
        t = np.array([0.0, 0.02, 0.1, 0.2, 0.5, 2.0, 6.0, 20.0, 57.0, 80.0])
        np.testing.assert_array_equal(indices(t, None, np.arange(len(t))), [1, 3, 4, 6, 7, 9])

    def test_independent_heat_modes(self):
        from four.heat import HEAT_KEYS, adjust

        names = ("qi_itg", "qi_tem", "qe_itg", "qe_tem", "qe_etg", "pfe_itg", "pfe_tem", "gamma_max")
        x = {k: np.asarray([i + 1.0]) for i, k in enumerate(names)}
        y = adjust(x, np.log(1.6), 0.0)
        for k in names:
            np.testing.assert_allclose(y[k], x[k] * (1.6 if k in HEAT_KEYS else 1.0))
        z = adjust(x, np.log(1.6), 0.3)
        np.testing.assert_allclose(z["pfe_tem"] - x["pfe_tem"], 0.3 * x["qe_tem"])

    def test_electron_validation_guard(self):
        from four.heat import PARTICLE, PLANS, decision

        rows = []
        for group in PARTICLE:
            for k in PLANS:
                rows.append(
                    dict(
                        heat=k,
                        particle=group,
                        scheme="resolved",
                        power=19,
                        complete=True,
                        count=306,
                        te_keV={"early": 0.05, "mix": 0.04}.get(k, 0.06),
                        ne_1e19_m3=0.3 if k == "mix" and group == "kr0" else 0.03,
                        score=0.0003,
                    )
                )
        d = decision(rows, "span")
        self.assertEqual((d["safe0"], d["safe1"], d["free0"]), ("early", "mix", "mix"))
        rows[0]["power"] = 17
        with self.assertRaises(ValueError):
            decision(rows, "span")

    def test_masked_frozen_operator(self):
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            self.skipTest("Needs JAX for derivative verification")
        from four.heat import compact, operation
        from four.local_head import correction

        rng = np.random.default_rng(12)
        h = dict(
            centers=rng.normal(size=(11, 10)),
            scales=rng.uniform(0.8, 2, 10),
            ratio=rng.normal(size=(11, 1)),
            sigma=np.asarray(0.65),
            gain=np.asarray(0.6),
        )
        x = h["centers"][:7] + 0.1
        d = rng.normal(size=x.shape)
        r = compact(h, 20)
        v = operation()
        u, g = jax.jvp(lambda a: v(a, r), (jnp.asarray(x),), (jnp.asarray(d),))
        tol = 1e-8 if jax.config.x64_enabled else 1.0e-5
        np.testing.assert_allclose(u, correction(x, h), atol=tol, rtol=tol)
        np.testing.assert_allclose(
            g,
            (correction(x + 1.0e-5 * d, h) - correction(x - 1.0e-5 * d, h)) / 2.0e-5,
            atol=tol,
            rtol=tol,
        )


class Interventions(unittest.TestCase):
    def test_whole_volume_and_scoring_annulus_differ(self):
        from four.channel_fine import adjacent

        rho = (np.arange(25) + 0.5) * 0.04
        vol = np.ones((41, 25))
        a = np.full((129, 25, 3), 10.0)
        b = np.full((257, 25, 3), 10.0)
        a[64, 0, 0] = 11.0
        a[-1, 10, 1] = 10.4
        check = adjacent(a, b, rho, vol)
        self.assertFalse(check["passes"])
        self.assertAlmostEqual(check["peak"], 0.02)
        self.assertAlmostEqual(check["when"], 79.0)
        self.assertAlmostEqual(check["ti_max"], 0.0)
        self.assertAlmostEqual(check["te_end"], 0.1)


class RankingSensitivity(unittest.TestCase):
    def test_least_target_displacement_and_its_direction(self):
        from four.rank_stability import measure

        a, b = np.array([0.0, 0.0]), np.array([2.0, 0.0])
        fine = np.array([1.2, 4.0])
        q = measure(a, b, fine, np.array([0.8, 4.0]))
        self.assertTrue(q["better_fine"])
        self.assertFalse(q["better_coarse"])
        self.assertAlmostEqual(q["radius"], 0.2)
        self.assertAlmostEqual(q["ratio"], 0.5)
        self.assertAlmostEqual(q["gap"] + q["change"], q["coarse_gap"])
        stable = measure(a, b, fine, fine + np.array([0.0, 0.11]))
        self.assertTrue(stable["insensitive_at_grid"])
        self.assertAlmostEqual(stable["change"], 0.0)
        self.assertIsNone(measure(b, b, fine, a)["radius"])

    def test_normalization_of_stability_scores(self):
        from four.rank_stability import compare
        from multistep.metrics import score

        a = np.zeros((41, 25, 3))
        b = a.copy()
        a[1:, 7:9, 1] = 1.0
        a[-1, :, 2] = 1.0e19
        b[:10, :, 0] = 0.7
        w = np.zeros((41, 25))
        w[:, 6:22] = 1 / 16
        scales = np.array([2, 2, 1.0e19])
        items = {v["metric"]: v for v in compare(a, b, b, a, w, scales, {})}
        actual = score((a - b)[1:], scales, w[1:])[0]
        self.assertAlmostEqual(items["score"]["old"] ** 2, actual["score"])
        self.assertAlmostEqual(items["te"]["old"], actual["te_keV"])
        self.assertAlmostEqual(items["ne"]["old"], actual["ne_1e19_m3"])
        self.assertAlmostEqual(items["ne_80"]["old"], 1.0)
        self.assertAlmostEqual(items["ne_76"]["old"], np.sqrt(1 / 3))
        self.assertAlmostEqual(items["score"]["ratio"], 0.5)


class SharedCompute(unittest.TestCase):
    def test_partitioned_scores_cannot_overlap_with_final_check(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from four.workers import ownership, subset

        labels = list(range(41))
        parts = [subset(labels, (i, 3)) for i in range(1, 4)]
        self.assertEqual(sum(map(len, parts)), len(labels))
        self.assertEqual(set().union(*parts), set(labels))
        self.assertEqual(subset(labels, None), labels)
        with self.assertRaises(ValueError):
            subset(labels, (0, 3))
        with self.assertRaises(ValueError):
            subset(labels, (1, 42))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ownership(root, (1, 3)), ownership(root, (2, 3)):
                with self.assertRaises(BlockingIOError), ownership(root, None):
                    pass
                with self.assertRaises(BlockingIOError), ownership(root, (1, 3)):
                    pass
                with self.assertRaises(ValueError), ownership(root, (3, 4)):
                    pass
            with ownership(root, None):
                with self.assertRaises(BlockingIOError), ownership(root, (2, 3)):
                    pass

    def test_bounded_batches_finish_with_full_recheck(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from four.evaluate import batch

        names = list("ABCD")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(batch(names, root, "proof", None), (names, True))
            self.assertEqual(batch(names, root, "proof", 2), (["A", "B"], False))
            for k in "AC":
                (root / k).mkdir()
                (root / k / "proof").touch()
            self.assertEqual(batch(names, root, "proof", 1), (["B"], False))
            self.assertEqual(batch(names, root, "proof", 2), (names, True))
            with self.assertRaises(ValueError):
                batch(names, root, "proof", 0)


class RankLedger(unittest.TestCase):
    def test_input_guard_and_portable_diagnostic(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from four.resume_pool import replay_check
        from multistep.files import save_arrays

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            spectra = root / "spectra"
            spectra.mkdir()
            data = {f"key_{i}": np.ones(26) for i in range(19)}
            data.update(
                rho=np.arange(26) * 0.04,
                mode=1,
                elapsed=1.0,
                efi_GB=np.ones((26, 2)),
                efe_GB=np.ones(26),
                pfe_GB=np.ones(26),
            )
            save_arrays(spectra / "call00004.npz", **data)
            data["efe_GB"][8] += 1.0e-3
            save_arrays(spectra / "call00006.npz", **data)
            result = json.loads(json.dumps(replay_check(root, 4, 6)))
            self.assertEqual((result["face"], result["exact"]), (8, 50))
            self.assertTrue(result["flagged"])
            data["key_1"][7] += 1.0e-4
            save_arrays(spectra / "call00006.npz", **data)
            with self.assertRaises(AssertionError):
                replay_check(root, 4, 6)


class CommonHorizon(unittest.TestCase):
    def test_physical_order_pairs_remain_separate_by_horizon_and_grid(self):
        from four.portion_tables import summarize

        tests = [
            dict(
                model=f"A{i}{tag}",
                rule="short",
                level="2",
                case="circular",
                end=str(t),
                n=str(t // 2),
                pass_all="",
                te=str(t + i + delta),
            )
            for t in (4, 18)
            for tag, delta in (("base", 1), ("tail", 0))
            for i in range(5)
        ]
        grouped, paired = summarize(tests, ("te", "te_24"), (4, 18), (2,))
        self.assertEqual(len(grouped), 4)
        self.assertEqual(len(paired), 2)
        self.assertEqual([p["wins"] for p in paired], [5, 5])
        self.assertEqual([p["mesh"] for p in paired], ["unchecked", "unchecked"])
        self.assertEqual([p["value"] for p in paired], [6.0, 20.0])
        with self.assertRaises(ValueError):
            summarize(tests[:-1], ("te",), (4, 18), (2,))
        with self.assertRaises(ValueError):
            summarize(tests, ("te",), (4, 18), (1, 2))

    def test_no_initial_frame_or_unobserved_tail(self):
        from four.portion_results import accuracy, local_scores, weights

        rho = (np.arange(25) + 0.5) / 25
        vol = np.ones((3, 25))
        w = weights(rho, vol)
        target = np.zeros((3, 25, 3))
        p = target.copy()
        p[0] = 1.0e10
        p[2, 6:22, 1] = 0.2
        a = accuracy(p, target, w, np.ones(3))
        self.assertAlmostEqual(a["te"], 0.2 / np.sqrt(2.0))
        self.assertAlmostEqual(a["te_end"], 0.2)
        self.assertAlmostEqual(a["te_after_2"], 0.2)
        self.assertNotIn("ne_76_80", a)
        self.assertNotIn("te_24", a)
        self.assertAlmostEqual(a["score"], 0.2**2 / 6)
        with self.assertRaises(ValueError):
            accuracy(p[:1], target, w, np.ones(3))
        scale = np.arange(1.0, 52.0).reshape(17, 3)
        flux = np.tile(scale, (2, 1))
        row = local_scores(np.zeros_like(flux), flux, scale)
        self.assertAlmostEqual(row["loss"], np.arcsinh(1.0) ** 2)
        self.assertEqual(row["rows"], 34)
        with self.assertRaises(ValueError):
            local_scores(flux[:-1], flux[:-1], scale)

    def test_bad_regime_horizon(self):
        from four.portion import identifier

        self.assertEqual(identifier("circular", 2, 18), "circular-2-to-18")
        with self.assertRaises(ValueError):
            identifier("control", 2, 17)
        with self.assertRaises(ValueError):
            identifier("missing", 2, 80)


if __name__ == "__main__":
    unittest.main()
