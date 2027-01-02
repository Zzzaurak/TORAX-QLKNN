"""Recompute portable physical comparisons without the live TORAX runtime."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from four import audit_windows as a
from four import conditional as c
from four import conditional_nn as nn
from four import control_window as cw
from four import revisit
from four import window_export as export
from multistep.files import table
from multistep.metrics import UNITS


class AuditWindows(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(201)
        self.rho = np.arange(25) * 0.04 + 0.02
        self.v = np.linspace(0.08, 1, 25)
        self.w = a.weights(self.rho, self.v)

    def test_names_and_inventory(self):
        self.assertEqual(c.CASES, a.CASES)
        self.assertEqual(nn.CAPS, a.CAPS)
        self.assertEqual(sum(len(x) for x in a.SOURCES.values()), 45)
        self.assertEqual(tuple(f"{key}-{n}" for key, n in cw.SLOTS), a.SLOTS)
        for values, cap in product(a.SOURCES.values(), a.CAPS):
            for m in values:
                self.assertEqual(
                    a.prediction_name("control_22", m, cap), nn.label("control", 22, m, cap)
                )

    def test_motion_with_stationary_fields(self):
        x = np.ones((25, 3))
        y = x * 2
        x[:, 1:] = 0
        y[:, 2] = 0
        row = {
            name: dict(
                zip(("signal", "move", "error", "ratio", "projection", "cosine"), s, strict=True)
            )
            for name, s in zip(
                a.FIELDS,
                (
                    ("2", "1", "1", ".5", ".5", "1"),
                    ("2", "0", "2", "1", "0", ""),
                    ("0", "0", "0", "", "", ""),
                ),
                strict=True,
            )
        }
        a.motion(row, x, y, self.w)
        row["te"]["projection"] = "1"
        with self.assertRaises(ValueError):
            a.motion(row, x, y, self.w)

    def test_full_grid_sensitivity(self):
        source = {}
        for n in [64, 128]:
            source[n] = {
                "t": np.linspace(22.0, 24.0, n + 1),
                "y": np.broadcast_to(UNITS, (n + 1, 25, 3)).copy(),
                "volume": np.broadcast_to(self.v, (n + 1, 25)),
                "rho": self.rho,
                "weight": self.w,
            }
        source[64]["y"][16, -1, 1] = 1.08
        baseline = {
            k: str(v) for k, v in c.refinement(source[64], source[128], source[64]).items()
        }
        self.assertEqual(baseline["passed"], "False")
        z = {}
        export.geometry(z, "", source[64])
        for n, trial in source.items():
            export.save_series(z, str(n), trial)
        args = [a.path(z, str(n), 22, n) for n in source]
        a.mesh(baseline, *args, self.v, self.w)
        baseline["end_ne"] = "1"
        with self.assertRaises(ValueError):
            a.mesh(baseline, *args, self.v, self.w)
        z["64_t"][3] += 0.01
        with self.assertRaises(AssertionError):
            a.path(z, "64", 22, 64)

    def test_projection(self):
        keys = ("u64-10", "a244-10", "u64-30", "a244-30", "a244")
        states = {k: (None, self.rng.random((1, 25, 3))) for k in keys}
        for k in keys:
            states[k][1][:, :, 2] = 2
        ref = {}
        for j, name in enumerate(a.FIELDS):
            values = [states[k][1][-1, :, j] * np.sqrt(self.w) for k in keys]
            for row in cw.decomposition(*values):
                ref[name, row["term"]] = {
                    k: str(v) if v is not None else "" for k, v in row.items()
                }
        a.decompose(states, self.w, ref)
        ref["te", "timing"]["length"] = "0"
        with self.assertRaises(ValueError):
            a.decompose(states, self.w, ref)

    def test_replayed_faces(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            values = []
            scans = []
            summary = []
            for case, level in product(a.ALL, (1, 2)):
                batch = []
                for i in range(1, 42):
                    x = self.rng.random((3, 17))
                    y = x.copy()
                    if i == 4:
                        y[0, 3] += 0.001
                    if i == 8:
                        y[2, 11] += 1.0e-9
                    values.append([x, y])
                    batch.append(
                        dict(
                            case=case,
                            level=level,
                            time_s=82 - 2 * i,
                            repeat_id=i,
                            input_abs=0.0,
                            **revisit.compare(x, y),
                        )
                    )
                scans.extend(batch)
                summary.append(dict(key=f"{case}-{level}", **self.replay_summary(batch)))
            table(root / "repeat.csv", scans)
            table(root / "by_case.csv", summary)
            z = {"spectra": np.array(values)}
            a.repeat(root, z)
            z["spectra"][0, 0] = 0
            with self.assertRaises(ValueError):
                a.repeat(root, z)

    @staticmethod
    def replay_summary(batch):
        from four.revisit_audit import summarize

        return summarize(batch)

    def test_grouping(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            raw = []
            for k in range(5):
                row = {
                    "model": f"reference{k}",
                    "group": "locked",
                    "case": "control",
                    "start": "22",
                    "level": "2",
                    "cap": ".125",
                    "pair_pass": "True",
                    "complete": "True",
                    "calls": str(k + 2),
                    "ti": str(k),
                    "te": "1",
                    "ne": "2",
                }
                raw.append(row)

            def series(k, v, lo, hi):
                return {k: v, k + "_lo": lo, k + "_hi": hi}

            summary = [
                dict(
                    model="reference",
                    case="control",
                    cap=".125",
                    start=22,
                    level=2,
                    pair_pass=True,
                    n=5,
                    ok=5,
                    **series("ti", 2, 0, 4),
                    **series("te", 1, 1, 1),
                    **series("ne", 2, 2, 2),
                    **series("calls", 4, 2, 6),
                )
            ]
            table(root / "means.csv", summary)
            a.grouped_means(root, raw)
            raw[-1]["complete"] = "False"
            with self.assertRaises(ValueError):
                a.grouped_means(root, raw)

    def test_end_to_end_inventory(self):
        from four.conditional_results import pooled

        with TemporaryDirectory() as td:
            folder = Path(td)
            data = {}
            grids = []
            changes = []
            controls = []
            profiles = []
            for case, start in product(a.CASES, (22, 78)):
                label = f"{case}_{start}"
                reference = {}
                for lv in [2, 4]:
                    steps = (32 if start == 22 else 64) * lv
                    t = np.linspace(start, start + 2, steps + 1)
                    y = (1 + (t - start)[:, None, None] / 4) * np.ones((len(t), 25, 3))
                    ref = {
                        "t": t,
                        "y": y * UNITS,
                        "weight": self.w,
                        "rho": self.rho,
                        "volume": np.broadcast_to(self.v, (len(t), 25)),
                    }
                    reference[lv] = ref
                    export.save_series(data, f"{label}_L{lv}", ref)
                    if lv == 2:
                        export.geometry(data, label + "_", ref)
                grids.append(
                    dict(
                        case=case,
                        start=start,
                        level=4,
                        complete=True,
                        **c.refinement(reference[2], reference[4], reference[2]),
                    )
                )
                models = [
                    (k, m, cap) for k, v in a.SOURCES.items() for m, cap in product(v, a.CAPS)
                ]
                for group, m, cap in [*models, ("constant", "constant", 0.0)]:
                    failed = (
                        start == 22 and case == "boundary" and m == "primary1" and cap == 2.0
                    )
                    gap = 0.25 if cap else 0.5
                    if cap and not failed:
                        data[nn.label(case, start, m, cap)] = np.full((25, 3), 1.25)
                    if m in ("reference0", "kr0"):
                        controls.append(
                            {
                                "case": case,
                                "start": start,
                                "model": m,
                                "cap": cap,
                                "peak": 0,
                                "sensitive": False,
                            }
                        )
                    for lv in (2, 4):
                        info = {
                            "model": m,
                            "case": case,
                            "cap": cap,
                            "start": start,
                            "level": lv,
                        }
                        row = dict(
                            **info,
                            end=start + 2,
                            group=group,
                            complete=not failed,
                            calls=1 if cap else 0,
                            pair_pass=True,
                        )
                        if not failed:
                            for field in a.FIELDS:
                                row[field] = gap
                                changes.append(
                                    dict(
                                        **info,
                                        field=field,
                                        last=lv == 4,
                                        checked=True,
                                        designated=field == ("te" if start == 22 else "ne"),
                                        signal=0.5,
                                        move=0.5 - gap,
                                        error=gap,
                                        ratio=2 * gap,
                                        projection=1 - 2 * gap,
                                        cosine=1.0 if cap else None,
                                    )
                                )
                        profiles.append(row)
            from four.freeze import dense_table

            for k, rows in [
                ("physical", grids),
                ("profiles", profiles),
                ("controls", controls),
                ("restart-changes", changes),
                ("means", pooled(profiles)),
            ]:
                dense_table(folder / (k + ".csv"), rows)
            a.forecast(folder, data)
            data["control_22_L2_y"][-1, 8, 0] += 1.0e-4
            with self.assertRaises((AssertionError, ValueError)):
                a.forecast(folder, data)

    def test_control_inventory(self):
        with TemporaryDirectory() as td:
            home = Path(td)
            z = {"rho": self.rho, "volume": self.v}
            trials = []
            state = {}
            profiles = []
            for k in (*a.ANCHORS, *a.SLOTS):
                schedule = k.split("-")[0]
                n = int(schedule[1:])
                if schedule.startswith("u"):
                    t = np.linspace(24, 26, n + 1)
                else:
                    times = [24, 25, 25.5, 26]
                    t = np.r_[
                        np.concatenate(
                            [
                                np.linspace(
                                    times[i], times[i + 1], count * n // 122, endpoint=False
                                )
                                for i, count in enumerate([44, 16, 62])
                            ]
                        ),
                        26.0,
                    ]
                x = np.ones((n + 1, 25, 3))
                x[1:] += self.rng.uniform(-0.1, 0.1, size=(n, 25, 3))
                state[k] = {
                    "t": t,
                    "y": x * UNITS,
                    "weight": self.w,
                    "volume": np.broadcast_to(self.v, x.shape[:2]),
                }
                export.save_series(z, k, state[k])
                if k in a.SLOTS:
                    trials.append(
                        {
                            "complete": True,
                            "schedule": schedule,
                            "chi": k.split("-")[1],
                            "steps": n,
                            "calls": n + 1,
                            "residual": 0,
                        }
                    )
                for ti, j in [(24, 0), (26, -1)]:
                    for h in np.flatnonzero(self.w > 0):
                        profiles.append(
                            dict(
                                key=k,
                                when=ti,
                                index=h,
                                rho=self.rho[h],
                                w=self.w[h],
                                **dict(zip(a.FIELDS, x[j, h], strict=True)),
                            )
                        )
            dist = []
            for key, (t, i), target in product(state, [(24, 0), (26, -1)], a.ANCHORS):
                gap = c.endpoint(state[key]["y"][i], state[target]["y"][i], self.w)
                dist.append(
                    dict(key=key, when=t, target=target, **dict(zip(a.FIELDS, gap, strict=True)))
                )
            checks = [
                dict(
                    coarse=l, fine=h, complete=True, **c.refinement(state[l], state[h], state[l])
                )
                for l, h in a.PAIRS
            ]
            parts = []
            for j, name in enumerate(a.FIELDS):
                values = [
                    state[k]["y"][-1, :, j] * np.sqrt(self.w) / UNITS[j]
                    for k in ("u64-10", "a244-10", "u64-30", "a244-30", "a244")
                ]
                parts.extend(dict(field=name, **x) for x in cw.decomposition(*values))
            for k, rows in [
                ("trials", trials),
                ("profiles", profiles),
                ("distance", dist),
                ("checks", checks),
                ("decomposition", parts),
            ]:
                table(home / (k + ".csv"), rows)
            a.control(home, z)
            z["u64-30_y"][0, 0, 0] = 2
            with self.assertRaises(AssertionError):
                a.control(home, z)
