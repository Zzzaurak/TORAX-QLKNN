"""Paired diagnostics. Compute per-power RMSE before averaging, retain MSE for attribution.

Requires the locked catalog, completed forecast audits, and (optionally) the
previous study. The tables distinguish solver changes, weight changes, and
variation under different joint-training sample orders.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from multistep.archive import cross_check, reference
from multistep.files import EX, output, read, sha, table, write
from multistep.metrics import Profiles, volume_weights
from multistep.protocol import SEED, TEST, require

from .audit import checked, decompose
from .inspector import archived_comparisons
from .schemes import SCHEMES


def radial(pr):
    """Report the scored band and, separately, the center and the unscored radial cells."""
    x = pr.prediction[1:, :, 1]
    y = pr.reference[1:, :, 1]
    v = pr.volume_m3[1:]
    w = volume_weights(pr.rho, pr.volume_m3)[1:]
    mse = (x - y) ** 2
    r = pr.rho
    inner = r < 0.25
    all_core = r < 0.90
    band = all_core & ~inner

    def masked(selected):
        weights = v[:, selected]
        return np.sqrt(np.mean(np.sum(weights * mse[:, selected], axis=1) / weights.sum(1)))

    rmse = masked(band)
    np.testing.assert_allclose(rmse, pr.score()[0]["te_keV"], rtol=1e-12)
    scale = np.sqrt(np.sum(w * y**2, axis=1).mean())
    peak = np.max(np.abs(x - y)[:, band])
    item = dict(
        te_reference_rms=scale,
        te_nrmse_pct=100 * rmse / scale,
        te_mae=np.sum(w * abs(x - y), axis=1).mean(),
        te_max_abs=peak,
        te_inner_unscored=masked(inner),
        te_axis=np.sqrt(mse[:, 0].mean()),
        te_to_pedestal=masked(all_core),
        te_all=masked(np.ones_like(band)),
        te_first_mse_contribution=np.sum(w[0] * mse[0]) / len(w),
        te_mse=rmse**2,
        te_rest_mse_contribution=np.sum(w[1:] * mse[1:]) / len(w),
    )
    np.testing.assert_allclose(
        item["te_first_mse_contribution"] + item["te_rest_mse_contribution"], item["te_mse"]
    )
    profile = [
        dict(
            rho=radius,
            scored=bool(band[i]),
            rmse=np.sqrt(mse[:, i].mean()),
            bias=np.mean(x[:, i] - y[:, i]),
            first=x[0, i] - y[0, i],
            after=np.sqrt(mse[1:, i].mean()),
            contribution=np.mean(w[:, i] * mse[:, i]),
        )
        for i, radius in enumerate(pr.rho)
    ]
    np.testing.assert_allclose(sum(v["contribution"] for v in profile), rmse**2)
    return item, profile


def paired(baseline, new):
    """Positive numbers indicate reduced error versus the baseline."""
    diff = lambda key: baseline[key] - new[key]
    out = dict(
        te_gain=diff("te_keV"),
        te_gain_pct=100 * diff("te_keV") / baseline["te_keV"],
        score_gain=diff("score"),
        score_gain_pct=100 * diff("score") / baseline["score"],
        te_mse_gain=diff("te_mse"),
        delta_first=diff("te_first_mse_contribution"),
        delta_after=diff("te_rest_mse_contribution"),
        ti_gain=diff("ti_keV"),
        ne_gain=diff("ne_1e19_m3"),
        axis_gain=diff("te_axis"),
        later_gain=diff("te_late"),
        te_after_gain=diff("te_after_first"),
        Ti_score_gain=diff("Ti_contrib"),
        Te_score_gain=diff("Te_contrib"),
        ne_score_gain=diff("ne_contrib"),
    )
    np.testing.assert_allclose(
        out["te_mse_gain"], out["delta_first"] + out["delta_after"], rtol=1e-10, atol=1e-14
    )
    np.testing.assert_allclose(
        out["score_gain"],
        sum(out[k + "_score_gain"] for k in ("Ti", "Te", "ne")),
        rtol=1e-10,
        atol=1e-14,
    )
    return out


def seed_summary(registry, stats):
    seeds = sorted(int(k.removeprefix("seed_")) for k in registry["receipts"] if k.startswith("seed_"))
    require(len(seeds) == 2, "Expected two extra paired schedules")
    series = []
    for scheme, initial, prefix in (("main", "matrix", "seed"), ("resolved", "resolved", "resolved")):
        methods = sorted(
            {
                k.split(".")[1]
                for setting, k in stats
                if setting == scheme and k.startswith(f"{prefix}_{seeds[0]}.") and k.endswith(".score")
            }
        )
        for key in methods:
            if key.startswith("focus_"):
                source = "focus." + key.removeprefix("focus_")
            elif key.startswith("structures_"):
                source = "structures." + key.removeprefix("structures_")
            else:
                source = f"{initial}.{key}"
            for obj in ("score", "te"):
                names = [f"{source}.{obj}", *(f"{prefix}_{s}.{key}.{obj}" for s in seeds)]
                series.append((scheme, key, obj, names))
        fixed = [registry["fixed"].get(f"{prefix}_{seed}") for seed in seeds]
        if all(fixed):
            main = "selected.guarded" if scheme == "main" else "resolved.guarded"
            series.append((scheme, "guarded", "fixed", [main, *(f["key"] for f in fixed)]))
    detail, summary = [], []
    for setting, key, rule, names in series:
        rows = []
        for seed, name in zip((SEED, *seeds), names, strict=True):
            if (setting, name) not in stats:
                continue
            s = stats[setting, name]
            val = registry["entries"][name]
            r = dict(
                scheme=setting,
                method=key,
                rule=rule,
                seed=seed,
                name=name,
                update=val["update"],
                val_score=val["metrics"]["score"],
                val_te=val["metrics"]["te_keV"],
                score=s["score"],
                te_keV=s["te_keV"],
                after=s["te_after_first"],
                late=s["te_late"],
            )
            rows.append(r)
            detail.append(r)
        if len(rows) == 3:
            info = dict(scheme=setting, method=key, rule=rule)
            for field in ("te_keV", "score", "after", "late"):
                z = [r[field] for r in rows]
                for tag, num in (
                    ("mean", np.mean(z)),
                    ("sd", np.std(z, ddof=1)),
                    ("min", min(z)),
                    ("max", max(z)),
                ):
                    info[f"{field}_{tag}"] = num
            summary.append(info)
    by_key = {(r["method"], r["seed"], r["rule"]): r for r in detail if r["scheme"] == "main"}
    pairs = []
    for k in (2, 4, 8):
        for other in ("multi", "scheduled", "equal"):
            for rule in ("score", "te"):
                for seed in (SEED, *seeds):
                    a = by_key.get((f"single{k}", seed, rule))
                    b = by_key.get((f"{other}{k}", seed, rule))
                    if a and b:
                        pairs.append(
                            dict(
                                steps=k,
                                method=other,
                                seed=seed,
                                rule=rule,
                                te_gain=a["te_keV"] - b["te_keV"],
                                score_gain=a["score"] - b["score"],
                                late_gain=a["late"] - b["late"],
                                after_gain=a["after"] - b["after"],
                            )
                        )
    return detail, summary, pairs


def collect(root, dest, prior=None, legacy=None):
    paths = read(root / "catalog.json")
    summary = {}
    values = {}
    radii = []
    cases = []
    traces = []

    def retain(scheme, name, mw, pr):
        cross_check(pr)
        parts, times = decompose(pr)
        extra, where = radial(pr)
        keys = dict(scheme=scheme, name=name, power=mw)
        vals = dict(**pr.score()[0], **parts, **extra)
        cases.append(dict(**keys, **vals))
        radii.extend(dict(**keys, **r) for r in where)
        traces.extend(dict(**keys, **t) for t in times)
        values[scheme, name, mw] = vals

    for scheme in SCHEMES:
        store = root / "report" / scheme
        audit = read(store / "verified.json")
        require(
            audit["catalog"] == sha(root / "catalog.json")
            and sha(store / "summary.csv") == audit["csv"]["summary.csv"],
            "Unverified summary",
        )
        records, all_runs, _ = checked(root, scheme)
        with (store / "summary.csv").open() as h:
            info = {r["name"]: r for r in csv.DictReader(h)}
        for name in records:
            if info[name]["complete"] != "3":
                continue
            for mw in TEST:
                retain(scheme, name, mw, all_runs[name, mw][0])
            np.testing.assert_allclose(
                np.mean([values[scheme, name, p]["te_keV"] for p in TEST]),
                float(info[name]["te_keV"]),
                rtol=1e-11,
            )
        for (key, mw), pr in archived_comparisons(root, scheme, prior, legacy).items():
            retain(scheme, key, mw, pr)
    scales = np.array(read(EX / "checks/training_windows.json")["scales"])
    for mw in TEST:
        grid, y = reference(mw)
        other, z = reference(mw, coarse=True)
        for k in grid:
            np.testing.assert_array_equal(grid[k], other[k])
        pr = Profiles(mw, **grid, scales=scales, prediction=z, reference=y)
        retain("reference", "coarse_fine", mw, pr)
    for scheme, name in sorted({(s, k) for s, k, mw in values}):
        group = [values[scheme, name, p] for p in TEST]
        summary[scheme, name] = {k: float(np.mean([r[k] for r in group])) for k in group[0]}
    pairs = []
    for scheme, name in summary:
        if scheme == "reference":
            continue
        against = [
            (scheme, s)
            for s in (
                "legacy.previous",
                "legacy.published",
                "warm.A",
                "warm.B",
                "warm.local",
                "longfit.guarded",
            )
        ]
        if scheme != "main":
            against.append(("main", name))
            against.append(("main", "legacy.previous"))
        for a, b in against:
            if (a, b) == (scheme, name) or (a, b) not in summary:
                continue
            for p in (*TEST, "mean"):
                base = summary[a, b] if p == "mean" else values[a, b, p]
                new = summary[scheme, name] if p == "mean" else values[scheme, name, p]
                pairs.append(
                    dict(scheme=scheme, name=name, base_scheme=a, base=b, power=p, **paired(base, new))
                )
    detail, sd, contrasts = seed_summary(paths, summary)
    groups = dict(
        summary=[dict(scheme=s, name=n, **v) for (s, n), v in summary.items()],
        by_power=cases,
        radii=radii,
        frames=traces,
        contrasts=pairs,
        seeds=detail,
        spread=sd,
        paired_seeds=contrasts,
    )
    for key, rows in groups.items():
        table(dest / (key + ".csv"), rows)
    write(
        dest / "verified.json",
        dict(
            code=sha(Path(__file__)),
            catalog=sha(root / "catalog.json"),
            rows={k: len(z) for k, z in groups.items()},
            files={k: sha(dest / (k + ".csv")) for k in groups},
        ),
    )
    print("COMPARED", len(summary), "settings and models", len(detail), "replicate rows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--legacy-replays", type=Path)
    args = cli.parse_args()
    collect(args.root.resolve(), output(args.dest), args.prior, args.legacy_replays)
