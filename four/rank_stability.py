"""Minimum change in the target needed to reverse a pair's error ranking.

The realized coarse-to-fine distance sets a *diagnostic* scale. It is not a
confidence interval or assumed bound on the unknown physical discretization error.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.archive import reference
from multistep.files import EX, load_arrays, output, read, sha, write
from multistep.metrics import UNITS, volume_weights
from multistep.protocol import TEST, TIMES, require

from .design import SEEDS
from .efficiency import load_result
from .evaluate import row_key
from .freeze import dense_table, read_lock
from .grouped_transfer import CONTRASTS
from .physical_data import ALL
from .regime_score import cases, load_truth

ENDPOINTS = ("ti", "te", "ne", "ne_76", "ne_80", "te_4", "score")


def measure(old, new, fine, coarse):
    """Use Euclidean coordinates after incorporating the quadrature weights."""
    require(old.shape == new.shape == fine.shape == coarse.shape, "Inconsistent vectors")
    a, b, d = old - fine, new - fine, old - new
    delta = coarse - fine
    norm = lambda u: float(np.linalg.norm(u.ravel()))
    gap = float(np.sum((a + b) * d))
    shift = float(-2 * np.sum(d * delta))
    gap2 = float(np.sum((old - coarse + new - coarse) * d))
    np.testing.assert_allclose(gap + shift, gap2, rtol=1e-11, atol=1e-14)
    pred = norm(d)
    grid = norm(delta)
    radius = abs(gap) / (2 * pred) if pred else None
    return dict(
        old=norm(a),
        new=norm(b),
        coarse_old=norm(old - coarse),
        coarse_new=norm(new - coarse),
        gap=gap,
        coarse_gap=gap2,
        change=shift,
        target_delta=grid,
        pred_delta=pred,
        same_winner=bool(gap * gap2 > 0),
        better_fine=bool(gap > 0),
        better_coarse=bool(gap2 > 0),
        radius=radius,
        ratio=radius / grid if radius is not None and grid else None,
        insensitive_at_grid=bool(radius is not None and radius > grid),
    )


def compare(a, b, fine, coarse, weights, scales, header):
    base = dict(**header, complete=a is not None and b is not None)
    if not base["complete"]:
        return [dict(**base, metric=m) for m in ENDPOINTS]
    require(
        a.shape == b.shape == fine.shape == coarse.shape == (41, 25, 3)
        and np.array_equal(TIMES, np.arange(0, 82, 2)),
        "Unmatched profile",
    )
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-13)
    require(np.all(weights >= 0) and np.all(scales > 0), "Invalid scales")
    fields = []
    data = np.stack([a, b, fine, coarse])
    for name in ENDPOINTS:
        if name == "score":
            q = data[:, 1:] / scales * np.sqrt(weights[None, 1:, :, None] / 120)
        else:
            idx = ("ti", "te", "ne").index(name[:2])
            start = {"ne_76": 38, "ne_80": 40, "te_4": 2}.get(name, 1)
            q = data[:, start:, :, idx] / UNITS[idx] * np.sqrt(weights[None, start:, :] / (41 - start))
        fields.append(dict(**base, metric=name, **measure(*q)))
    return fields


def integration(base, mw, scheme):
    test = base / "test"
    meta = read(test / "done.json")
    sig = sha(base / "validation/lock.json")
    require(meta["lock"] == sig, "Unmatched step choice")
    _, z = load_result(test, scheme, mw, meta["by_case"][f"{scheme}_{mw}"], sig)
    return None if z is None else z["internal_state"][z["targets"]]


def powers(base, dest, quick):
    stats = []
    scales = np.asarray(read(EX / "checks/training_windows.json")["scales"])
    if not quick:
        lock, digest = read_lock(base)
        bank = base / "evaluation"
        done = read(bank / "done.json")
        spec = read(bank / "setup.json")
        require(
            done["setup"] == sha(bank / "setup.json") and spec["choices"] == digest,
            "Missing evaluation",
        )
    for mw in TEST:
        info, fine = reference(mw, coarse=False)
        oldinfo, coarse = reference(mw, coarse=True)
        w = volume_weights(info["rho"], info["volume_m3"])
        np.testing.assert_allclose(w, volume_weights(oldinfo["rho"], oldinfo["volume_m3"]), rtol=1e-12)

        def evaluate(a, b, old, new, rule, seed):
            stats.extend(
                compare(
                    a,
                    b,
                    fine,
                    coarse,
                    w,
                    scales,
                    dict(case=mw, rule=rule, old_model=old, new_model=new, seed=seed),
                )
            )

        steps = {
            k: integration(base / "fansteps", mw, k) for k in ("resolved", "short", "speed4", "double3")
        }
        for a, b in (
            ("resolved", "short"),
            ("resolved", "speed4"),
            ("short", "speed4"),
            ("short", "double3"),
        ):
            evaluate(steps[a], steps[b], a, b, "timing", 0)
        head = base / "runtime"
        proof = read(head / "done.json")
        for name in ("resolved", "short"):
            y = []
            for group in ("base", "head"):
                fp = head / f"{group}_{mw}_{name}.npz"
                require(sha(fp) == proof["profiles"][fp.stem], "Local branch profile binding")
                z = load_arrays(fp)
                y.append(z["internal_state"][z["targets"]])
            evaluate(*y, "original", "krtail01", name, 0)
        if quick:
            continue
        for seed in SEEDS:

            def trained(choice):
                tag = row_key(*choice, seed)
                run = bank / tag
                rec = read(run / f"{mw}.json")
                require(
                    sha(run / "complete.json") == done["models"][tag]
                    and sha(run / f"{mw}.json") == read(run / "complete.json")["records"][str(mw)]
                    and sha(run / f"{mw}.npz") == rec["data"],
                    "Wrong rollout",
                )
                if not rec["complete"]:
                    return None
                z = load_arrays(run / f"{mw}.npz")
                np.testing.assert_array_equal(z["reference"], fine)
                return z["prediction"]

            a = trained(lock["choices"]["reference"])
            for label in ("primary", "electron", "density", "native"):
                evaluate(a, trained(lock["choices"][label]), "reference", label, "resolved", seed)
            for choice in spec["keys"]:
                if choice[2] == 120:
                    name = choice[0] + "-" + choice[1]
                    evaluate(a, trained(choice), "reference", name, "resolved", seed)
    file = dest / ("pilot.csv" if quick else "scan.csv")
    dense_table(file, stats)
    print(file.name, len(stats))


def regimes(base, folders, dest):
    table = {}
    proof = {}
    for folder in folders:
        for header, v, digest in cases(folder):
            case = header["case"]
            key = (case, header["model"], header["method"])
            require(key not in table, "Repeated external label")
            table[key] = None if v is None else v["internal_state"][v["targets"]]
            require(proof.setdefault(case, digest) == digest, "Case configuration changed")
    stats = []
    for case in ALL:
        a, b = [load_truth(base / "physical", case, i) for i in (1, 2)]
        np.testing.assert_allclose(a.weights, b.weights, rtol=1e-12)
        require(b.source["setup"] == proof[case], "Changed external truth")
        for rule in ("resolved", "short"):

            def pair(old, new, seed):
                stats.extend(
                    compare(
                        table[case, old, rule],
                        table[case, new, rule],
                        b.anchors,
                        a.anchors,
                        b.weights,
                        b.scales,
                        dict(
                            case=case,
                            rule=rule,
                            old_model=old if not seed else old[:-1],
                            new_model=new if not seed else new[:-1],
                            seed=seed,
                        ),
                    )
                )

            for new, old in CONTRASTS:
                for i, seed in enumerate(SEEDS):
                    pair(old + str(i), new + str(i), seed)
            pair("original", "krtail01", 0)
            pair("warm", "original", 0)
    file = dest / "external.csv"
    dense_table(file, stats)
    print(file.name, len(stats))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--quick", action="store_true")
    cli.add_argument("--regimes", nargs="+", type=Path)
    args = cli.parse_args()
    dest = output(args.dest)
    if args.regimes:
        regimes(args.base, args.regimes, dest)
    else:
        powers(args.base, dest, args.quick)
    key = "external" if args.regimes else ("pilot" if args.quick else "scan")
    write(dest / (key + ".json"), dict(code=sha(Path(__file__)), table=sha(dest / (key + ".csv"))))
