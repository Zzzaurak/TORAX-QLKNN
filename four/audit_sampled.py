"""Audit the paired sampled-flux scores with stored predictions and NumPy only."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_dispatch as a
else:
    import audit_dispatch as a

CHECK = a.need
POWERS = (17, 21, 23)
MODELS = ("avgA", "NoneOld", "NoneMix", "OldOld", "OldMix", "MixOld", "MixMix")
FIELDS = ("ti", "te", "ne")
LATER = ("quarter", "half", "one", "two")
TAGS = ("archive", "independent")
TARGETS = ("published", *TAGS)


def scores(y, w):
    CHECK(
        y.shape == (41, 16, 3)
        and w.shape == (41, 16)
        and w.min() > 0
        and np.isfinite(y).all(),
        "Score region",
    )
    np.testing.assert_allclose(w.sum(axis=1), 1.0, rtol=0, atol=1.0e-11)
    sq = np.sum(y[1:] ** 2 * w[1:, :, None], axis=1)
    return {
        s: float(v) for s, v in zip(FIELDS, np.sqrt(np.mean(sq, axis=0)), strict=True)
    }


def profile_gap(x, y, w):
    CHECK(x.shape == y.shape and min(x.min(), y.min()) > 0, "Profiles")
    gap = y - x
    h = scores(gap, w)
    s = np.sqrt((gap[1:, :, 1] ** 2 * w[1:]).sum(axis=1))
    return {
        **h,
        "peak_time": (int(s.argmax()) + 1) * 2 if s.max() else 0,
        "peak_te": float(s.max()),
    }


def raw_predictions(mw, clock, other):
    for order, scheme, method in itertools.product(
        range(5), ("regular", "compact"), ("a", "d")
    ):
        yield (
            ("primary", method, scheme, order),
            clock[f"o{order}_{mw}_{scheme}_free_{method}"],
        )
    for name, limit in itertools.product(MODELS, LATER):
        yield ("average", name, limit, -1), other[f"raw_{name}_{limit}_{mw}"]


def combined(rows):
    out = []
    keys = sorted({tuple(r[k] for k in ("group", "name", "setting")) for r in rows})
    CHECK(len(keys) == 32, "Comparison count")
    for family, model, mode in keys:
        cases = [
            r
            for r in rows
            if (r["group"], r["name"], r["setting"]) == (family, model, mode)
        ]
        counts = range(5) if family == "primary" else [-1]
        expected = set(itertools.product(POWERS, counts))
        CHECK(
            len(expected) == len(cases)
            and expected == {(r["mw"], r["order"]) for r in cases},
            "Incomplete inputs",
        )
        out.append(
            {
                "group": family,
                "name": model,
                "setting": mode,
                "paths": len(cases),
                **{
                    key: float(np.mean([r[key] for r in cases]))
                    for key in (
                        "published_te",
                        "archive_te",
                        "independent_te",
                        "delta_te",
                    )
                },
                "largest": max(abs(r["delta_te"]) for r in cases),
            }
        )
    for label in TARGETS:
        for r in out:
            g = [
                p
                for p in out
                if p["group"] == r["group"]
                and (p["group"] == "average" or p["setting"] == r["setting"])
            ]
            r["rank_" + label] = 1 + sum(p[label + "_te"] < r[label + "_te"] for p in g)
    return out


def verify(folder, write=False):
    results = folder.parent
    snapshot = results / "snapshot-coverage"
    clock = results / "common-clock"
    other = results / "later_calibration"
    report = a.read(folder / "evidence.json")
    CHECK(
        report["arrays"] == a.digest(folder / "profiles.npz")
        and report["samples"] == a.digest(snapshot / "manifest.json")
        and report["common"] == a.digest(clock / "manifest.json")
        and report["calibration"] == a.digest(other / "proof.json"),
        "Unbound dependence",
    )
    CHECK(
        a.read(clock / "manifest.json")["paths"] == a.digest(clock / "paths.npz")
        and a.read(other / "proof.json")["files"]["profiles.npz"]
        == a.digest(other / "profiles.npz")
        and a.read(snapshot / "manifest.json")["record"]
        == a.digest(snapshot / "evidence.json")
        and a.read(snapshot / "evidence.json")["arrays"]
        == a.digest(snapshot / "snapshots.npz"),
        "Profile mismatch",
    )

    def get(p):
        with np.load(p, allow_pickle=False) as f:
            return dict(f)

    control = get(clock / "paths.npz")
    raw = get(other / "profiles.npz")
    values = get(folder / "profiles.npz")
    scans = get(snapshot / "snapshots.npz")
    CHECK(
        set(values) == {f"{t}_{m}" for t, m in itertools.product(TAGS, POWERS)},
        "Unexpected reference inventory",
    )
    rows = []
    profiles = []
    for mw in POWERS:
        spec = report["versions"][str(mw)]
        idx = mw - 17
        changed = (
            np.flatnonzero(
                np.any(scans["flux"][idx] != scans["target"][idx], axis=(1, 2))
            )
            * 2
        ).tolist()
        CHECK(
            spec["plan"]["snapshot"] == report["samples"]
            and spec["plan"]["power"] == mw
            and spec["plan"]["changed"] == changed,
            "Different intervention",
        )
        np.testing.assert_array_equal(
            scans["counts"][idx, :, 3:], np.ones((41, 272), dtype=np.int64)
        )
        runs = spec["done"]["runs"]
        ref = {
            "published": raw[f"y_{mw}_2"],
            **{tag: values[f"{tag}_{mw}"] for tag in TAGS},
        }
        w = raw[f"w_{mw}_2"]
        np.testing.assert_allclose(
            ref["published"], control[f"target_{mw}_fine"], atol=1.0e-12, rtol=1.0e-10
        )
        np.testing.assert_allclose(
            w, control[f"target_{mw}_fine_weight"], atol=1.0e-12, rtol=1.0e-10
        )
        for tag, start in zip(TAGS, ("published", "archive"), strict=True):
            z = runs[tag]
            CHECK(
                z["steps"] == runs["archive"]["steps"] > 40
                and 0 <= z["residual"] <= 1.0e-8,
                "Pair metadata",
            )
            np.testing.assert_allclose(
                ref[tag][0], ref["published"][0], rtol=1.0e-10, atol=1.0e-11
            )
            profiles.append(
                {
                    "mw": mw,
                    "base": start,
                    "run": tag,
                    "changed": len(changed) if tag == "independent" else 0,
                    "steps": z["steps"],
                    "residual": z["residual"],
                    "max_relative": z["max_relative"],
                    **profile_gap(ref[start], ref[tag], w),
                }
            )
        for (family, label, mode, order), y in raw_predictions(mw, control, raw):
            np.testing.assert_allclose(
                y[0], ref["published"][0], atol=1.0e-11, rtol=1.0e-10
            )
            CHECK(y.min() > 0, "Negative model")
            s = {name: scores(y - v, w) for name, v in ref.items()}
            change = {
                f"delta_{k}": s["independent"][k] - s["archive"][k] for k in FIELDS
            }
            CHECK(
                all(
                    abs(change["delta_" + k]) <= profiles[-1][k] + 1.0e-12
                    for k in FIELDS
                ),
                "RMSE change inconsistent with perturbation",
            )
            rows.append(
                {
                    "group": family,
                    "name": label,
                    "setting": mode,
                    "mw": mw,
                    "order": order,
                    **{
                        name + "_" + k: s[name][k]
                        for name, k in itertools.product(TARGETS, FIELDS)
                    },
                    **change,
                }
            )
    summary = combined(rows)
    a.finish(
        folder,
        __file__,
        {"pairs": profiles, "scores": rows, "means": summary},
        write,
        [
            Path(__file__).with_name(k)
            for k in ("audit_rank_repeat.py", "audit_dispatch.py")
        ],
    )
    print("Paired 80 s", len(profiles), "replays for", len(rows), "raw predictions")
    print(
        "Maximum absolute Te shift",
        max(abs(r["delta_te"]) for r in rows),
        "changes to rank",
        sum(r["rank_archive"] != r["rank_independent"] for r in summary),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    verify(args.folder, args.write)
