"""NumPy-only checks for the five matched orders, their means and masked profile predictions."""

from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from qlk711.point import predict

    from .audit_series import FIELDS, POWERS, SCENARIOS, digest, errors, need
else:
    from audit_series import FIELDS, POWERS, SCENARIOS, digest, errors, need
    from weights.point import predict

ORDERS = tuple(20261210 + i * 101 for i in range(5))
CELLS = tuple(
    "-".join(c)
    for c in product(("original", "deployed"), ("old", "mix"), ("mean", "pcgrad"))
)
INDIVIDUAL = tuple(f"{k}-{s}" for k, s in product(CELLS, ORDERS))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arrays(file):
    with np.load(file, allow_pickle=False) as z:
        return dict(z)


def rows(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def expected(physical):
    for level in (1, 2):
        for c in POWERS:
            for name in INDIVIDUAL:
                yield c, "member", name, level, 80
            for name, role in product(CELLS, ("mean", "native")):
                yield c, role, name, level, 80
        if physical:
            for c, name, stop in product(SCENARIOS, CELLS, (4, 80)):
                yield c, "mean", name, level, stop


def model_check(root):
    info = read(root / "verified/audit.json")
    spec = read(root / "weights/models.json")
    need(
        set(info["models"]) == set(INDIVIDUAL) and set(spec["models"]) == set(CELLS),
        "Expected 40 and eight models",
    )
    example = arrays(root / "weights/example.npz")
    need(
        spec["example"] == digest(root / "weights/example.npz")
        and spec["license"] == digest(root / "weights/LICENSE-fusion_surrogates"),
        "Changed example or license",
    )
    for k in CELLS:
        item = spec["models"][k]
        members = []
        for s, h in zip(ORDERS, item["inputs"], strict=True):
            name = f"{k}-{s}"
            p = root / "members" / (name + ".npz")
            stamp = info["models"][name]["snapshot"]
            need(
                stamp["file"] == "p120.npz"
                and stamp["variant"] == "mlp"
                and h == digest(p) == stamp["sha256"],
                "Member hash",
            )
            members.append(arrays(p))
        simple = root / "weights" / (k + ".npz")
        need(
            item["native"] == digest(root / "weights" / (k + ".qlknn"))
            and item["numpy"] == digest(simple),
            "Mean model hash",
        )
        m = arrays(simple)
        need(
            str(m["digest"]) == item["snapshot"]["sha256"]
            and str(m["variant"]) == "mlp",
            "Mean model metadata",
        )
        keys = members[0].keys()
        need(
            sum(v.size for v in members[0].values()) == 73823
            and all(x.keys() == keys for x in members),
            "Weight count",
        )
        for field in keys:
            group = np.stack([x[field] for x in members])
            need(
                group.dtype == np.float64 and np.isfinite(group).all(),
                "Invalid parameters",
            )
            np.testing.assert_array_equal(m[field], group.mean(axis=0))
        _, totals = predict(m, example["X"])
        np.testing.assert_allclose(totals, example[k], rtol=1.0e-10, atol=1.0e-9)
    for fp in ("training.csv", "controls.csv", "updates.csv"):
        need(
            digest(root / "verified" / fp) == info["files"][fp],
            "Training audit changed",
        )
    orders = {}
    counts = dict.fromkeys(INDIVIDUAL, 0)
    for r in rows(root / "verified/updates.csv"):
        name = r["model"]
        counts[name] += 1
        need(
            int(r["update"]) == counts[name] and name.endswith("-" + r["seed"]),
            "Invalid update order",
        )
        token = (r["seed"], r["update"])
        value = (int(r["power"]), int(r["start"]))
        need(
            orders.setdefault(token, value) == value
            and value[0] in (18, 20, 22)
            and value[1] in range(0, 78, 2),
            "Unexpected training origin",
        )
    need(
        set(counts.values()) == {120} and len(orders) == 600,
        "Missing paired training steps",
    )
    controls = rows(root / "verified/controls.csv")
    need(
        {r["model"] for r in controls}
        == {k for k in INDIVIDUAL if k.startswith("original-") and "-mean-" in k}
        and len(controls) == 10,
        "Missing control replay",
    )
    print(
        "Reconstructed eight parameter means from 40 members. Matched 4,800 training origins."
    )
    print(
        "Exact replays",
        sum(x["strict"] == "True" for x in controls),
        "numerical replays",
        sum(x["numeric"] == "True" for x in controls),
        "of",
        len(controls),
    )


def summary_check(root, book):
    groups = rows(root / "groups.csv")
    need(len(groups) == 160, "Group totals")
    keys = set()
    for row in groups:
        j = int(row["level"])
        group, mode, case = row["model"], row["mode"], row["sample"]
        roles = {"native": "native", "individual": "member"}
        role = roles[mode]
        models = [group] if mode == "native" else [group + "-" + str(s) for s in ORDERS]
        powers = ("17", "21", "23") if case == "repeat" else (case,)
        selected = [book[c, role, name, j, 80] for c, name in product(powers, models)]
        ok = sum(x is not None for x in selected)
        need(
            (ok, len(selected)) == (int(row["complete"]), int(row["expected"])),
            "Incomplete group totals",
        )
        token = (j, case, group, mode)
        need(token not in keys, "Repeated group")
        keys.add(token)
        if ok == len(selected):
            for k in FIELDS:
                np.testing.assert_allclose(
                    float(row[k]),
                    np.mean([d[k] for d in selected]),
                    rtol=1.0e-9,
                    atol=1.0e-11,
                )
        else:
            need(not any(row.get(k) for k in FIELDS), "Invalid partial mean")


def verify(root):
    manifest = read(root / "manifest.json")
    for k, h in manifest["files"].items():
        file = root / k
        need(
            file.resolve().is_relative_to(root.resolve())
            and not file.is_symlink()
            and file.is_file()
            and digest(file) == h,
            "Unexpected or changed file " + k,
        )
    info = read(root / "scores.json")
    need(
        manifest["files"]["verified/audit.json"] == info["inputs"]["training"]
        and manifest["files"]["weights/models.json"] == info["inputs"]["models"]
        and all(manifest["files"][f] == h for f, h in info["files"].items()),
        "Archive identity",
    )
    model_check(root)
    book = {}
    wanted = set(expected(info["physical"]))
    refs = {}
    max_gap = 0.0
    count = 0
    last = None
    forecast = None
    forecasts = set()
    for row in rows(root / "scores.csv"):
        c, name, role = row["case"], row["model"], row["kind"]
        j, stop = int(row["level"]), int(row["end"])
        key = c, role, name, j, stop
        need(key in wanted and key not in book, "Unmatched observation")
        group = "-".join((row["training"], row["pre"], row["method"]))
        need(
            group == row["group"]
            and group in CELLS
            and (
                name == group + "-" + row["seed"]
                if role == "member"
                else name == group and not row["seed"]
            ),
            "Incorrect model or seed",
        )
        fp = f"forecasts/{c}-{role}-{name}-128.npz"
        if row["complete"] != "True":
            need(
                row["complete"] == "False" and fp not in manifest["files"],
                "Failure flags",
            )
            book[key] = None
            continue
        if c not in refs:
            refs = {c: {n: arrays(root / f"reference/{c}-{n}.npz") for n in (1, 2)}}
        if fp != last:
            forecast = arrays(root / fp)
            last = fp
            forecasts.add(fp)
        need(
            fp in manifest["files"] and f"reference/{c}-{j}.npz" in manifest["files"],
            "Unindexed trajectory",
        )
        need(len(forecast["t"]) == int(row["calls"]) + 1, "Step accounting")
        t = forecast["t"]
        caps = np.where(t[:-1] < 2 - 1.0e-8, 1 / 64, 1.0)
        need(np.all(np.diff(t) <= caps + 1.0e-8), "Inference cap exceeded")
        result = errors(refs[c][j], forecast, stop, True)
        for k, v in result.items():
            need(np.isfinite(float(row[k])) and np.isfinite(v), "Invalid error")
            max_gap = max(max_gap, abs(float(row[k]) - v))
        book[key] = result
        count += 1
    need(
        book.keys() == wanted
        and len(book) == info["rows"]
        and len(book) - count == info["failed"]
        and max_gap < 1.0e-10,
        "Wrong coverage or error",
    )
    need(
        forecasts == {k for k in manifest["files"] if k.startswith("forecasts/")},
        "Unexpected trajectory",
    )
    summary_check(root, book)
    print(
        "Verified",
        len(forecasts),
        "predictions and",
        count,
        "score records. Failures",
        info["failed"],
        "maximum absolute difference",
        max_gap,
    )


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
