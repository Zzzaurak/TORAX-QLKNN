"""Recompute the per-scan comparisons and the prespecified static controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from . import audit_dispatch as counter
else:
    import audit_dispatch as counter

need = counter.need
read = counter.read
digest = counter.digest
TIMES = tuple(range(0, 81, 2))
MW = tuple(range(17, 24))
SHAPES = {**counter.SHAPES, **counter.COUNTS}
FIELDS = ("ion", "electron", "particle")


def discrepancy(y, label):
    need(
        y.shape == label.shape == (3, 17)
        and np.isfinite(y).all()
        and np.isfinite(label).all(),
        "Invalid input",
    )
    ab = abs(y - label)
    rel = np.linalg.norm(ab, axis=1) / np.maximum(
        1.0e-30, np.linalg.norm(label, axis=1)
    )
    return {
        "exact": bool(np.array_equal(y, label)),
        "close": bool(np.allclose(y, label, rtol=1.0e-7, atol=1.0e-9)),
        "changed_values": int(np.count_nonzero(ab)),
        "changed_faces": " ".join(
            str(i + 7) for i in np.flatnonzero(np.any(ab > 0, axis=0))
        ),
        "relative": float(rel.max()),
        "flagged": bool(rel.max() > 1.0e-4),
        **{name: float(rel[i]) for i, name in enumerate(FIELDS)},
        **{name + "_abs": float(ab[i].max()) for i, name in enumerate(FIELDS)},
    }


def run(folder, write=False):
    plan = read(folder / "plan.json")
    obs = read(folder / "evidence.json")
    need(
        obs["plan"] == digest(folder / "plan.json")
        and obs["arrays"] == digest(folder / "snapshots.npz"),
        "Broken binding",
    )
    need(
        plan["ranks"] == 6
        and plan["times"] == list(TIMES)
        and plan["powers"] == list(MW)
        and plan["states"]["checked"]
        == plan["states"]["identical_sha256"]
        == plan["scans"]
        == 287
        and len(plan["source"]) == 15
        and set(plan["inputs"]) == set(obs["checks"]) == set(map(str, MW)),
        "Wrong scope",
    )
    with np.load(folder / "snapshots.npz", allow_pickle=False) as f:
        data = dict(f)
    pairs = data["paired"]
    count = len(pairs)
    shapes = {
        k: (7, 41, *v)
        for k, v in {
            **SHAPES,
            "target": (3, 17),
            "portable": (3, 17),
            "cloud": (3,),
            "exception": (),
            "ids": (),
        }.items()
    }
    shapes.update({"static_" + k: (count, *v) for k, v in SHAPES.items()})
    shapes["paired"] = (count, 2)
    need(data.keys() == shapes.keys(), "Missing data")
    for k, v in data.items():
        need(v.shape == shapes[k] and np.isfinite(v).all(), f"Bad {k}")
    need(
        data["exception"].dtype == np.bool_
        and np.sum(data["exception"]) == 5
        and np.min(data["cloud"]) >= 0,
        "Cloud controls",
    )
    need(
        np.all(np.diff(data["ids"], axis=1) > 0) and np.all(data["ids"][:, 0] == 1),
        "Different spectra",
    )
    need(pairs.dtype == np.int64, "Pair codes")
    scans = []
    table = []
    static = []
    selected = []
    for i, mw in enumerate(MW):
        cases = obs["checks"][str(mw)]
        need([r["time"] for r in cases["reset"]] == list(TIMES), "Invalid order")
        saved = []
        for j, t in enumerate(TIMES):
            index = {"mw": mw, "time": t, "spectrum": int(data["ids"][i, j])}
            group = {k: data[k][i, j] for k in SHAPES}
            counts = counter.inspect(group)
            stats = counter.statistics(cases["reset"][j])
            flag = bool(data["exception"][i, j])
            table.append(
                {
                    **index,
                    **stats,
                    **counts,
                    "cloud_exception": flag,
                    **{
                        "cloud_max_" + k: float(data["cloud"][i, j, h])
                        for h, k in enumerate(FIELDS)
                    },
                }
            )
            target = data["target"][i, j]
            old = data["portable"][i, j]
            marked = flag
            for name, y, z in [
                ("portable", old, target),
                ("reset", group["flux"], target),
                ("pair", group["flux"], old),
            ]:
                metrics = discrepancy(y, z)
                scans.append({**index, "source": name, **metrics})
                if name != "pair":
                    marked |= metrics["flagged"]
            if marked:
                n = len(selected)
                selected.append((mw, t))
                saved.append(t)
                row = cases["static"][len(saved) - 1]
                need(
                    n < count
                    and np.array_equal(pairs[n], [mw, t])
                    and row["time"] == t,
                    "Different control order",
                )
                test = {k: data["static_" + k][n] for k in SHAPES}
                meta = counter.inspect(test)
                need(
                    meta["assigned"] == 0 and meta["executed"] == 1,
                    "Unexpected block distribution",
                )
                static.append(
                    {
                        **index,
                        **counter.statistics(row),
                        **meta,
                        **counter.compare(group, test),
                    }
                )
        need(saved == [r["time"] for r in cases.get("static", [])], "Unpaired run")
    np.testing.assert_array_equal(pairs, selected)
    base = [r for r in scans if r["source"] == "portable"]
    need(
        sum(r["exact"] for r in base) == 222
        and sum(r["close"] for r in base) == 224
        and sum(r["flagged"] for r in base) == 12,
        "Original independent result changed",
    )
    counter.finish(
        folder,
        __file__,
        {"counts": table, "comparisons": scans, "static": static},
        write,
        [
            Path(__file__).with_name(k)
            for k in ("audit_dispatch.py", "audit_rank_repeat.py")
        ],
    )
    for tag in ("portable", "reset", "pair"):
        rows = [r for r in scans if r["source"] == tag]
        print(
            tag,
            len(rows),
            {
                k: sum(r[k] for r in rows)
                for k in ("exact", "close", "flagged", "changed_values")
            },
            {k: max(r[k] for r in rows) for k in FIELDS},
        )
    for tag, rows in (("reset", table), ("static", static)):
        print(
            tag,
            len(rows),
            "scans",
            "missing",
            sum(r["missing"] for r in rows),
            "extra",
            sum(r["duplicates"] for r in rows),
        )
    print(
        "Different static flux",
        sum(r["exact"] < 51 for r in static),
        "different roots",
        sum(r["root_changes"] for r in static),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    run(args.folder, args.write)
