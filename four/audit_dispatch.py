"""Portable checks for actual QuaLiKiz task counts, spectra and fluxes."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .audit_rank_repeat import TS, delta, digest, need, root_gap
else:
    from audit_rank_repeat import TS, delta, digest, need, root_gap

DESIGN = {
    "stock": ["original", False, False],
    "original": ["trace", False, False],
    "reset": ["trace", True, False],
    "late": ["trace", False, True],
    "late_reset": ["trace", True, True],
    "static": ["trace", False, False],
    "checked": ["checked", True, False],
}
SHAPES = {
    "flux": (3, 17),
    "ITG": (17,),
    "TEM": (17,),
    "ETG": (17,),
    "k": (16,),
    "gam": (2, 17, 16),
    "ome": (2, 17, 16),
}
COUNTS = {"counts": (275,)}


def read(p):
    return json.loads(p.read_bytes())


def verify_table(path, rows, write):
    need(bool(rows), "Empty output")
    if write and not path.exists():
        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path.write_text(text.getvalue(), encoding="utf8")
    with path.open(newline="", encoding="utf8") as fp:
        for real, stored in zip(rows, csv.DictReader(fp), strict=True):
            need(real.keys() == stored.keys(), "Table schema")
            for col, v in real.items():
                if isinstance(v, float):
                    need(
                        np.isclose(v, float(stored[col]), rtol=2.0e-9, atol=1.0e-12),
                        f"Different {col}",
                    )
                else:
                    need(stored[col] == str(v), f"Changed {col}")
    return digest(path)


def finish(folder, script, tables, write, dependencies):
    stored = {
        k + ".csv": verify_table(folder / (k + ".csv"), rows, write)
        for k, rows in tables.items()
    }
    proof = {
        "record": digest(folder / "evidence.json"),
        "tables": stored,
        "sources": {p.name: digest(p) for p in dependencies + [Path(script)]},
    }
    path = folder / "manifest.json"
    if write and not path.exists():
        path.write_text(
            json.dumps(proof, sort_keys=True, indent=2) + "\n", encoding="utf8"
        )
    need(read(path) == proof, "Different portable record")


def statistics(row):
    need(
        row["cores"] > 0 and row["warnings"] >= 0 and 0 < row["seconds"] < 245,
        "Invalid metadata",
    )
    return {"seconds": float(row["seconds"]), "warnings": int(row["warnings"])}


def mode(arrays):
    return arrays["gam"] + 1j * arrays["ome"]


def inspect(arrays, instrumented=True):
    shapes = {**SHAPES, **(COUNTS if instrumented else {})}
    need(arrays.keys() == shapes.keys(), "Spectrum fields")
    for k, shape in shapes.items():
        x = arrays[k]
        need(x.shape == shape and np.isfinite(x).all(), "Bad data " + k)
    need(np.all(np.diff(arrays["k"]) > 0) and arrays["k"][0] == 0.1, "Wavenumbers")
    if not instrumented:
        return {
            k: ""
            for k in (
                "ready",
                "assigned",
                "executed",
                "missing",
                "duplicates",
                "unseen",
            )
        }
    a = arrays["counts"]
    need(
        a.dtype == np.int64 and np.min(a) >= 0 and a[0] <= 1 and np.max(a[1:3]) <= 272,
        "Counters",
    )
    unseen = np.flatnonzero(a[3:] == 0) + 1
    return {
        "ready": int(a[0]),
        "assigned": int(a[1]),
        "executed": int(a[2]),
        "missing": len(unseen),
        "duplicates": int(np.maximum(a[3:] - 1, 0).sum()),
        "unseen": " ".join(map(str, unseen)),
    }


def compare(a, b):
    np.testing.assert_array_equal(a["k"], b["k"])
    return {
        **delta(a["flux"], b["flux"]),
        **root_gap(mode(a), mode(b)),
        **{k: float(abs(a[k] - b[k]).max()) for k in ("ITG", "TEM", "ETG")},
    }


def detail(a, b):
    first = mode(a)
    other = mode(b)
    rows = []
    for j in np.flatnonzero(b["counts"][3:] != 1):
        k, i = divmod(int(j), 17)
        x, y = first[:, i, k], other[:, i, k]
        base = a["flux"][:, i]
        trial = b["flux"][:, i]
        err = abs(trial - base)
        rows.append(
            {
                "task": int(j + 1),
                "count": int(b["counts"][j + 3]),
                "face": i + 7,
                "wave": k + 1,
                "kthetarhos": float(a["k"][k]),
                "allocated_first": bool(j + 1 == b["counts"][1]),
                "zero_after": bool(np.all(y == 0)),
                "zero_before": bool(np.all(x == 0)),
                "root_gap": float(min(abs(x - y).max(), abs(x - y[::-1]).max())),
                "ion": float(err[0]),
                "electron": float(err[1]),
                "particle": float(err[2]),
            }
        )
    return rows


def run(folder, previous, write=False):
    plan = read(folder / "plan.json")
    ev = read(folder / "evidence.json")
    need(
        digest(folder / "plan.json") == ev["plan"]
        and digest(folder / "coverage.npz") == ev["paths"],
        "Unbound input",
    )
    need(
        plan["times"] == list(TS)
        and plan["ranks"] == 6
        and plan["stages"] == DESIGN
        and ev["checks"].keys() == DESIGN.keys(),
        "Different design",
    )
    need(
        set(plan["binaries"]) == {"original", "trace", "checked"}
        and len(set(plan["binaries"].values())) == 3,
        "Solver binaries",
    )
    need(
        plan["baseline"]
        == read(previous / "manifest.json")["receipt"]
        == digest(previous / "done.json")
        and read(previous / "done.json")["arrays"]
        == digest(previous / "comparisons.npz"),
        "Prior reference",
    )
    with np.load(previous / "comparisons.npz", allow_pickle=False) as f:
        prev = {
            k: f[k]
            for k in f.files
            if k.startswith(
                ("old_", "again_", "n6_first_dynamic_", "n6_second_dynamic_")
            )
        }
    with np.load(folder / "coverage.npz", allow_pickle=False) as f:
        z = dict(f)
    stats = ev["checks"]
    results = []
    misses = []
    for records in stats.values():
        need([r["time"] for r in records] == list(TS), "Missing or repeated scan")
    for index, t in enumerate(TS):
        base = {}
        for label in ("old", "again"):
            key = f"{label}_{t}"
            base[label] = z.pop(key)
            np.testing.assert_array_equal(base[label], prev[key])
        scans = {}
        for label in ("first", "second"):
            base[label] = {k: prev[f"n6_{label}_dynamic_{t}_{k}"] for k in SHAPES}
            inspect(base[label], False)
        for stage, (variant, _, _) in DESIGN.items():
            keys = {**SHAPES, **(COUNTS if variant == "trace" else {})}
            scans[stage] = {k: z.pop(f"{stage}_{t}_{k}") for k in keys}
        ref = scans["static"]
        for stage, data in scans.items():
            measured = DESIGN[stage][0] == "trace"
            info = inspect(data, measured)
            if measured:
                if stage == "static":
                    need(
                        info["assigned"] == 0 and info["executed"] == 1,
                        "Static handshake",
                    )
                else:
                    need(
                        info["assigned"] > 0 and info["executed"] > 0,
                        "No primary worker",
                    )
                misses.extend(dict(stage=stage, time=t, **r) for r in detail(ref, data))
            row = {
                "stage": stage,
                "time": t,
                "measured": measured,
                **info,
                **statistics(stats[stage][index]),
                **compare(ref, data),
            }
            for name in ("old", "again"):
                dif = delta(base[name], data["flux"])
                row[name + "_equal"] = dif["exact"]
                row[name + "_relative"] = dif["relative"]
            for name in ("first", "second"):
                dif = compare(base[name], data)
                row[name + "_equal"] = dif["exact"]
                row[name + "_roots"] = dif["root_changes"]
                row[name + "_relative"] = dif["relative"]
            results.append(row)
    need(not z, "Extra arrays")
    tables = {"coverage": results}
    if misses:
        tables["misses"] = misses
    finish(
        folder,
        __file__,
        tables,
        write,
        [Path(__file__).with_name("audit_rank_repeat.py")],
    )
    for stage in DESIGN:
        rows = [r for r in results if r["stage"] == stage]
        print(
            stage,
            len(rows),
            "missing",
            sum(r["missing"] for r in rows) if rows[0]["measured"] else "n/a",
            "diff vs static",
            sum(r["exact"] < 51 for r in rows),
            "root changes",
            sum(r["root_changes"] for r in rows),
            "max relative",
            round(max(r["relative"] for r in rows), 8),
        )
    print("Actual counts other than one", Counter(r["task"] for r in misses))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    run(args.folder, args.previous or args.folder.parent / "repeat-six", args.write)
