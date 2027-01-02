"""NumPy-only comparisons for repeated, exactly matched fixed-input scan runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import struct
from itertools import product
from pathlib import Path

import numpy as np

TS = tuple(range(0, 17, 2))
LEVELS = (6, 12)
DIRECTIONS = ("first", "reverse", "second")
LABELS = ("dynamic", "static")
CHANNELS = ("ion", "electron", "particle")
SWITCH = "simple_mpi_only.bin"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def delta(a, b):
    need(
        a.shape == b.shape == (3, 17) and np.isfinite(a).all() and np.isfinite(b).all(),
        "Bad flux",
    )
    err = abs(a - b)
    h, j = np.unravel_index(err.argmax(), err.shape)
    rel = np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1.0e-12)
    return {
        "exact": int((err == 0).sum()),
        "max_abs": float(err.max()),
        "relative": float(rel.max()),
        "flagged": bool(rel.max() > 1.0e-4),
        "channel": CHANNELS[h],
        "face": int(j + 7),
        **{k: float(r) for k, r in zip(CHANNELS, rel, strict=True)},
    }


def root_gap(x, y):
    # Compare the two complex roots per (face, wave number), allowing a label swap.
    need(x.shape == y.shape == (2, 17, 16), "Wrong roots")
    distance = np.minimum(abs(x - y).max(axis=0), abs(x - y[::-1]).max(axis=0))
    i, j = np.unravel_index(distance.argmax(), distance.shape)
    return {
        "max_root": float(distance[i, j]),
        "root_changes": int((distance > 1.0e-6).sum()),
        "root_face": int(i + 7),
        "wave_index": int(j),
    }


def groups():
    for n, mode in product(LEVELS, LABELS):
        yield "same", (n, "first", mode), (n, "second", mode)
        yield "order", (n, "first", mode), (n, "reverse", mode)
    for mode, label in product(LABELS, DIRECTIONS):
        yield "ranks", (6, label, mode), (12, label, mode)
    for n, label in product(LEVELS, DIRECTIONS):
        yield "schedule", (n, label, "dynamic"), (n, label, "static")


def name(n, label, mode):
    return f"n{n}_{label}_{mode}"


def check_inputs(a, b):
    need(len(a) == 53 and a.keys() == b.keys(), "Missing binaries")
    for m, r in enumerate((a, b)):
        need(
            r[SWITCH] == hashlib.sha256(struct.pack("d", float(m))).hexdigest(),
            "Schedule switch changed",
        )
        need(all(len(bytes.fromhex(v)) == 32 for v in r.values()), "File digest")
    need(
        all(v == b[k] for k, v in a.items() if k != SWITCH), "Non-switch input differs"
    )


def compute(data, obs):
    inputs = obs["inputs"]
    need(
        set(inputs) == set(LABELS)
        and all(set(q) == set(map(str, TS)) for q in inputs.values()),
        "Input inventory",
    )
    wanted = {name(*k) for k in product(LEVELS, DIRECTIONS, LABELS)}
    need(set(obs["timings"]) == wanted, "Missing sequence")
    tags = set()

    def take(key):
        tags.add(key)
        return data[key]

    refs = []
    scans = []
    comparisons = []
    baseline = []
    for t in TS:
        check_inputs(inputs["dynamic"][str(t)], inputs["static"][str(t)])
        old, other = take(f"old_{t}"), take(f"again_{t}")
        baseline.append({"time": t, **delta(old, other)})
        bank = {}
        for k in product(LEVELS, DIRECTIONS, LABELS):
            n, label, mode = k
            group = name(*k)
            timeline = obs["timings"][group]
            times = TS[::-1] if label == "reverse" else TS
            need([r[0] for r in timeline] == list(times), "Changed order")
            _, seconds, warnings = timeline[times.index(t)]
            need(seconds > 0 and warnings >= 0, "Timing")

            def get(field, prefix=group + "_" + str(t) + "_"):
                return take(prefix + field)

            f = get("flux")
            kgrid = get("k")
            need(kgrid.shape == (16,) and np.all(np.diff(kgrid) > 0), "Wavenumbers")
            roots = get("gam") + 1j * get("ome")
            parts = np.stack([get(c) for c in ("ITG", "TEM", "ETG")])
            need(parts.shape == (3, 17), "Branches")
            bank[k] = (f, kgrid, roots, parts)
            scans.append(
                {
                    "time": t,
                    "ranks": n,
                    "run": label,
                    "mode": mode,
                    "seconds": seconds,
                    "warnings": warnings,
                }
            )
            for which, source in (("old", old), ("again", other)):
                refs.append(
                    {
                        "time": t,
                        "ranks": n,
                        "run": label,
                        "mode": mode,
                        "reference": which,
                        **delta(source, f),
                    }
                )
        for contrast, a, b in groups():
            x, y = bank[a], bank[b]
            np.testing.assert_array_equal(x[1], y[1])
            branch = abs(x[3] - y[3]).max(axis=1)
            comparisons.append(
                {
                    "time": t,
                    "kind": contrast,
                    "first": name(*a),
                    "second": name(*b),
                    **delta(x[0], y[0]),
                    **root_gap(x[2], y[2]),
                    "itg": float(branch[0]),
                    "tem": float(branch[1]),
                    "etg": float(branch[2]),
                }
            )
    need(tags == set(data), "Extra arrays")
    need(
        {r["time"] for r in baseline if r["flagged"]} == {0, 4, 6, 8, 16},
        "Source changed",
    )
    return {"baseline": baseline, "times": scans, "sources": refs, "pairs": comparisons}


def review(folder, write=False):
    plan = json.loads((folder / "setup.json").read_text())
    obs = json.loads((folder / "done.json").read_text())
    need(plan["times"] == list(TS) and plan["ranks"] == list(LEVELS), "Different scope")
    need(
        digest(folder / "comparisons.npz") == obs["arrays"]
        and digest(folder / "setup.json") == obs["setup"],
        "Changed evidence",
    )
    with np.load(folder / "comparisons.npz", allow_pickle=False) as f:
        z = dict(f)
    need(all(np.isfinite(x).all() for x in z.values()), "Nonfinite arrays")
    tables = compute(z, obs)
    hashes = {}
    for k, rows in tables.items():
        buffer = io.StringIO(newline="")
        out = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
        path = folder / (k + ".csv")
        if write and not path.exists():
            path.write_text(buffer.getvalue(), encoding="utf8")
        with path.open(newline="", encoding="utf8") as stream:
            for actual, stored in zip(rows, csv.DictReader(stream), strict=True):
                need(stored.keys() == actual.keys(), "Columns")
                for col, v in actual.items():
                    if isinstance(v, float):
                        need(
                            np.isclose(
                                float(stored[col]), v, rtol=2.0e-9, atol=1.0e-11
                            ),
                            "Changed metric",
                        )
                    else:
                        need(stored[col] == str(v), "Changed run")
        hashes[k] = digest(path)
    verified = {
        "audit": digest(Path(__file__)),
        "tables": hashes,
        "receipt": digest(folder / "done.json"),
    }
    manifest = folder / "manifest.json"
    if write and not manifest.exists():
        manifest.write_text(
            json.dumps(verified, sort_keys=True, indent=2) + "\n", encoding="utf8"
        )
    need(json.loads(manifest.read_text()) == verified, "Different summary")
    print("Verified", len(tables["times"]), "runs", len(tables["pairs"]), "comparisons")
    for group in ("same", "order", "ranks", "schedule"):
        x = [r for r in tables["pairs"] if r["kind"] == group]
        print(
            group,
            len(x),
            sum(r["flagged"] for r in x),
            sum(r["exact"] == 51 for r in x),
            max(r["relative"] for r in x),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    review(args.folder, args.write)
