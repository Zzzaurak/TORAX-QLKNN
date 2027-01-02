"""One more refinement for each of three time grids at the 20 MW discrepancy."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import ROOT, exclusive, output, read, save_arrays, seal, sha, table
from multistep.metrics import UNITS
from multistep.protocol import require

from . import conditional as restart
from . import control_window as base

DOC = ROOT / "four/CONTROL_MESH.zh-CN.md"
TRIALS = {"u512-10": "u256-10", "a488-10": "a244-10", "a488-30": "a244-30"}


def bisect(t):
    t = np.asarray(t, dtype=float)
    require(t.ndim == 1 and t.size >= 2 and np.all(np.diff(t) > 0), "Invalid time grid")
    out = np.empty(2 * len(t) - 1)
    out[::2] = t
    out[1::2] = (t[1:] + t[:-1]) / 2
    require(np.all(np.diff(out) > 0), "Substep too small")
    return out


def plan(reference, fine, key):
    require(key in TRIALS, "Unexpected comparison")
    old = TRIALS[key].split("-")[0]
    t = bisect(base.schedule(old))
    tag, coeff = key.split("-")
    require(len(t) == int(tag[1:]) + 1 and (t[0], t[-1]) == (24, 26), "Schedule length")
    start = restart.binding(
        reference, "control", 24, 2, 12, fine["setup"]["driver"], fine
    )
    return {
        **start,
        "schedule": tag,
        "targets": t.tolist(),
        "stabilizer": [int(coeff), int(coeff) / 2],
        "study": sha(Path(__file__)),
        "doc": sha(DOC),
        "parent": sha(Path(base.__file__)),
    }


def read_new(reference, dest, key, fine, truth):
    p = dest / key
    spec = plan(reference, fine, key)
    with base.configuration(spec):
        series = restart.checked_series(
            reference, p, spec, fine, {**truth, "t": np.array(spec["targets"])}
        )
    done = read(p / "done.json")
    row = {
        "key": key,
        "steps": len(spec["targets"]) - 1,
        "calls": len(done["calls"]),
        "complete": series is not None,
        "reason": done["reason"],
        "warnings": len(done["warnings"]),
        "done": sha(p / "done.json"),
    }
    if series is not None:
        peak = float(series["diagnostics"][:, 0].max())
        require(peak <= 1.0e-8, "Invalid residual")
        row.update(residual=peak, first=max(read(p / "first.json")["rel"]))
    else:
        row.update(residual=None, first=None)
    return series, row


def run(args):
    fine, truth = restart.targets(args.base, "control", 24)
    np.testing.assert_array_equal(truth["t"], base.schedule("u64"))
    spec = plan(args.base, fine, args.key)
    folder = output(args.dest / args.key)
    args.cores = spec["cores"]
    with base.configuration(spec):
        restart.execute_checked(args, folder, fine, spec)
    _, result = read_new(args.base, args.dest, args.key, fine, truth)
    seal(folder / "receipt.json", result)
    print("Extra control", result, flush=True)


def report(args):
    from . import audit_control_mesh as audit

    ref = args.control
    fine, truth = restart.targets(args.base, "control", 24)
    prior = audit.parent(ref)
    np.testing.assert_array_equal(prior["u64-10_y"], truth["y"] / UNITS)
    np.testing.assert_array_equal(prior["rho"], truth["rho"])
    np.testing.assert_array_equal(prior["volume"], truth["volume"][-1])
    records = []
    results = {}
    inputs = {}
    for key in TRIALS:
        new, receipt = read_new(args.base, args.dest, key, fine, truth)
        fp = args.dest / key / "receipt.json"
        require(read(fp) == receipt, "Modified receipt")
        inputs[key] = sha(fp)
        records.append(receipt)
        if new is not None:
            results[key + "_t"] = new["t"]
            results[key + "_y"] = new["y"] / UNITS
    tables = audit.compute(prior, results, {r["key"]: r["complete"] for r in records})
    for r in tables["checks"]:
        if not r["complete"]:
            continue

        def extract(z, key):
            return {"t": z[key + "_t"], "y": z[key + "_y"] * UNITS}

        chk = restart.refinement(
            extract(prior, r["coarse"]), extract(results, r["fine"]), truth
        )
        for k, v in chk.items():
            np.testing.assert_allclose(r[k], v, rtol=1.0e-10, atol=1.0e-12)
    out = output(args.summary)
    with exclusive(out), TemporaryDirectory(dir=out) as st:
        stage = Path(st)
        save_arrays(stage / "paths.npz", **results)
        for key, vals in dict(trials=records, **tables).items():
            table(stage / (key + ".csv"), vals)
        doc = {
            "receipts": inputs,
            "control": sha(ref / "manifest.json"),
            "code": sha(Path(__file__)),
            "audit": sha(Path(audit.__file__)),
            "files": {p.name: sha(p) for p in sorted(stage.iterdir())},
        }
        seal(stage / "manifest.json", doc)
        audit.verify(stage, ref)
        if (out / "manifest.json").exists():
            require(read(out / "manifest.json") == doc, "Modified result")
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "manifest.json"):
            p.replace(out / p.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="action", required=True)
    for cmd in ("run", "report"):
        sub = modes.add_parser(cmd)
        for k in ("base", "dest"):
            sub.add_argument(k, type=Path)
        if cmd == "run":
            sub.add_argument("build", type=Path)
            sub.add_argument("key", choices=TRIALS)
        else:
            sub.add_argument("control", type=Path)
            sub.add_argument("summary", type=Path)
    args = cli.parse_args()
    if args.action == "run":
        run(args)
    else:
        report(args)
