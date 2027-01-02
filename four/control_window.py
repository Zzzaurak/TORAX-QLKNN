"""Same-state sensitivity at the largest discrepancy with the archived 20 MW run."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    load_arrays,
    output,
    read,
    seal,
    sha,
    verify_inputs,
)
from multistep.metrics import FIELDS, UNITS
from multistep.protocol import require

from . import conditional as restart
from .continue_ref import change
from .freeze import dense_table

DOC = ROOT / "four/CONTROL26.zh-CN.md"
FIXED = {"u64": 64, "u128": 128, "u256": 256}
VARIABLE = {"a122": "coarse", "a244": "fine"}
SLOTS = (
    ("u64", 30),
    ("u128", 10),
    ("u256", 10),
    ("a122", 10),
    ("a122", 30),
    ("a244", 10),
    ("a244", 30),
)
START = 24


def archive(name):
    fp = REF / "20MW" / (VARIABLE[name] + "_all_steps.npz")
    verify_inputs([fp])
    q = load_arrays(fp)
    t = q["t_s"]
    ix = (t >= 24) & (t <= 26)
    return {
        "t": t[ix],
        "y": np.stack([q[k][ix] for k in FIELDS], axis=-1),
        "rho": q["rho"],
        "volume": q["volume_m3"][ix],
        "source": sha(fp),
    }


def schedule(name):
    if name in FIXED:
        return np.linspace(24.0, 26.0, FIXED[name] + 1)
    require(name in VARIABLE, "Unexpected schedule")
    t = archive(name)["t"]
    n = 1 if name == "a122" else 2
    ix = np.array([0, 44, 60, 122]) * n
    np.testing.assert_array_equal(t[ix], [24.0, 25.0, 25.5, 26.0])
    require(
        len(t) == 122 * n + 1
        and np.all(np.diff(t) > 0)
        and (np.diff(t)[1:] / np.diff(t)[:-1]).max() < 2.1,
        "Unexpected archived schedule",
    )
    return t


def spec(base, name, chi, fine):
    require((name, chi) in SLOTS, "Unregistered trial")
    grid = schedule(name)
    # Level two denotes one recorded value for each requested target in the
    # shared restart checker. The actual (possibly nonuniform) times are explicit.
    return {
        **restart.binding(base, "control", START, 2, 12, fine["setup"]["driver"], fine),
        "schedule": name,
        "targets": grid.tolist(),
        "stabilizer": [chi, chi / 2],
        "protocol": sha(DOC),
        "study": sha(Path(__file__)),
    }


@contextmanager
def configuration(specification):
    times = np.asarray(specification["targets"])
    chi, particle = specification["stabilizer"]
    before = restart.grid, restart.change

    def override(level):
        require(level == 2, "Unexpected comparison grid")
        return times

    def adjust(cfg, case, old_chi, old_particle):
        require(
            case == "control" and (old_chi, old_particle) == (10.0, 5.0), "Incompatible solver"
        )
        return change(cfg, case, chi, particle)

    try:
        restart.grid = override
        restart.change = adjust
        yield
    finally:
        restart.grid, restart.change = before


def result(base, dest, name, chi, fine, truth):
    p = dest / f"{name}-{chi}"
    expected = spec(base, name, chi, fine)
    with configuration(expected):
        trial = restart.checked_series(
            base, p, expected, fine, {**truth, "t": np.asarray(expected["targets"])}
        )
    done = read(p / "done.json")
    row = {
        "schedule": name,
        "chi": chi,
        "steps": len(expected["targets"]) - 1,
        "complete": trial is not None,
        "reason": done["reason"],
        "calls": len(done["calls"]),
        "warnings": len(done["warnings"]),
        "done": sha(p / "done.json"),
    }
    if trial is not None:
        peak = trial["diagnostics"][:, 0].max()
        require(peak <= 1.0e-8, "Inaccurate linear solution")
        row.update(residual=float(peak), restart_flux=max(read(p / "first.json")["rel"]))
    return trial, row


def run(args):
    fine, truth = restart.targets(args.base, "control", START)
    np.testing.assert_array_equal(truth["t"], schedule("u64"))
    plan = spec(args.base, args.schedule, args.chi, fine)
    p = output(args.dest / f"{args.schedule}-{args.chi}")
    args.cores = plan["cores"]
    with configuration(plan):
        restart.execute_checked(args, p, fine, plan)
    _, row = result(args.base, args.dest, args.schedule, args.chi, fine, truth)
    seal(p / "receipt.json", row)
    print("CHECKED 26", row, flush=True)


def decomposition(start, table_only, stabilizer_only, both, old):
    """Weighted field vectors have one dimension per active radial cell."""
    require(
        len({v.shape for v in (start, table_only, stabilizer_only, both, old)}) == 1
        and all(np.isfinite(v).all() for v in (start, table_only, stabilizer_only, both, old)),
        "Invalid vectors",
    )
    first = start - old
    parts = {
        "timing": (start - table_only + stabilizer_only - both) / 2,
        "stabilizer": (start - stabilizer_only + table_only - both) / 2,
        "remainder": both - old,
    }
    np.testing.assert_allclose(sum(parts.values()), first, rtol=1.0e-10, atol=2.0e-14)
    size = float(np.linalg.norm(first))
    rows = []
    for name, v in parts.items():
        length = float(np.linalg.norm(v))
        proj = transverse = None
        if size > 1.0e-12:
            unit = first / size
            proj = float(np.sum(v * unit))
            transverse = float(np.linalg.norm(v - proj * unit))
        rows.append(
            {
                "term": name,
                "total": size,
                "length": length,
                "projection": proj,
                "orthogonal": transverse,
            }
        )
    if size > 1.0e-12:
        np.testing.assert_allclose(sum(v["projection"] for v in rows), size, atol=1.0e-14)
    return rows


def summarize(base, dest, folder):
    fine, truth = restart.targets(base, "control", START)
    refs = {k: archive(k) for k in VARIABLE}
    stamp = {"code": sha(Path(__file__)), "fine": fine["chain"]}
    trials = {"u64-10": truth}
    records = []
    for name, chi in SLOTS:
        q, row = result(base, dest, name, chi, fine, truth)
        key = f"{name}-{chi}"
        file = dest / key / "receipt.json"
        require(read(file) == row, "Trial metadata changed")
        stamp[key] = sha(file)
        records.append(row)
        trials[key] = q
    for name, v in refs.items():
        np.testing.assert_allclose(v["rho"], truth["rho"], rtol=0, atol=1.0e-12)
        np.testing.assert_allclose(
            v["volume"], np.broadcast_to(truth["volume"][-1], v["volume"].shape), rtol=1.0e-11
        )
        stamp[name] = v["source"]
        trials[name] = v
    seal(folder / "inputs.json", stamp)
    end = []
    grids = []
    effects = []
    profiles = []
    w = truth["weight"]
    for key, v in trials.items():
        if v is None:
            continue
        for when, i in [(24, 0), (26, -1)]:
            for target in ("a122", "a244", "u64-10"):
                gap = restart.endpoint(v["y"][i], trials[target]["y"][i], w)
                end.append(
                    {
                        "key": key,
                        "when": when,
                        "target": target,
                        "ti": gap[0],
                        "te": gap[1],
                        "ne": gap[2],
                    }
                )
            for j in np.flatnonzero(w > 0):
                values = v["y"][i, j] / UNITS
                profiles.append(
                    {
                        "key": key,
                        "when": when,
                        "index": j,
                        "rho": truth["rho"][j],
                        "w": w[j],
                        "ti": values[0],
                        "te": values[1],
                        "ne": values[2],
                    }
                )
    for a, b in [
        ("u64-10", "u128-10"),
        ("u128-10", "u256-10"),
        ("a122-10", "a244-10"),
        ("a122-30", "a244-30"),
    ]:
        x, y = trials[a], trials[b]
        complete = x is not None and y is not None
        q = restart.refinement(x, y, truth) if complete else {}
        grids.append(dict(coarse=a, fine=b, complete=complete, **q))
    for i, k in enumerate(restart.FIELDS):
        keys = ("u64-10", "a244-10", "u64-30", "a244-30", "a244")
        if all(trials[tag] is not None for tag in keys):
            items = [np.sqrt(w) * trials[tag]["y"][-1, :, i] / UNITS[i] for tag in keys]
            effects.extend(dict(field=k, **v) for v in decomposition(*items))
    files = {"trials": records, "distance": end, "checks": grids, "profiles": profiles}
    if effects:
        files["decomposition"] = effects
    for k, rows in files.items():
        dense_table(folder / (k + ".csv"), rows)
    seal(
        folder / "audit.json",
        {
            "inputs": sha(folder / "inputs.json"),
            "files": {k: sha(folder / (k + ".csv")) for k in files},
        },
    )
    for v in end:
        if v["when"] == 26 and v["target"] == "a244":
            print(v)
    print(grids, effects)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    for mode in ("run", "report"):
        p = sub.add_parser(mode)
        for key in ("base", "dest"):
            p.add_argument(key, type=Path)
        if mode == "run":
            p.add_argument("build", type=Path)
            p.add_argument("schedule", choices=[*FIXED, *VARIABLE])
            p.add_argument("chi", type=int, choices=(10, 30))
        else:
            p.add_argument("summary", type=Path)
    args = cli.parse_args()
    if args.mode == "run":
        run(args)
    else:
        summarize(args.base, args.dest, output(args.summary))
