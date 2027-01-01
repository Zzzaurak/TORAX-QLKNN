"""Complete a CPU-only cross of training, forecast startup and post-startup caps.

Reuse completed CPU trajectories for the two locked groups. Evaluate the
other thirty models independently on each power. No controller sees targets.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import TEST, VAL, require

from .design import BUDGET, SEEDS
from .fixed_grid import check, read_one, source
from .forecast import as_state, file_label
from .integrators import SCHEMES, TOL, Scheme, controller, work
from .joint_steps import stepper
from .short_projection import DT, METHODS, POWERS, SAMPLERS, catalogue, label
from .time_sweep import baseline

CAPS = {"two": 2.0, "one": 1.0}
FIT = tuple(product(SAMPLERS, METHODS, DT, SEEDS))
ROLES = {("A", "mean", "resolved"): "reference", ("D", "pcgrad", "resolved"): "primary"}
NEW = tuple(k for k in FIT if k[:3] not in ROLES)


def plan(base, power):
    parent = base / "short_projection"
    catalog, binding = catalogue(base, parent)
    require(
        read(parent / "catalog.json") == catalog
        and read(parent / "lock.json") == {**binding, "catalog": sha(parent / "catalog.json")},
        "Different short-start weights",
    )
    locked, proof, spec = source(base)
    old = base / "fixed_grid"
    require(
        spec == read(old / "setup.json")
        and spec["backend"]["backend"] == "cpu"
        and spec["backend"]["x64"]
        and power in POWERS,
        "Unmatched CPU protocol",
    )
    for (sampler, method, _), role in ROLES.items():
        require(
            locked["choices"][role] == [sampler, method, BUDGET],
            "Existing paths belong to different models",
        )
    inputs = {
        "models": sha(parent / "lock.json"),
        "power": power,
        "cpu": spec["backend"],
        "fixed": sha(old / "setup.json"),
        "paths": sha(old / "one/complete.json"),
        "base": sha(base / "joint_steps/complete.json"),
        "caps": CAPS,
        "startup": DT,
        "source": sha(Path(__file__)),
        "protocol": sha(ROOT / "four/STARTUP_LATER.zh-CN.md"),
    }
    return catalog, proof, inputs


def validate(z, startup, cap):
    """All actual target times plus the requested caps for every accepted call."""
    counts = work(z)
    c = z["calls"]
    t = z["internal_t"]
    y = z["internal_state"]
    require(
        y.shape == (len(t), 25, 3)
        and np.isfinite(y).all()
        and y.min() > 0
        and counts["accepted"] == len(c)
        and np.all(np.diff(t) > 0),
        "Bad CPU path",
    )
    np.testing.assert_allclose(c[:, 0], t[:-1], rtol=0, atol=TOL)
    np.testing.assert_allclose(c[:, 1], t[1:], rtol=0, atol=TOL)
    left = t[:-1]
    remaining = 2 * (1 + np.floor((left + TOL) / 2)) - left
    requested = np.where(left < 2 - TOL, DT[startup]["0"], CAPS[cap])
    np.testing.assert_allclose(c[:, 2], np.minimum(requested, remaining), rtol=0, atol=TOL)
    require(np.all(np.diff(t) <= c[:, 2] + TOL), "Accepted a step above its cap")
    return counts


def borrow(base, box, key, power, startup):
    """Read both old CPU solves with the original manifests, without copying them."""
    _, proof, inputs = box
    folder = base / "fixed_grid"
    role = ROLES[key[:3]]
    stamp = file_label(str(power), role + str(key[-1]), startup)
    path = folder / "one" / (stamp + ".json")
    done = read(folder / "one/complete.json")
    require(
        inputs["paths"] == sha(folder / "one/complete.json")
        and done["setup"] == inputs["fixed"]
        and done["records"][stamp] == sha(path),
        "Changed fixed-cap control",
    )
    ref = baseline(base, stamp, proof)
    y, _ = read_one(folder, stamp, "one", proof["records"][stamp], inputs["fixed"], ref)
    return {"two": ref, "one": y}


def fresh(dest, key, startup, cap, binding, compute=None):
    path = dest / (label(*key) + "_" + startup + "_" + cap + ".json")
    fp = path.with_suffix(".npz")
    header = {"model": label(*key), "startup": startup, "cap": cap, "setup": binding}
    if not path.exists():
        require(compute is not None, "Missing matched forecast")
        try:
            z = compute()
        except (ValueError, ArithmeticError) as error:
            seal(path, {**header, "complete": False, "failure": str(error)})
        else:
            counts = validate(z, startup, cap)
            save_arrays(fp, **z)
            seal(path, {**header, "complete": True, **counts, "data": sha(fp)})
    meta = read(path)
    require(all(meta[k] == v for k, v in header.items()), "Unexpected CPU forecast")
    z = None
    if meta["complete"]:
        require(meta["data"] == sha(fp), "Trajectory changed")
        z = load_arrays(fp)
        require(
            all(meta[k] == v for k, v in validate(z, startup, cap).items()),
            "Changed call counts",
        )
    return z, path.name, sha(path)


def run(base, power):
    from qlk711.network import load
    from qlk711.physics import Physics, session

    dest = output(base / "startup_later" / str(power))
    box = plan(base, power)
    catalog, _, inputs = box
    with exclusive(dest), session(dest, "cpu") as (o, net, env):
        require(env == inputs["cpu"], "Use the original CPU environment")
        seal(dest / "setup.json", inputs)
        sig = sha(dest / "setup.json")
        sim = Physics(o, net)
        follow = stepper(sim)
        ref = sim.validation if power == VAL else sim.test_reference(power)
        first = as_state((ref["states"][0], ref["posts"][0]))
        records = {}
        failures = 0
        for key in NEW:
            spec = catalog[label(*key)]
            params = load(base / "short_projection" / spec["folder"], spec["snapshot"])
            advance = follow(params, power)
            for startup in DT:
                solved = {}
                for cap, upper in CAPS.items():
                    rule = Scheme("fixed", SCHEMES[startup].start, upper)

                    def compute(advance=advance, rule=rule):
                        return controller(
                            first, advance, rule, np.asarray(sim.weight), np.asarray(sim.scale)
                        )

                    z, path, digest = fresh(dest, key, startup, cap, sig, compute)
                    failures += int(z is None)
                    solved[cap] = z
                    records[path] = digest
                    print(
                        "CAP",
                        power,
                        len(records),
                        path,
                        None if z is None else len(z["calls"]),
                        flush=True,
                    )
                if all(x is not None for x in solved.values()):
                    check(solved["two"], solved["one"], CAPS["one"])
        require(len(records) == 120, "Incomplete power")
        seal(dest / "complete.json", {"setup": sig, "records": records, "failed": failures})


def collect(base, power):
    folder = base / "startup_later" / str(power)
    box = plan(base, power)
    meta = read(folder / "complete.json")
    require(
        read(folder / "setup.json") == box[2] and meta["setup"] == sha(folder / "setup.json"),
        "Wrong cap study",
    )
    seen = {}
    failures = 0
    for k, startup in product(FIT, DT):
        if k[:3] in ROLES:
            solves = borrow(base, box, k, power, startup)
            for cap, z in solves.items():
                if z is not None:
                    validate(z, startup, cap)
        else:
            solves = {}
            for cap in CAPS:
                z, path, digest = fresh(folder, k, startup, cap, meta["setup"])
                solves[cap] = z
                seen[path] = digest
                failures += int(z is None)
        gap = None
        if all(v is not None for v in solves.values()):
            gap = check(solves["two"], solves["one"], CAPS["one"])
        yield k, startup, solves, gap
    require(
        len(seen) == 120 and meta["records"] == seen and meta["failed"] == failures,
        "Power records changed",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--power", type=int, choices=(VAL, *TEST), required=True)
    args = cli.parse_args()
    run(args.base.resolve(), args.power)
