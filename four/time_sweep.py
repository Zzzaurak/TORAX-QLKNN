"""Check neighboring time caps and a matched-duration control after the first local test."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import TEST, VAL, require

from .design import SEEDS, Arm
from .forecast import as_state, file_label
from .freeze import read_lock, snapshot
from .integrators import SCHEMES, TOL, Scheme, controller, work
from .joint_steps import stepper
from .midpoint import RULES

POWERS = (VAL, *TEST)
ROLES = ("primary", "reference")
CAPS = {
    "quarter": (14, 28, 1 / 4),
    "sixteenth": (14, 28, 1 / 16),
    "thirtysecond": (14, 28, 1 / 32),
    "shifted": (42, 56, 1 / 8),
}
CELLS = tuple(product(ROLES, SEEDS, POWERS, RULES))


@dataclass(frozen=True)
class Interval(Scheme):
    policy: str = "quarter"

    def fixed(self, t):
        left, right, step = CAPS[self.policy]
        if left - TOL <= t < right - TOL:
            return step
        return super().fixed(t)


def compare(x, y, policy):
    left, right, h = CAPS[policy]
    limit = int(x["targets"][left // 2]) + 1
    require(limit == int(y["targets"][left // 2]) + 1, "Different prefix length")
    np.testing.assert_allclose(x["internal_t"][:limit], y["internal_t"][:limit], atol=1e-10, rtol=0)
    diff = float(np.max(abs(x["internal_state"][:limit] / y["internal_state"][:limit] - 1)))
    require(diff < 1e-10, "Different state before treatment")
    calls = y["calls"]
    active = (calls[:, 0] >= left - TOL) & (calls[:, 0] < right - TOL)
    require(
        active.sum() >= (right - left) / h
        and np.max(calls[active, 2]) <= h + TOL
        and np.max(calls[active, 1]) <= right + TOL,
        "Time interval out of tolerance",
    )
    return diff


def initial(base):
    lock, digest = read_lock(base)
    control = base / "joint_steps"
    mid = base / "midpoint"
    proof = read(control / "complete.json")
    prior = read(mid / "complete.json")
    setup = read(control / "setup.json")
    require(
        not proof["failed"]
        and not prior["failures"]
        and proof["setup"] == sha(control / "setup.json")
        and prior["setup"] == sha(mid / "setup.json")
        and setup["lock"] == digest
        and read(mid / "setup.json")["control"] == sha(control / "complete.json")
        and all(h == sha(ROOT / "four" / (k + ".py")) for k, h in setup["files"].items()),
        "Controls changed",
    )
    spec = dict(
        choice=digest,
        control=sha(control / "complete.json"),
        middle=sha(mid / "complete.json"),
        cpu=setup["env"],
        rules=RULES,
        policies=CAPS,
        code=sha(Path(__file__)),
        protocol=sha(ROOT / "four/TIME_SWEEP.zh-CN.md"),
    )
    return lock, proof, prior, spec


def baseline(base, label, proof):
    file = base / "joint_steps" / (label + ".json")
    rec = read(file)
    require(
        rec["complete"]
        and rec["binding"] == proof["setup"]
        and sha(file) == proof["records"][label]
        and rec["data"] == sha(file.with_suffix(".npz")),
        "Unpaired baseline",
    )
    return load_arrays(file.with_suffix(".npz"))


def run(base, dest, policies):
    from qlk711.network import load
    from qlk711.physics import Physics, session

    lock, proof, prior, spec = initial(base)
    seal(dest / "setup.json", spec)
    signature = sha(dest / "setup.json")
    completed = {p: {} for p in policies}
    with session(dest, spec["cpu"]["backend"]) as (o, net, env):
        require(env == spec["cpu"], "Use the same CPU environment")
        sim = Physics(o, net)
        follow = stepper(sim)
        refs = {VAL: sim.validation, **{p: sim.test_reference(p) for p in TEST}}
        for role, seed in product(ROLES, SEEDS):
            a, b, n = lock["choices"][role]
            params = load(*snapshot(base, lock, Arm(a, b, seed), n))
            for mw, r in refs.items():
                first = as_state((r["states"][0], r["posts"][0]))
                advance = follow(params, mw)
                for rule in RULES:
                    label = file_label(str(mw), role + str(seed), rule)
                    control = baseline(base, label, proof)
                    for name in policies:
                        root = output(dest / name)
                        fp = root / (label + ".json")
                        data = fp.with_suffix(".npz")
                        saved = dict(
                            setup=signature,
                            policy=name,
                            label=label,
                            source=proof["records"][label],
                        )
                        if not fp.exists():
                            cfg = Interval("fixed", SCHEMES[rule].start, policy=name)
                            try:
                                new = controller(
                                    first,
                                    advance,
                                    cfg,
                                    np.asarray(sim.weight),
                                    np.asarray(sim.scale),
                                )
                            except (ValueError, ArithmeticError) as error:
                                seal(fp, dict(**saved, complete=False, error=str(error)))
                            else:
                                compare(control, new, name)
                                save_arrays(data, **new)
                                seal(
                                    fp, dict(**saved, complete=True, arrays=sha(data), **work(new))
                                )
                        v = read(fp)
                        require(all(v[k] == z for k, z in saved.items()), "Ambiguous treatment")
                        if v["complete"]:
                            require(v["arrays"] == sha(data), "Saved intervention changed")
                            compare(control, load_arrays(data), name)
                        completed[name][label] = sha(fp)
                        print(
                            "CAP",
                            name,
                            len(completed[name]),
                            label,
                            v.get("calls"),
                            v.get("error", ""),
                            flush=True,
                        )
    for name, cells in completed.items():
        require(len(cells) == len(CELLS), "Incomplete interval cover")
        seal(dest / name / "complete.json", dict(setup=signature, policy=name, records=cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--policies", nargs="+", choices=tuple(CAPS), default=tuple(CAPS))
    args = parser.parse_args()
    require(len(set(args.policies)) == len(args.policies), "Duplicated intervention")
    folder = output(args.base / "time_sweep")
    with exclusive(folder):
        run(args.base, folder, args.policies)
