"""Post-hoc intervention on the interval of the largest paired temperature excursions."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import ROOT, exclusive, load_arrays, output, read, save_arrays, seal, sha
from multistep.protocol import TEST, VAL, require

from .design import SEEDS, Arm
from .forecast import as_state, file_label
from .freeze import dense_table, read_lock, snapshot
from .integrators import SCHEMES, TOL, Scheme, controller, work
from .joint_steps import stepper
from .metrics import detail, original, trace

RULES = ("resolved", "short")
BOUNDS = (14, 28)


class LocalRefinement(Scheme):
    def fixed(self, t):
        if BOUNDS[0] - TOL <= t < BOUNDS[1] - TOL:
            return 0.125
        return super().fixed(t)


def score(v, mw):
    z = v["internal_state"][v["targets"]]
    pr = original(mw, z)
    metrics = detail(pr)
    x = trace(pr)
    return dict(
        **metrics,
        **work(v),
        te_16_28=float(np.sqrt(x[7:14, 1].mean())),
        te_30_80=float(np.sqrt(x[14:, 1].mean())),
        te_16_28_peak=float(np.sqrt(x[7:14, 1].max())),
    )


def compare(a, b):
    early = BOUNDS[0] // 2
    n = int(a["targets"][early]) + 1
    require(int(b["targets"][early]) + 1 == n, "Pre-intervention step count changed")
    np.testing.assert_allclose(a["internal_t"][:n], b["internal_t"][:n], rtol=0, atol=1e-10)
    gap = float(np.max(abs(a["internal_state"][:n] / b["internal_state"][:n] - 1)))
    require(gap < 1e-10, "Pre-intervention trajectory changed")
    z = b["calls"]
    i = (z[:, 0] >= BOUNDS[0] - TOL) & (z[:, 0] < BOUNDS[1] - TOL)
    require(i.sum() >= 112 and max(z[i, 2]) <= 0.125 + TOL, "Missed local cap")
    return gap


def run(base, dest):
    from qlk711.network import load
    from qlk711.physics import Physics, session

    lock, digest = read_lock(base)
    prev = base / "joint_steps"
    meta = read(prev / "complete.json")
    before = read(prev / "setup.json")
    require(
        before["lock"] == digest
        and meta["setup"] == sha(prev / "setup.json")
        and all(sha(ROOT / "four" / (k + ".py")) == v for k, v in before["files"].items()),
        "Wrong matched evaluation",
    )
    proof = {}
    rows = []
    with session(dest, before["env"]["backend"]) as (o, net, env):
        require(before["env"] == env, "Need the same solver environment")
        seal(
            dest / "setup.json",
            dict(
                control=sha(prev / "complete.json"),
                lock=digest,
                code=sha(Path(__file__)),
                protocol=sha(ROOT / "four/MIDPOINT.zh-CN.md"),
                bounds=BOUNDS,
                rules=RULES,
                env=env,
            ),
        )
        setup = sha(dest / "setup.json")
        sim = Physics(o, net)
        start = stepper(sim)
        refs = {VAL: sim.validation, **{p: sim.test_reference(p) for p in TEST}}
        for role, seed in product(("primary", "reference"), SEEDS):
            a, b, n = lock["choices"][role]
            p = load(*snapshot(base, lock, Arm(a, b, seed), n))
            for mw, ref in refs.items():
                init = as_state((ref["states"][0], ref["posts"][0]))
                advance = start(p, mw)
                for rule in RULES:
                    label = file_label(str(mw), role + str(seed), rule)
                    fp = prev / (label + ".json")
                    source = read(fp)
                    require(
                        meta["records"][label] == sha(fp)
                        and source["binding"] == meta["setup"]
                        and source["case"] == str(mw)
                        and source["key"] == role + str(seed)
                        and source["scheme"] == rule,
                        "Unpaired control",
                    )
                    marker = dest / f"{label}.json"
                    path = marker.with_suffix(".npz")
                    if not marker.exists():
                        spec = LocalRefinement("fixed", SCHEMES[rule].start)
                        try:
                            data = controller(
                                init, advance, spec, np.asarray(sim.weight), np.asarray(sim.scale)
                            )
                        except (ArithmeticError, ValueError) as exc:
                            seal(
                                marker,
                                dict(
                                    complete=False, binding=setup, control=sha(fp), error=str(exc)
                                ),
                            )
                        else:
                            save_arrays(path, **data)
                            seal(
                                marker,
                                dict(complete=True, binding=setup, control=sha(fp), data=sha(path)),
                            )
                    result = read(marker)
                    require(
                        result["binding"] == setup and result["control"] == sha(fp),
                        "Stale local replay",
                    )
                    proof[label] = sha(marker)
                    head = dict(role=role, seed=seed, power=mw, rule=rule)
                    scores = []
                    raw = []
                    for mode, file, r in [
                        ("original", fp.with_suffix(".npz"), source),
                        ("refined", path, result),
                    ]:
                        entry = dict(
                            **head, mode=mode, complete=r["complete"], error=r.get("error")
                        )
                        if r["complete"]:
                            require(sha(file) == r["data"], "Changed replay array")
                            v = load_arrays(file)
                            entry.update(score(v, mw))
                            raw.append(v)
                        scores.append(entry)
                    if len(raw) == 2:
                        gap = compare(*raw)
                        for r in scores:
                            r["before_gap"] = gap
                    rows.extend(scores)
                    print("LOCAL", label, *(r.get("te_keV") for r in scores), flush=True)
    dense_table(dest / "effects.csv", rows)
    seal(
        dest / "complete.json",
        dict(
            setup=setup,
            records=proof,
            scores=sha(dest / "effects.csv"),
            failures=sum(not r["complete"] for r in rows),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    args = cli.parse_args()
    dest = output(args.base / "midpoint")
    with exclusive(dest):
        run(args.base, dest)
