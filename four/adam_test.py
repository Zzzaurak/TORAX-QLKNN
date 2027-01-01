"""Fixed endpoint evaluation, matched displacement diagnostics and updated training losses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import TEST, TIMES, VAL, require
from multistep.selection import validate_steps

from . import adam_device
from .design import BUDGET, SAMPLERS, SEEDS, Arm
from .evaluate import predict
from .freeze import dense_table
from .metrics import detail, original, pooled

NAMES = ("projected", "length")
FIELDS = ("ti", "te", "ne")


def check(base, sampler, seed):
    root = adam_device.source(base, seed)
    src = base / "train" / Arm(sampler, "mean", seed).label
    origins = read(src / "history.json")
    anchor = root / f"{sampler}-projected-{seed}"
    displacement = None
    rows = []
    vals = []
    snapshots = []
    for token in NAMES:
        label = f"{sampler}-{token}-{seed}"
        a = root / label
        cfg = read(a / "setup.json")
        expected = sha(anchor / "history.json") if token == "length" else None
        require(
            cfg
            == dict(
                plan=sha(root / "setup.json"),
                arm=label,
                original=sha(src / "done.json"),
                length_from=expected,
            ),
            "Control configuration",
        )
        v = read(a / "done.json")
        s = v["snapshot"]
        require(
            v["history"] == sha(a / "history.json")
            and v["profiles"] == sha(a / "val.npz")
            and v["config"] == sha(a / "setup.json")
            and v["power"] == VAL
            and s["sha256"] == sha(a / s["file"]),
            "Changed control",
        )
        head = dict(sampler=sampler, strategy=token, seed=seed)
        stats = dict(**head, complete=v["complete"], power=VAL)
        if v["complete"]:
            validate_steps(v["steps"], TIMES[1:], 128)
            z = load_arrays(a / "val.npz")
            stats.update(detail(original(VAL, z["prediction"], z["reference"])))
            np.testing.assert_allclose(v["score"], stats["score"], rtol=1e-10)
        vals.append(stats)
        data = read(a / "history.json")
        lengths = [r["length"] for r in data]
        if displacement is None:
            displacement = lengths
        else:
            np.testing.assert_allclose(lengths, displacement, rtol=1e-8, atol=2e-13)
        require(len(data) == BUDGET, "Update count")
        for i, (row, old) in enumerate(zip(data, origins, strict=True)):
            t = old["start"]
            require(
                (row["step"], row["power"], row["start"]) == (i + 1, old["power"], t),
                "Changed replay window",
            )
            validate_steps(row["steps"], [t + 2, t + 4], 32)
            require(min(row["projected_cos"][:3]) >= -1e-8, "Invalid projected direction")
            for j, name in enumerate(FIELDS):
                prev = row["before"][j]
                a1 = row["after_projection"]
                a2 = row["after_length"]
                next_step = a1 if token == "projected" else a2
                rows.append(
                    dict(
                        **head,
                        update=i + 1,
                        task=name,
                        power=old["power"],
                        start=t,
                        proposed=row["original_cos"][j],
                        projected=row["projected_cos"][j],
                        length=row["length"],
                        uncorrected=row["original_length"],
                        ratio=row["projection_ratio"],
                        before=prev,
                        after=next_step[j],
                        increased=next_step[j] > prev,
                        paired_projected=None if a1 is None else a1[j],
                        paired_scaled=None if a2 is None else a2[j],
                    )
                )
        snapshots.append((label, s))
    return vals, rows, snapshots


def freeze(base, dest):
    root = base / "post_adam"
    plan = read(root / "setup.json")
    require(plan["measured"] == sha(base / "train/design.json"), "Original split changed")
    execution = adam_device.proof(base)
    vals = []
    records = []
    catalog = {}
    for a in SAMPLERS:
        for s in SEEDS:
            v, r, c = check(base, a, s)
            vals.extend(v)
            records.extend(r)
            catalog.update(dict(c))
    dense_table(dest / "validation.csv", vals)
    dense_table(dest / "updates.csv", records)
    seal(
        dest / "lock.json",
        dict(
            plan=sha(root / "setup.json"),
            snapshots=catalog,
            **({"cpu_order": execution} if execution is not None else {}),
            updates=sha(dest / "updates.csv"),
            validation=sha(dest / "validation.csv"),
        ),
    )
    summaries = []
    # These two proposals use the same old parameters and step length only on the projected path.
    for a in (*SAMPLERS, "all"):
        for name in FIELDS:
            z = [
                r
                for r in records
                if r["strategy"] == "projected"
                and r["task"] == name
                and (a == "all" or r["sampler"] == a)
            ]
            valid = [
                r for r in z if r["paired_projected"] is not None and r["paired_scaled"] is not None
            ]

            def array(k, rows=valid):
                return np.array([v[k] for v in rows])

            u, b, c = array("before"), array("paired_projected"), array("paired_scaled")
            summaries.append(
                dict(
                    sampler=a,
                    task=name,
                    total=len(z),
                    paired=len(valid),
                    violated=np.mean(array("proposed") < -1e-8),
                    post=np.mean(array("projected") < -1e-8),
                    same_length_increase=np.mean(c > u),
                    project_increase=np.mean(b > u),
                    project_lower=np.mean(b < c - 1e-14),
                    project_higher=np.mean(b > c + 1e-14),
                    length_fraction=array("ratio").mean(),
                    loss_shift=np.mean(b - c),
                )
            )
    dense_table(dest / "instant.csv", summaries)
    return catalog


def run(base, dest, backend):
    from qlk711.network import load
    from qlk711.physics import Physics, session
    from qlk711.schemes import SCHEMES

    catalog = freeze(base, dest)
    cases = []
    scores = []
    with session(dest, backend) as (o, net, env):
        seal(
            dest / "setup.json",
            dict(selection=sha(dest / "lock.json"), env=env, code=sha(Path(__file__))),
        )
        sim = Physics(o, net, SCHEMES["resolved"][0])
        refs = {k: sim.test_reference(k) for k in TEST}
        for label, snap in sorted(catalog.items()):
            a, kind, seed = label.split("-")
            s = dict(sampler=a, strategy=kind, seed=int(seed))
            folder = output(dest / label)
            seal(folder / "setup.json", dict(config=sha(dest / "setup.json"), key=label, snapshot=snap))
            sig = sha(folder / "setup.json")
            p = load(adam_device.source(base, int(seed)) / label, snap)
            ok = []
            for mw, ref in refs.items():
                row, profile = predict(sim, p, ref, folder / str(mw), sig)
                cases.append(dict(**s, **row))
                if profile is not None:
                    ok.append(detail(profile))
            summary = dict(**s, complete=len(ok) == len(TEST))
            if summary["complete"]:
                summary.update(pooled(ok))
            scores.append(summary)
            print("DIRECTION TEST", label, summary.get("te_keV"), summary.get("ne_1e19_m3"), flush=True)
    dense_table(dest / "per_power.csv", cases)
    dense_table(dest / "per_seed.csv", scores)
    seal(
        dest / "done.json",
        dict(
            setup=sha(dest / "setup.json"),
            powers=sha(dest / "per_power.csv"),
            seed=sha(dest / "per_seed.csv"),
            failed=sum(not r["complete"] for r in cases),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = cli.parse_args()
    dest = output(args.base / "post_test")
    with exclusive(dest):
        run(args.base, dest, args.backend)
