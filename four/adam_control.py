"""Counterfactual and trained controls for constraining the actual Adam displacement.

Use the mean arm's exact 120 origins (including its recorded training-only E path).
A second fit always takes the unprojected direction scaled to the first fit's exact
step length. Both arms re-evaluate the two new proposals on that training window.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import ROOT, output, read, save_arrays, seal, sha, write
from multistep.protocol import TIMES, require
from multistep.resources import monitor
from multistep.selection import validate_steps
from qlk711.network import load, save
from qlk711.physics import session
from qlk711.rollout import unpack

from .audit import design, history
from .design import BUDGET, CAP, INITIAL, SAMPLERS, SEEDS, Arm
from .pilot import setup, sources
from .project import change, project
from .tasks import PLAN, TWO, derivatives, displacement
from .workers import ownership, subset

TREATMENTS = ("projected", "length")


def next_loss(sim, p, mw, t):
    v, (ev, vec) = sim.value(p, *sim.arguments(mw, t, PLAN, TWO))
    steps, _ = unpack(ev, [t + 2, t + 4], sim.cap)
    if not all(s["ok"] for s in steps) or not np.isfinite(v) or not np.isfinite(vec).all():
        return None
    validate_steps(steps, [t + 2, t + 4], sim.cap)
    return np.asarray(vec).tolist()


def info(before, p, jac, g):
    dots, norm = displacement(before, p, jac)
    n = float(norm)
    scale = np.maximum(n * np.sqrt(np.maximum(np.diag(g), 0.0)), 1e-35)
    return np.asarray(dots), n, np.asarray(dots) / scale


def train(sim, initial, adjust, source, seq, parent, dest, key, tag, reference):
    f = dest / key
    output(f)
    seal(
        f / "setup.json",
        dict(
            plan=tag,
            arm=key,
            original=sha(source / "done.json"),
            length_from=sha(parent / "history.json") if reference is not None else None,
        ),
    )
    cfg = sha(f / "setup.json")
    if (f / "done.json").exists():
        meta = read(f / "done.json")
        require(
            meta["config"] == cfg
            and meta["history"] == sha(f / "history.json")
            and meta["profiles"] == sha(f / "val.npz"),
            "Changed projected run",
        )
        load(f, meta["snapshot"])
        return read(f / "history.json")
    begin = perf_counter()
    p = initial
    opt = sim.tx.init(p)
    evidence = []
    for i, v in enumerate(read(source / "history.json")):
        mw, t = v["power"], v["start"]
        batch = sim.draw_batch(sim.train, seq["point"][i])
        row, (jac, g, gl) = derivatives(sim, p, mw, t, batch, verify=i == 0)
        proposal, opt, gn, *_ = sim.apply(p, opt, g, gl, np.float64(1e-6))
        gram = np.asarray(row["full"])
        b, length, cs = info(p, proposal, jac, gram)
        a, ratio = project(gram[:3, :3], b[:3], length)
        require(ratio > 1e-9 and np.isfinite(gn) and int(opt[1].count) == i + 1, "Bad projected step")
        goal = ratio * length if reference is None else reference[i]["length"]
        adjusted, matched = adjust(p, proposal, jac, a, np.float64(goal / length))
        _, dn, theta = info(p, adjusted, jac, gram)
        _, nmatch, matchcos = info(p, matched, jac, gram)
        np.testing.assert_allclose(nmatch, goal, rtol=5e-9, atol=2e-13)
        np.testing.assert_allclose(dn, ratio * length, rtol=5e-9, atol=2e-13)
        np.testing.assert_allclose(matchcos, cs, rtol=1e-7, atol=2e-9)
        require(np.min(theta[:3]) >= -1e-8, "First-order halfspace violation")
        if i == 0:
            np.testing.assert_allclose(row["loss"], v["loss"], rtol=1e-9, atol=1e-13)
        trial = next_loss(sim, adjusted, mw, t)
        comparison = next_loss(sim, matched, mw, t)
        observed = trial if reference is None else comparison
        require(observed is not None, "Updated training trajectory did not converge")
        actual = adjusted if reference is None else matched
        evidence.append(
            dict(
                step=i + 1,
                power=mw,
                start=t,
                before=row["loss"],
                norm=float(gn),
                terms=a.tolist(),
                length=dn if reference is None else nmatch,
                requested=goal,
                original_length=length,
                projection_ratio=ratio,
                original_cos=cs.tolist(),
                projected_cos=theta.tolist(),
                matched_cos=matchcos.tolist(),
                after_projection=trial,
                after_length=comparison,
                steps=row["steps"],
            )
        )
        p = actual
        if i == 0 or (i + 1) % 30 == 0:
            print("DISPLACEMENT", key, i + 1, ratio, round(perf_counter() - begin, 1), flush=True)
    require(len(evidence) == BUDGET, "Truncated projection trial")
    seconds = perf_counter() - begin
    snap = save(f / "params.npz", p, "mlp")
    meta, pred, truth = sim.predict(p, sim.validation)
    if meta["complete"]:
        validate_steps(meta["steps"], TIMES[1:], 128)
    save_arrays(f / "val.npz", prediction=pred, reference=truth)
    write(f / "history.json", evidence)
    seal(
        f / "done.json",
        dict(
            **meta,
            history=sha(f / "history.json"),
            snapshot=snap,
            profiles=sha(f / "val.npz"),
            config=cfg,
            training_seconds=seconds,
        ),
    )
    print("VALID", key, meta["score"], meta["metrics"].get("te_keV"), flush=True)
    return evidence


def run(args):
    base = args.base
    dest = output(base / "post_adam")
    pilot, digest, schedules = design(base)
    chosen = None
    if args.part is not None:
        require(
            tuple(args.seed) == SEEDS and tuple(args.sampler) == SAMPLERS,
            "Use the full grid with --part",
        )
        chosen = set(subset([(s, a) for s in SEEDS for a in SAMPLERS], args.part))
    with ownership(dest, args.part), session(dest, args.backend) as (o, net, env):
        sim, p = setup(o, net, args.old)
        seal(
            dest / "setup.json",
            dict(
                measured=digest,
                source=sources(),
                extra={
                    k: sha(ROOT / "four" / (k + ".py")) for k in ("project", "adam_control", "audit")
                },
                seeds=SEEDS,
                options=SAMPLERS,
                budget=BUDGET,
                cap=CAP,
                initial=INITIAL,
                arms=TREATMENTS,
                env=env,
            ),
        )
        sig = sha(dest / "setup.json")
        adjust = change()
        for seed in args.seed:
            seq = schedules[seed]
            for a in args.sampler:
                if chosen is not None and (seed, a) not in chosen:
                    continue
                arm = Arm(a, "mean", seed)
                source = base / "train" / arm.label
                require(
                    read(source / "config.json")["design"] == digest
                    and read(source / "done.json")["history"] == sha(source / "history.json"),
                    "Unmatched teacher",
                )
                history(pilot, arm, seq, read(source / "history.json"))
                baseline = None
                parent = dest / f"{a}-projected-{seed}"
                for method in TREATMENTS:
                    key = f"{a}-{method}-{seed}"
                    trajectory = train(sim, p, adjust, source, seq, parent, dest, key, sig, baseline)
                    if baseline is None:
                        baseline = trajectory
                    else:
                        np.testing.assert_allclose(
                            [v["length"] for v in baseline],
                            [v["length"] for v in trajectory],
                            rtol=1e-8,
                            atol=2e-13,
                        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("--sampler", nargs="+", choices=SAMPLERS, default=SAMPLERS)
    cli.add_argument("--seed", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    cli.add_argument(
        "--part",
        type=int,
        nargs=2,
        metavar=("INDEX", "COUNT"),
        help="Keep each projection and length control together",
    )
    args = cli.parse_args()
    with monitor(args.base, "post_adam", args.backend):
        run(args)
