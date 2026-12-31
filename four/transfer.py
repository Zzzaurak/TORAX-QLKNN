"""Cross continued point supervision with regime swaps at fixed D times and budget."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from multistep.files import ROOT, exclusive, output, read, save_arrays, seal, sha, write
from multistep.protocol import TIMES, VAL, require
from multistep.resources import monitor
from multistep.selection import validate_steps
from qlk711.network import load, save, validate
from qlk711.physics import session
from qlk711.rollout import unpack

from .design import BUDGET, CAP, INITIAL, SEEDS, Arm
from .expansion import CELLS, EPOCHS, UPDATES, label, orders
from .extra_windows import ExtraWindows, compare, load_refs
from .physical_data import TRAIN_EXTRA
from .pilot import setup, sources
from .tasks import PLAN, TWO


def start(base, pre, seed, warm):
    if pre == "none":
        return warm, INITIAL
    src = base / "rewarm" / pre
    record = read(src / f"s{seed}.json")
    cfg = read(src / "setup.json")
    require(
        record["seed"] == seed
        and record["setup"] == sha(src / "setup.json")
        and record["power"] == VAL
        and cfg["initial"] == INITIAL
        and cfg["regime"] == pre
        and record["updates"] == EPOCHS * UPDATES,
        "Unmatched continued pretraining",
    )
    return load(src, record["snapshot"]), record["snapshot"]["sha256"]


def trajectory(sim, banks, path, p, pre, kind, seed, initial, sig):
    import jax

    name = label(pre, kind, seed)
    folder = output(path / name)
    seq = orders(seed)
    seal(folder / "config.json", dict(group=sig, pre=pre, kind=kind, seed=seed, initial=initial))
    key = sha(folder / "config.json")
    if (folder / "done.json").exists():
        saved = read(folder / "done.json")
        require(
            saved["config"] == key
            and saved["history"] == sha(folder / "history.json")
            and saved["profiles"] == sha(folder / "val.npz"),
            "Saved comparison changed",
        )
        load(folder, saved["snapshot"])
        return
    opt = sim.tx.init(p)
    history = []
    clock = perf_counter()
    for i in range(BUDGET):
        mw, t0 = map(int, seq["origins"][i])
        idx = int(seq["replaced"][i]) if kind == "mix" else -1
        case = TRAIN_EXTRA[idx] if idx >= 0 else str(mw)
        batch = sim.draw_batch(sim.train, seq["point"][i])
        if idx >= 0:
            (value, (ev, loss)), grad = banks.solve(p, case, t0)
        else:
            (value, (ev, loss)), grad = sim.gradient(p, *sim.arguments(mw, t0, PLAN, TWO))
        (aux, _), glocal = sim.aux(p, batch, np.float64(0.1))
        p, opt, norm, *_ = sim.apply(p, opt, grad, glocal, np.float64(1e-6))
        loss = np.asarray(loss)
        stops = [t0 + 2, t0 + 4]
        records, _ = unpack(ev, stops, CAP)
        validate_steps(records, stops, CAP)
        require(
            np.isfinite(loss).all() and np.isfinite(float(norm)) and int(opt[1].count) == i + 1,
            "Bad trajectory derivative",
        )
        np.testing.assert_allclose(float(value), loss.mean(), rtol=1e-10, atol=1e-14)
        history.append(
            dict(
                step=i + 1,
                t0=t0,
                power_slot=mw,
                case=case,
                loss=loss.tolist(),
                local=float(aux),
                gradient=float(norm),
                steps=records,
            )
        )
        if i == 0 or (i + 1) % 30 == 0:
            print("REGIME", name, i + 1, case, t0, round(perf_counter() - clock, 2), flush=True)
    jax.block_until_ready(p)
    validate(p, "mlp")
    trained = perf_counter() - clock
    require(
        sum(h["case"] in TRAIN_EXTRA for h in history) == (60 if kind == "mix" else 0),
        "Window substitutions",
    )
    snap = save(folder / "params.npz", p, "mlp")
    replay = None
    if pre == "none" and kind == "old":
        previous = path.parent / "train" / Arm("D", "mean", seed).label
        old = read(previous / "val_120.json")["snapshot"]
        before = load(previous, old)
        gap = max(
            float(np.max(abs(np.asarray(a) - np.asarray(b))))
            for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(p), strict=True)
        )
        require(gap < 1e-10, "Original D training did not replay")
        replay = dict(max_abs=gap, identical=old["sha256"] == snap["sha256"])
    meta, y, truth = sim.predict(p, sim.validation)
    if meta["complete"]:
        validate_steps(meta["steps"], TIMES[1:], 128)
    save_arrays(folder / "val.npz", prediction=y, reference=truth)
    write(folder / "history.json", history)
    seal(
        folder / "done.json",
        dict(
            config=key,
            snapshot=snap,
            replay=replay,
            training_seconds=trained,
            history=sha(folder / "history.json"),
            profiles=sha(folder / "val.npz"),
            **meta,
        ),
    )
    print(
        "TRANSFER",
        name,
        meta["score"],
        meta["metrics"].get("te_keV"),
        meta["metrics"].get("ne_1e19_m3"),
        flush=True,
    )


def tasks(stage):
    held = (("none", "old"), ("old", "old"))
    if stage == "early":
        return held
    if stage == "rest":
        return tuple(k for k in CELLS if k not in held)
    return CELLS


def run(args):
    path = output(args.base / "transfer")
    with exclusive(path), session(path, args.backend) as (o, net, env):
        sim, warm = setup(o, net, args.old)
        cfg = dict(
            sources=sources(),
            initial=INITIAL,
            seeds=SEEDS,
            groups=CELLS,
            validation=VAL,
            updates=BUDGET,
            rate=1e-6,
            aux=0.1,
            cap=CAP,
            env=env,
            code={
                k: sha(ROOT / "four" / (k + ".py"))
                for k in ("transfer", "expansion", "extra_windows", "features", "rewarm", "scenario")
            },
        )
        seal(path / "setup.json", cfg)
        if not (path / "provider.json").exists():
            checks = compare(sim, warm)
            seal(path / "provider.json", dict(checks=checks, setup=sha(path / "setup.json")))
        if args.stage == "check":
            return
        more = None
        selected = tasks(args.stage)
        if any(kind == "mix" for pre, kind in selected):
            inputs, proof = load_refs(args.base, args.reference)
            more = ExtraWindows(sim, inputs)
            seal(path / "references.json", proof)
        for pre, kind in selected:
            sig = sha(path / "setup.json")
            entry = path / (pre + "-" + kind + ".json")
            seal(
                entry,
                dict(
                    setup=sig,
                    test=sha(path / "provider.json"),
                    pre=pre,
                    kind=kind,
                    references=sha(path / "references.json") if kind == "mix" else None,
                    rewarm=sha(args.base / "rewarm" / pre / "setup.json") if pre != "none" else None,
                ),
            )
            for seed in args.seed:
                p, init = start(args.base, pre, seed, warm)
                trajectory(sim, more, path, p, pre, kind, seed, init, sha(entry))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    cli.add_argument("--reference", type=Path, help="Physical runs used for the expansion pairs")
    cli.add_argument("--stage", choices=("check", "early", "rest", "all"), default="all")
    cli.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = cli.parse_args()
    args.base = output(args.base)
    with monitor(args.base, "transfer_" + args.stage, args.backend):
        run(args)
