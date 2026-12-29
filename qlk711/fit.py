"""Slurm entry point for paired training. No held-out data are loaded by this command."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from time import perf_counter, time

import jax
import numpy as np

from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
    writer,
)
from multistep.protocol import CANDIDATES, CLIP, SEED, UPDATES, VAL, plan_at, require
from multistep.resources import monitor
from multistep.selection import validate_steps

from .checks import acceptance
from .flux import training
from .network import initialize, save, validate
from .physics import session
from .protocol import base_arms, choose, draw, schedule711, structures, winners
from .rollout import Simulator, unpack
from .warm import FILES, code_hashes, frozen

FIT_FILES = (*FILES, "rollout", "checks", "protocol", "fit")


def goals(plan, origin):
    return [origin + 2 * (j + 1) for j in plan.indices]


class Run:
    def __init__(self, folder, sim, arm, base, arrays, phase, binding, rng):
        self.folder = folder
        self.sim = sim
        self.arm = arm
        self.arrays = arrays
        self.initial = initialize(base, arm.variant)
        self.phase = phase
        self.key = dict(config=binding, name=arm.key)
        self.rng = rng

    def begin(self):
        return self.initial, self.sim.tx.init(self.initial)

    def batch(self, i):
        return self.sim.draw_batch(self.sim.train, self.arrays["point"][i])

    def store(self, path, state, hist, vals):
        with writer(path) as stream:
            pickle.dump(
                dict(
                    key=self.key,
                    cursor=len(hist),
                    state=jax.device_get(state),
                    history=hist,
                    validations=vals,
                    rng=self.rng,
                ),
                stream,
                protocol=5,
            )

    def reload(self, path):
        with path.open("rb") as stream:
            row = pickle.load(stream)
        require(row["key"] == self.key and row["rng"] == self.rng, "Run binding or RNG changed")
        cursor, hist, vals = row["cursor"], row["history"], row["validations"]
        require(
            0 <= cursor <= UPDATES
            and [h["update"] for h in hist] == list(range(1, cursor + 1))
            and [v["update"] for v in vals] == [j for j in CANDIDATES if j <= cursor],
            "Invalid cursor",
        )
        p, opt = jax.device_put(row["state"])
        validate(p, self.arm.variant)
        require(int(opt[1].count) == cursor, "Adam cursor changed")
        return (p, opt), hist, vals

    def step(self, state, i):
        arm, sim = self.arm, self.sim
        p, opt = state
        mw, t0 = draw(arm, self.arrays, i)
        plan = plan_at(arm.method, self.arrays, i)
        args = sim.arguments(mw, t0, plan, arm)
        batch = jax.block_until_ready(self.batch(i))
        started = time()
        tic = perf_counter()
        (objective, (ev, channels)), gt = sim.gradient(p, *args)
        (local, fluxes), gl = sim.aux(p, batch, np.float64(arm.local))
        new, adam, norm, ngt, ngl, dot, layers = jax.block_until_ready(
            sim.apply(p, opt, gt, gl, np.float64(arm.lr))
        )
        jax.block_until_ready((objective, ev, channels, local, fluxes))
        seconds = perf_counter() - tic
        steps, _ = unpack(ev, goals(plan, t0), sim.cap)
        vals = np.asarray(
            jax.device_get([objective, local, norm, ngt, ngl, dot, *channels, *fluxes, *layers])
        )
        if not (all(r["ok"] for r in steps) and np.isfinite(vals).all()):
            write(
                self.folder / f"failure_{i + 1:03}.json",
                dict(
                    key=self.key,
                    update=i + 1,
                    power=mw,
                    start=t0,
                    steps=steps,
                    values=[float(v) if np.isfinite(v) else None for v in vals],
                ),
            )
            raise ArithmeticError(f"Rejected {arm.key} update {i + 1}")
        validate_steps(steps, goals(plan, t0), sim.cap)
        item = dict(
            update=i + 1,
            power=mw,
            start=t0,
            resets=plan.resets,
            started=started,
            seconds=seconds,
            steps=steps,
            trajectory=float(objective),
            profile_mse=np.asarray(channels).tolist(),
            local=float(local),
            fluxes=np.asarray(fluxes).tolist(),
            total=float(objective) + float(local),
            norm=float(norm),
            clipped=bool(norm > CLIP),
            trajectory_norm=float(ngt),
            point_norm=float(ngl),
            dot=float(dot),
            layer_norms=np.asarray(layers).tolist(),
        )
        return (new, adam), item

    def snapshot(self, p, n):
        return save(self.folder / f"params_{n:03}.npz", p, self.arm.variant)

    def evaluate(self, p, n):
        snapshot = self.snapshot(p, n)
        started = time()
        info, pred, truth = self.sim.predict(p, self.sim.validation)
        point = np.asarray(self.sim.point(p, self.sim.val))
        require(np.isfinite(point).all(), "Non-finite flux on validation")
        if info["complete"]:
            validate_steps(info["steps"], list(range(2, 81, 2)), 128)
        path = self.folder / f"val_{n:03}.npz"
        save_arrays(path, prediction=pred, reference=truth)
        record = dict(
            **info,
            update=n,
            snapshot=snapshot,
            started=started,
            point=point.tolist(),
            profiles=sha(path),
            key=self.key,
        )
        write(path.with_suffix(".json"), record)
        print(
            "VAL",
            self.arm.key,
            n,
            info["score"],
            info["metrics"].get("te_keV"),
            "end",
            info["end_s"],
            flush=True,
        )
        return record

    def train(self, stop):
        arm, folder = self.arm, self.folder
        done = folder / "result.json"
        resume = folder / "resume.pkl"
        if done.exists():
            require(read(done)["key"] == self.key, "Old completed run")
            return
        if resume.exists():
            state, hist, vals = self.reload(resume)
            print("RESUME", arm.key, len(hist), flush=True)
        else:
            state = self.begin()
            hist = []
            vals = [self.evaluate(state[0], 0)]
            self.store(resume, state, hist, vals)
        for i in range(len(hist), stop):
            state, row = self.step(state, i)
            hist.append(row)
            n = i + 1
            if n in CANDIDATES:
                vals.append(self.evaluate(state[0], n))
            elif n == arm.method.matched_update:
                self.snapshot(state[0], n)
            if n % 5 == 0 or n == 1 or n == stop:
                self.store(resume, state, hist, vals)
                print(
                    "TRAIN",
                    arm.key,
                    n,
                    "total",
                    round(row["total"], 7),
                    "time",
                    round(row["seconds"], 3),
                    "segments",
                    len(row["steps"]),
                    "peak",
                    max(z["accepted"] for z in row["steps"]),
                    flush=True,
                )
        if stop != UPDATES:
            return
        weight_diff = {
            name: {
                field: float(np.linalg.norm(np.asarray(v) - np.asarray(self.initial[name][field])))
                for field, v in leaf.items()
            }
            for name, leaf in state[0].items()
        }
        require(
            all(np.isfinite(d) and d > 0 for layer in weight_diff.values() for d in layer.values()),
            "Not all layer tensors changed",
        )
        write(folder / "history.json", hist)
        choice = choose(vals)
        receipt = dict(
            key=self.key,
            validation={str(v["update"]): sha(folder / f"val_{v['update']:03}.json") for v in vals},
            history=sha(folder / "history.json"),
            checks=sha(folder / "check.json"),
            changes=weight_diff,
            selected=choice,
            finished=time(),
        )
        if arm.method.matched_update:
            ix = arm.method.matched_update
            file = folder / f"params_{ix:03}.npz"
            receipt["matched"] = dict(
                update=ix, snapshot=dict(file=file.name, variant=arm.variant, sha256=sha(file))
            )
        seal(done, receipt)
        print(
            "SELECTED",
            arm.key,
            [(k, v["update"], v["score"], v["metrics"]["te_keV"]) for k, v in choice.items()],
            flush=True,
        )


def inspect_arm(folder, binding, arm, arrays, cap):
    key = dict(config=binding, name=arm.key)
    record = read(folder / "result.json")
    require(
        record["key"] == key
        and record["checks"] == sha(folder / "check.json")
        and record["history"] == sha(folder / "history.json"),
        "Changed fit",
    )
    check = read(folder / "check.json")
    require(
        check["binding"] == key and check["passed"] and check["restart_equal"],
        "Invalid acceptance record",
    )
    hist = read(folder / "history.json")
    require(len(hist) == UPDATES, "Incomplete fit")
    for i, r in enumerate(hist):
        plan = plan_at(arm.method, arrays, i)
        mw, t = draw(arm, arrays, i)
        require(
            r["power"] == mw
            and r["start"] == t
            and r["update"] == i + 1
            and tuple(r["resets"]) == plan.resets,
            "Wrong origin or mask",
        )
        validate_steps(r["steps"], goals(plan, t), cap)
        require(
            r["clipped"] == (r["norm"] > CLIP) and r["total"] == r["trajectory"] + r["local"],
            "Invalid training record",
        )
    rows = []
    for i in CANDIDATES:
        path = folder / f"val_{i:03}.json"
        require(sha(path) == record["validation"][str(i)], "Validation record changed")
        v = read(path)
        require(
            v["update"] == i
            and v["key"] == key
            and v["power"] == VAL
            and v["profiles"] == sha(path.with_suffix(".npz"))
            and v["snapshot"]["file"] == f"params_{i:03}.npz"
            and v["snapshot"]["variant"] == arm.variant,
            "Validation binding changed",
        )
        if v["complete"]:
            validate_steps(v["steps"], list(range(2, 81, 2)), 128)
        require(sha(folder / v["snapshot"]["file"]) == v["snapshot"]["sha256"], "Weight digest changed")
        rows.append(v)
    require(record["selected"] == choose(rows), "Inconsistent 19 MW choice")
    if arm.method.matched_update:
        snap = record["matched"]
        require(
            snap["update"] == arm.method.matched_update
            and snap["snapshot"]["sha256"] == sha(folder / snap["snapshot"]["file"]),
            "Equal-cost snapshot changed",
        )
    return record


def freeze(root, folder, arms, phase, verify=False):
    cfg = read(folder / "design.json")
    binding = sha(folder / "design.json")
    require(
        cfg["phase"] == phase
        and cfg["arms"] == [arm.as_dict() for arm in arms]
        and cfg["schedule"] == sha(folder / "schedule.npz")
        and cfg["warm"] == sha(root / "warm/lock.json")
        and cfg["code"] == code_hashes(FIT_FILES),
        "Design changed",
    )
    arrays = load_arrays(folder / "schedule.npz")
    planned, _ = schedule711(302209, cfg["seed"])
    for k, v in planned.items():
        np.testing.assert_array_equal(v, arrays[k])
    records = {}
    for arm in arms:
        record = inspect_arm(folder / arm.key, binding, arm, arrays, cfg["train_cap"])
        records[arm.key] = record["selected"]
    baseline = read(root / "warm/official.json")["score"]
    lock = dict(
        binding=binding,
        records=records,
        winners=winners(records, baseline),
        hashes={a.key: sha(folder / a.key / "result.json") for a in arms},
    )
    path = folder / "lock.json"
    if verify:
        require(read(path) == lock, "Mismatched freeze")
    else:
        seal(path, lock)
    return lock


def perform(
    root, folder, arms, phase, backend, cap, seed, stop=UPDATES, dt=2.0, parent=None, first_only=False
):
    require(
        1 <= stop <= UPDATES and 1 <= cap <= 128 and len(arms) == len(set(a.key for a in arms)),
        "Invalid design",
    )
    train, val, _ = training(root / "data")
    arrays, rng = schedule711(len(train.x), seed)
    schedule_file = folder / "schedule.npz"
    if not schedule_file.exists():
        save_arrays(schedule_file, **arrays)
    for k, v in load_arrays(schedule_file).items():
        np.testing.assert_array_equal(v, arrays[k])
    seal(folder / "rng.json", rng)
    with session(folder, backend) as (o, net, env):
        initial = {key: frozen(root, key)[0] for key in sorted(set(a.init for a in arms))}
        design = dict(
            phase=phase,
            seed=seed,
            schedule=sha(schedule_file),
            rng=sha(folder / "rng.json"),
            arms=[a.as_dict() for a in arms],
            warm=sha(root / "warm/lock.json"),
            train_cap=cap,
            eval_cap=128,
            tolerance=1e-5,
            dt=dt,
            env=env,
            code=code_hashes(FIT_FILES),
            parent=parent,
            objectives=["minimum 19 MW score", "minimum 19 MW Te RMSE"],
            updates=UPDATES,
            candidates=CANDIDATES,
            batch=256,
            optimizer="reset Adam per arm, clip global norm before Adam (1.0)",
        )
        seal(folder / "design.json", design)
        binding = sha(folder / "design.json")
        sim = Simulator(o, net, train, val, cap, dt)
        checked = set()
        for i, arm in enumerate(arms):
            exp = Run(output(folder / arm.key), sim, arm, initial[arm.init], arrays, phase, binding, rng)
            check = exp.folder / "check.json"
            if not check.exists() or not read(check).get("passed"):
                acceptance(exp, arm.variant not in checked, check)
            proof = read(check)
            require(proof["passed"] and proof["binding"] == exp.key, "Reused checks are stale")
            checked.add(arm.variant)
            exp.train(stop)
            if first_only:
                return
            if phase == "matrix" and i == 5 and stop == UPDATES:
                records = {
                    a.key: inspect_arm(folder / a.key, binding, a, arrays, cap)["selected"]
                    for a in arms[:6]
                }
                seal(folder / "first.json", dict(binding=binding, records=records))
                print("FIRST SIX LOCKED", flush=True)
        if stop == UPDATES:
            lock = freeze(root, folder, arms, phase)
            print("LOCKED", phase, lock["winners"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=["matrix", "structures"])
    parser.add_argument("--backend", default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--cap", type=int, default=32)
    parser.add_argument("--stop", type=int, default=UPDATES)
    parser.add_argument("--first-only", action="store_true")
    parser.add_argument("--matrix", default="matrix")
    parser.add_argument("--name")
    args = parser.parse_args()
    root = output(args.root)
    folder = output(root / (args.name or args.phase))
    parent = None
    with exclusive(folder), monitor(root, folder.name, args.backend):
        arms = base_arms()
        if args.phase == "structures":
            path = root / args.matrix
            key = freeze(root, path, arms, "matrix", True)["winners"]["score"]
            parent = dict(matrix=path.name, digest=sha(path / "lock.json"), selected=key)
            arms = structures(key)
        perform(
            root,
            folder,
            arms,
            args.phase,
            args.backend,
            args.cap,
            SEED,
            args.stop,
            parent=parent,
            first_only=args.first_only,
        )


if __name__ == "__main__":
    main()
