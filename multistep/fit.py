"""Train one method at a time. A partial update never becomes the restart point."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, time

import jax
import numpy as np

from .files import method_dir, read, seal, sha, write, writer
from .protocol import (
    CANDIDATES,
    CLIP,
    SEED,
    TRAIN_CAP,
    UPDATES,
    Method,
    plan_at,
    require,
    select,
)
from .solver import Solver, diagnostics


def save_resume(path: Path, key: dict, rng: dict, state, history: list, validations: list) -> None:
    # All draws have already been made. The post-generation states, schedule
    # digest and next row together are sufficient for exact restart.
    record = dict(
        key=key,
        rng=rng,
        cursor=len(history),
        state=jax.device_get(state),
        history=history,
        validations=validations,
    )
    with writer(path) as stream:
        pickle.dump(record, stream, protocol=5)


def restore(path: Path, key: dict, rng: dict):
    """Read only our own, trusted run directories."""
    with path.open("rb") as stream:
        record = pickle.load(stream)
    require(record["key"] == key and record["rng"] == rng, "Checkpoint binding changed")
    i = record["cursor"]
    history, vals = record["history"], record["validations"]
    require(
        0 <= i <= UPDATES and [v["update"] for v in history] == list(range(1, i + 1)),
        "Invalid restart cursor",
    )
    require([v["update"] for v in vals] == [c for c in CANDIDATES if c <= i], "Incomplete validation history")
    params, opt = jax.device_put(record["state"])
    require(int(opt[1][0].count) == i, "Adam step inconsistent with checkpoint")
    return (params, opt), history, vals


@dataclass
class Experiment:
    solver: Solver
    out: Path
    schedule: dict
    rng: dict
    binding: str

    def key(self, method: Method) -> dict:
        return dict(
            binding=self.binding, method=method.name, seed=SEED, schedule=sha(self.out / "schedule.npz")
        )

    def initial_state(self):
        p = self.solver.initial
        return p, self.solver.tx.init(p)

    def step(self, method: Method, state, i: int):
        params, optimizer = state
        mw, t0 = map(int, self.schedule["starts"][i])
        plan = plan_at(method, self.schedule, i)
        args = self.solver.window(mw, t0, plan)
        batch = self.solver.batch(self.schedule["point"][i])
        jax.block_until_ready(batch)
        started = time()
        t = perf_counter()
        (trajectory, raw), gt = self.solver.gradient(params, *args)
        (local, (flux, gamma)), ga = self.solver.aux(params, *batch)
        result = self.solver.apply(params, optimizer, gt, ga)
        new, opt, norm, norms, traj_norms = jax.block_until_ready(result)
        jax.block_until_ready((trajectory, raw, local, flux, gamma))
        seconds = perf_counter() - t
        trace, _ = diagnostics(raw, [t0 + 2 * (j + 1) for j in plan.indices], TRAIN_CAP)
        values = [trajectory, local, flux, gamma, norm, *norms.values(), *traj_norms.values()]
        if not (
            len(trace) == method.segments
            and all(r["ok"] for r in trace)
            and np.isfinite(np.asarray(jax.device_get(values))).all()
        ):
            bad = dict(
                update=i + 1,
                power=mw,
                start_s=t0,
                steps=trace,
                values=[float(v) if np.isfinite(float(v)) else None for v in values],
            )
            write(method_dir(self.out, method) / f"failure_{i + 1:03}.json", bad)
            raise ArithmeticError(f"{method.name} update {i + 1} rejected, see failure record")
        row = dict(
            update=i + 1,
            power=mw,
            start_s=t0,
            index=int(self.schedule["windows"][i]),
            resets=list(plan.resets),
            started=started,
            seconds=seconds,
            steps=trace,
            trajectory=float(trajectory),
            local=float(local),
            flux=float(flux),
            gamma=float(gamma),
            total=float(trajectory) + float(local),
            norm=float(norm),
            clipped=float(norm) > CLIP,
            norms={k: float(v) for k, v in norms.items()},
            trajectory_norms={k: float(v) for k, v in traj_norms.items()},
        )
        return (new, opt), row

    def snapshot(self, folder: Path, params, i: int) -> dict:
        path = folder / f"params_{i:03}.pkl"
        source = self.solver.original
        digest = source.verify_params(params)
        if not path.exists():
            source.q.save_params(path, params)
        require(source.verify_params(source.load_params(path)) == digest, f"Changed {path}")
        return dict(file=path.name, sha256=sha(path), tree=digest)

    def validate(self, method: Method, params, i: int) -> dict:
        folder = method_dir(self.out, method)
        snapshot = self.snapshot(folder, params, i)
        started = time()
        result, _, _ = self.solver.predict(params, self.solver.validation)
        loss, (flux, gamma) = self.solver.point_score(params, *self.solver.point_val)
        require(np.isfinite([float(loss), float(flux), float(gamma)]).all(), "Bad point validation")
        info = dict(
            result,
            update=i,
            started=started,
            snapshot=snapshot,
            point_val=dict(loss=float(loss), flux=float(flux), gamma=float(gamma)),
        )
        write(folder / f"val_{i:03}.json", info)
        print(
            "VALIDATE",
            method.name,
            i,
            result["score"],
            result["end_s"],
            f"{result['seconds']:.3f}s",
            flush=True,
        )
        return info

    def train(self, method: Method, stop: int = UPDATES) -> None:
        require(1 <= stop <= UPDATES, "Invalid stopping point")
        folder = method_dir(self.out, method)
        folder.mkdir(parents=True, exist_ok=True)
        before = time()
        key = self.key(method)
        done = folder / "result.json"
        if done.exists():
            require(read(done)["key"] == key, "Attempt to change completed run")
            print("ALREADY COMPLETE", method.name, flush=True)
            return
        resume = folder / "resume.pkl"
        if resume.exists():
            state, history, vals = restore(resume, key, self.rng)
            print("RESUME", method.name, len(history), flush=True)
        else:
            state = self.initial_state()
            history, vals = [], [self.validate(method, state[0], 0)]
            save_resume(resume, key, self.rng, state, history, vals)
        for i in range(len(history), stop):
            state, row = self.step(method, state, i)
            history.append(row)
            n = i + 1
            if n in CANDIDATES:
                vals.append(self.validate(method, state[0], n))
            elif n == method.matched_update:
                self.snapshot(folder, state[0], n)
            if n == 1 or n % 5 == 0 or n == stop:
                save_resume(resume, key, self.rng, state, history, vals)
                write(folder / "progress.json", dict(method=method.name, updated=time(), last=row))
                print(
                    "TRAIN",
                    method.name,
                    n,
                    row["power"],
                    row["start_s"],
                    f"loss={row['total']:.8f} grad={row['norm']:.5f} {row['seconds']:.3f}s",
                    flush=True,
                )
        if len(history) != UPDATES:
            return
        best = select(vals)
        chosen = self.solver.original.load_params(folder / best["snapshot"]["file"])
        changes = self.solver.original.changes
        final = changes(self.solver.initial, state[0])
        require(self.solver.original.changed(final) == 64, "Some tensors never updated")
        write(folder / "history.json", history)
        matched = None
        if method.matched_update is not None:
            iu = method.matched_update
            p = self.solver.original.load_params(folder / f"params_{iu:03}.pkl")
            matched = dict(update=iu, snapshot=self.snapshot(folder, p, iu))
        result = dict(
            key=key,
            candidate_files={str(r["update"]): sha(folder / f"val_{r['update']:03}.json") for r in vals},
            history=sha(folder / "history.json"),
            updates=len(history),
            first_start=min(before, vals[0]["started"]),
            finished=time(),
            selected={k: best[k] for k in ("score", "update", "snapshot")},
            matched=matched,
            changes_final=final,
            changes_selected=changes(self.solver.initial, chosen),
        )
        seal(done, result)
        print("SELECTED", method.name, best["update"], best["score"], flush=True)
