"""Second stage. Freeze the 19 MW strategy before changing any hidden layers."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .files import (
    EX,
    HERE,
    REF,
    exclusive,
    load_arrays,
    method_dir,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
    write,
    writer,
)
from .protocol import (
    CANDIDATES,
    CLIP,
    EVAL_CAP,
    FLUX,
    FULL,
    GAMMA,
    SEED,
    TEST,
    TIMES,
    TRAIN_CAP,
    UPDATES,
    Method,
    plan_at,
    require,
    select,
)
from .resources import monitor
from .runtime import isolated
from .selection import lock, snapshot, validate_steps
from .variants import (
    BOTH,
    EPS,
    NORM,
    PLAIN,
    RESIDUAL,
    VARIANTS,
    WIDTH,
    VariantWeights,
    hidden_layers,
)


def choose_method(records: dict) -> Method:
    require(set(records) == {m.name for m in FULL}, "Complete the 12-method matrix first")
    # Only the 19 MW selection record enters this deterministic rule.
    scores = {m.name: records[m.name]["selected"]["score"] for m in FULL}
    require(all(np.isfinite(v) and v >= 0 for v in scores.values()), "Invalid parent choice")
    return min(FULL, key=lambda m: (scores[m.name], m.segments, m.name))


def parent_choice(parent: Path) -> tuple[Method, dict]:
    records = lock(parent, True, verify_only=True)["records"]
    method = choose_method(records)
    return method, records[method.name]["selected"]


def arms(cap: int) -> tuple:
    """After a training cap change, start all four arms again from B."""
    require(type(cap) is int and cap >= TRAIN_CAP, "Invalid training cap")
    return (RESIDUAL, NORM, BOTH) if cap == TRAIN_CAP else (NORM, BOTH, PLAIN, RESIDUAL)


@contextmanager
def training_limit(cap: int):
    """Set one static scan limit for every training call in this dedicated process.

    The original first-stage modules are content-addressed. Bind just the three
    imported training constants before any JIT tracing, restore them on exit, and
    leave the parent verifier, protocol and 128-step evaluation path unchanged.
    """
    from . import checks, fit, solver

    arms(cap)
    modules = (checks, fit, solver)
    require(all(m.TRAIN_CAP == TRAIN_CAP for m in modules), "Nested training cap change")
    try:
        for module in modules:
            module.TRAIN_CAP = cap
        yield
    finally:
        for module in modules:
            module.TRAIN_CAP = TRAIN_CAP


def configure(parent: Path, out: Path, method: Method, env: dict, cap: int) -> str:
    paths = ("architecture.py", "variants.py")
    binding = dict(
        parent=sha(parent / "lock_full.json"),
        method=method.name,
        seed=SEED,
        schedule=sha(parent / "schedule.npz"),
        env=env,
        train_cap=cap,
        eval_cap=EVAL_CAP,
        trained=[v.name for v in arms(cap)],
        normalization="affine LayerNorm after the third tanh; unit scale, zero bias",
        eps=EPS,
        correction_width=WIDTH,
        correction="Glorot tanh hidden; zero output",
        code={key: sha(HERE / key) for key in paths},
    )
    seal(out / "config.json", binding)
    return sha(out / "config.json")


def check_interface(solver, original, plain_output, params) -> dict:
    """Test both zero-readout identities on every training input and all eight outputs."""
    outputs = {}
    summary = {}
    for v in VARIANTS:
        p = params[v.name]
        y = np.asarray(original.q.predict(p, solver.point[0], solver.model))
        require(y.shape == (6653, 8) and np.isfinite(y).all(), "Invalid point prediction")
        outputs[v.name] = y
        summary[v.name] = dict(
            parameters=original.q.parameter_counts(p)["total"],
            initial=original.treehash(p),
            tensors=len(original.jax.tree.leaves(p)),
            point_train_max_abs_change=float(np.max(np.abs(y - plain_output))),
        )
    np.testing.assert_array_equal(plain_output, outputs[PLAIN.name])
    for base, enhanced in ((PLAIN, RESIDUAL), (NORM, BOTH)):
        np.testing.assert_array_equal(outputs[base.name], outputs[enhanced.name])
    require(not np.array_equal(outputs[PLAIN.name], outputs[NORM.name]), "Normalization did not activate")
    return dict(models=summary, rows=6653, zero_corrections_equal=True, fields=8)


def check_initial_profiles(solver, baseline, corrected) -> dict:
    """Check the zero-readout identity inside a free 19 MW solver trajectory."""
    from .checks import same_branch

    left, before, truth = solver.predict(baseline, solver.validation)
    right, after, target = solver.predict(corrected, solver.validation)
    require(left["complete"] and right["complete"], "Incomplete initial 19 MW rollout")
    np.testing.assert_array_equal(truth, target)
    np.testing.assert_allclose(before, after, rtol=1e-7, atol=1e-9)
    require(same_branch(left["steps"], right["steps"]) is None, "Correction altered solver path")
    return dict(
        same_branch=True,
        equal=bool(np.array_equal(before, after)),
        values=int(before.size),
        max_scaled_gap=float(np.max(np.abs(before - after) / np.asarray(solver.scale))),
    )


def train(parent: Path, out: Path, method: Method, binding: str, s, original, params, stop: int):
    from .checks import check_method, warmup
    from .fit import Experiment
    from .report import measured_peak

    arrays = load_arrays(parent / "schedule.npz")
    rng = read(parent / "rng.json")
    checks = out / "checks"
    checks.mkdir(exist_ok=True)
    cap = read(out / "config.json")["train_cap"]
    for v in arms(cap):
        p = params[v.name]
        directory = out / v.name
        directory.mkdir(exist_ok=True)
        s.initial = p
        s.original = VariantWeights(original, p)
        if not (directory / "schedule.npz").exists():
            with writer(directory / "schedule.npz") as stream:
                stream.write((parent / "schedule.npz").read_bytes())
        require(sha(parent / "schedule.npz") == sha(directory / "schedule.npz"), "Schedule changed")
        spec = dict(source=binding, variant=v.name, initial=s.original.verify_params(p))
        seal(directory / "binding.json", spec)
        exp = Experiment(s, directory, arrays, rng, sha(directory / "binding.json"))
        evidence = checks / f"{v.name}.json"
        print("ARCHITECTURE", v.name, method.name, flush=True)
        if not evidence.exists():
            initial = warmup(exp)
            check = check_method(exp, method, initial["validation"], directory)
            selectors = read(out / "interface.json")["models"]
            require(spec["initial"] == selectors[v.name]["initial"], "Wrong initial tree")
            if v.residual:
                before = PLAIN if v == RESIDUAL else NORM
                initial["zero_correction"] = check_initial_profiles(s, params[before.name], p)
                source = read(variant_folder(parent, out, before, method) / "val_000.json")
                np.testing.assert_allclose(
                    initial["validation"]["score"], source["score"], rtol=1e-10, atol=1e-13
                )
                require(
                    [r["accepted"] for r in source["steps"]]
                    == [r["accepted"] for r in initial["validation"]["steps"]],
                    "Correction altered solver path",
                )
            write(
                evidence,
                dict(
                    spec=spec,
                    initial=initial,
                    check=check,
                    peak=measured_peak(out, check["started"], check["finished"]),
                ),
            )
        proof = read(evidence)
        require(proof["spec"] == spec and proof["check"]["passed"], "Stale derivative check")
        exp.train(method, stop)


def verify_variant(out: Path, method: Method, v, binding: str, arrays) -> dict:
    directory = out / v.name
    info = read(out / "interface.json")["models"][v.name]
    spec = dict(source=binding, variant=v.name, initial=info["initial"])
    proof = read(out / "checks" / f"{v.name}.json")
    if v.residual:
        initial = proof["initial"]["zero_correction"]
        require(initial["same_branch"] and initial["values"] == 41 * 25 * 3, "Unverified initial trajectory")
    require(
        spec == read(directory / "binding.json") == proof["spec"]
        and proof["check"]["passed"]
        and proof["check"]["method"] == method.name
        and proof["check"]["resume"]["equal"],
        "Unverified architecture",
    )
    folder = method_dir(directory, method)
    result = read(folder / "result.json")
    history = read(folder / "history.json")
    config = read(out / "config.json")
    key = dict(
        binding=sha(directory / "binding.json"),
        method=method.name,
        seed=SEED,
        schedule=config["schedule"],
    )
    require(
        result["key"] == key
        and sha(directory / "schedule.npz") == key["schedule"]
        and result["updates"] == len(history) == UPDATES
        and result["history"] == sha(folder / "history.json"),
        "Invalid training history",
    )
    for i, row in enumerate(history):
        plan = plan_at(method, arrays, i)
        mw, t0 = arrays["starts"][i].tolist()
        require(
            row["power"] == mw
            and row["index"] == int(arrays["windows"][i])
            and row["start_s"] == t0
            and row["update"] == i + 1
            and row["resets"] == list(plan.resets),
            "Unpaired update",
        )
        validate_steps(row["steps"], [t0 + 2 * (j + 1) for j in plan.indices], config["train_cap"])
        require(
            row["clipped"] == (row["norm"] > CLIP)
            and row["seconds"] > 0
            and np.isfinite([row[k] for k in ("norm", "flux", "gamma", "trajectory", "total")]).all()
            and abs(row["local"] - FLUX * row["flux"] - GAMMA * row["gamma"]) < 1e-12
            and abs(row["total"] - row["local"] - row["trajectory"]) < 1e-12,
            "Invalid objective or clipping record",
        )
    changes = [
        x for net in result["changes_final"].values() for layer in net.values() for x in layer.values()
    ]
    require(
        len(changes) == info["tensors"] and np.all(np.isfinite(changes)) and min(changes) > 0,
        "A trainable tensor did not change",
    )
    candidates = []
    for i in CANDIDATES:
        path = folder / f"val_{i:03}.json"
        row = read(path)
        require(row["update"] == i and sha(path) == result["candidate_files"][str(i)], "Validation changed")
        snapshot(folder, row)
        if row["complete"]:
            validate_steps(row["steps"], TIMES[1:].tolist(), EVAL_CAP)
        else:
            require(row["score"] is None, "Incomplete validation scored")
        candidates.append(row)
    require(candidates[0]["snapshot"]["tree"] == info["initial"], "Wrong architecture initialization")
    winner = select(candidates)
    selected = {k: winner[k] for k in ("score", "update", "snapshot")}
    require(selected == result["selected"], "Selection mismatch")
    return dict(
        selected=selected, result=sha(folder / "result.json"), gate=sha(out / "checks" / f"{v.name}.json")
    )


def freeze(parent: Path, out: Path, method: Method, base: dict, *, verify_only: bool = False) -> dict:
    path = out / "lock.json"
    if verify_only:
        require(path.exists(), "Finish and lock the architecture fits before testing")
    cfg = read(out / "config.json")
    require(
        cfg["parent"] == sha(parent / "lock_full.json")
        and cfg["method"] == method.name
        and cfg["schedule"] == sha(parent / "schedule.npz"),
        "Parent experiment changed",
    )
    for key, digest in cfg["code"].items():
        require(sha(HERE / key) == digest, "Architecture driver changed")
    arrays = load_arrays(parent / "schedule.npz")
    trained = arms(cfg["train_cap"])
    require(cfg["trained"] == [v.name for v in trained] and cfg["eval_cap"] == EVAL_CAP, "Cap changed")
    records = {}
    if PLAIN not in trained:
        records[PLAIN.name] = dict(selected=base, result=sha(method_dir(parent, method) / "result.json"))
    for v in trained:
        records[v.name] = verify_variant(out, method, v, sha(out / "config.json"), arrays)
    seal(path, dict(records=records, config=sha(out / "config.json"), interface=sha(out / "interface.json")))
    print("ARCHITECTURES LOCKED", sha(path), flush=True)
    return records


def variant_folder(parent: Path, out: Path, v, method: Method) -> Path:
    trained = arms(read(out / "config.json")["train_cap"])
    return method_dir(out / v.name if v in trained else parent, method)


def forecast(parent, out, method, records, s, original, params):
    from .archive import cross_check, reference
    from .metrics import Profiles
    from .solver import host_reference

    folder = out / "predictions"
    folder.mkdir(exist_ok=True)
    models = {}
    digest = sha(out / "lock.json")
    for v in VARIANTS:
        chosen = records[v.name]["selected"]
        weights = original.load_params(snapshot(variant_folder(parent, out, v, method), chosen))
        verifier = VariantWeights(original, params[v.name])
        require(verifier.verify_params(weights) == chosen["snapshot"]["tree"], "Wrong architecture weights")
        validation, _, _ = s.predict(weights, s.validation)
        require(validation["complete"], "Incomplete locked architecture validation")
        np.testing.assert_allclose(validation["score"], chosen["score"], rtol=1e-10, atol=1e-13)
        models[v.name] = weights
        print("REPLAY", v.name, validation["score"], flush=True)
    for power in TEST:
        src = REF / f"{power}MW/torax_states_2s.pkl"
        verify_inputs([src])
        ref = host_reference(s.joint, src)
        require(ref["power_MW"] == power, "Wrong test case")
        grid, truth = reference(power)
        for v in VARIANTS:
            path = folder / f"{v.name}_{power}.npz"
            meta = path.with_suffix(".json")
            key = dict(lock=digest, name=v.name, power=power, restart=sha(src))
            if meta.is_file() and read(meta)["complete"]:
                require(
                    read(meta)["key"] == key and read(meta)["profiles"] == sha(path),
                    "Changed architecture run",
                )
                continue
            info, prediction, target = s.predict(models[v.name], ref)
            np.testing.assert_array_equal(target, truth)
            if not info["complete"]:
                write(meta, dict(info, key=key, profiles=None))
                print("INCOMPLETE", v.name, power, info["end_s"], flush=True)
                continue
            profiles = Profiles(
                power, **grid, scales=np.asarray(s.scale), prediction=prediction, reference=target
            )
            np.testing.assert_allclose(cross_check(profiles).mean(), info["score"], rtol=1e-12)
            if v == PLAIN:
                old = load_arrays(parent / "predictions" / f"{method.name}_{power}.npz")
                np.testing.assert_array_equal(old["reference"], truth)
                np.testing.assert_allclose(old["prediction"], prediction, rtol=1e-7, atol=1e-9)
            save_arrays(path, **profiles.arrays())
            write(meta, dict(info, key=key, profiles=sha(path)))
            print("TEST", v.name, power, info["score"], flush=True)
    seal(
        folder / "completed.json",
        {f"{v.name}_{mw}": sha(folder / f"{v.name}_{mw}.json") for v in VARIANTS for mw in TEST},
    )


def summary(parent: Path, out: Path, method: Method, records: dict):
    from .archive import cross_check, reference
    from .explorer import data_for_explorer, render
    from .metrics import TITLES, Profiles, pooled
    from .report import measured_peak

    folder = out / "predictions"
    completed = read(folder / "completed.json")
    choices = read(out / "interface.json")["models"]
    cap = read(out / "config.json")["train_cap"]
    totals, individual, validation, frames = [], [], [], []
    runs = {}
    for v in VARIANTS:
        history_folder = variant_folder(parent, out, v, method)
        result = read(history_folder / "result.json")
        history = read(history_folder / "history.json")
        for i in CANDIDATES:
            r = read(history_folder / f"val_{i:03}.json")
            validation.append(
                dict(
                    model=v.name,
                    update=i,
                    score=r["score"],
                    complete=r["complete"],
                    point=r["point_val"]["loss"],
                    steps=sum(step["accepted"] for step in r["steps"]),
                )
            )
        for power in TEST:
            key = f"{v.name}_{power}"
            path = folder / (key + ".npz")
            meta = path.with_suffix(".json")
            r = read(meta)
            require(
                sha(meta) == completed[key]
                and r["key"]["lock"] == sha(out / "lock.json")
                and r["key"]["name"] == v.name
                and r["key"]["power"] == power
                and r["key"]["restart"] == sha(REF / f"{power}MW/torax_states_2s.pkl")
                and r["power"] == power,
                "Mismatched test",
            )
            metrics = {k: None for k in (*TITLES, "coarse_score")}
            if r["complete"]:
                require(sha(path) == r["profiles"] and r["end_s"] == 80, "Changed stored profiles")
                validate_steps(r["steps"], TIMES[1:].tolist(), EVAL_CAP)
                run = Profiles.from_arrays(load_arrays(path))
                grid, truth = reference(power)
                require(run.power == power, "Power mismatch")
                for field, x in grid.items():
                    np.testing.assert_array_equal(getattr(run, field), x)
                np.testing.assert_array_equal(truth, run.reference)
                np.testing.assert_allclose(
                    run.scales, read(EX / "checks/training_windows.json")["scales"], rtol=1e-12
                )
                np.testing.assert_allclose(cross_check(run).mean(), r["score"], rtol=1e-12)
                metrics, trace = run.score()
                runs[v.name, power] = run, r["seconds"], sum(t["accepted"] for t in r["steps"])
                frames.extend(
                    dict(model=v.name, power=power, t_s=int(t), score=float(value))
                    for t, value in zip(TIMES[1:], trace, strict=True)
                )
                metrics["coarse_score"] = run.score(reference(power, coarse=True)[1])[0]["score"]
                if v == PLAIN:
                    baseline = load_arrays(parent / "predictions" / f"{method.name}_{power}.npz")
                    np.testing.assert_array_equal(baseline["reference"], truth)
                    np.testing.assert_allclose(baseline["prediction"], run.prediction, rtol=1e-7, atol=1e-9)
            else:
                require(r["score"] is None and r["profiles"] is None, "Incomplete test scored")
            individual.append(
                dict(
                    model=v.name,
                    power=power,
                    complete=r["complete"],
                    end_s=r["end_s"],
                    **metrics,
                    seconds=r["seconds"],
                    internal=sum(t["accepted"] for t in r["steps"]),
                )
            )
        group = [r for r in individual if r["model"] == v.name]
        done = sum(r["complete"] for r in group)
        metrics = pooled(group) if done == 3 else {k: None for k in TITLES}
        meta = records[v.name]["selected"]
        train_log = out if v in arms(cap) else parent
        peak = measured_peak(train_log, result["first_start"], result["finished"])
        intervals = [t for row in history for t in row["steps"]]
        totals.append(
            dict(
                model=v.name,
                method=method.name,
                parameters=choices[v.name]["parameters"],
                initial_val=read(history_folder / "val_000.json")["score"],
                val_score=meta["score"],
                update=meta["update"],
                complete=done,
                **metrics,
                coarse_score=float(np.mean([r["coarse_score"] for r in group])) if done == 3 else None,
                train_s=sum(r["seconds"] for r in history),
                gpu_mib=peak,
                clip_fraction=sum(r["clipped"] for r in history) / UPDATES,
                train_internal=sum(t["accepted"] for t in intervals),
                train_cap=cap,
                above_original_cap=sum(t["accepted"] > TRAIN_CAP for t in intervals),
                max_train_internal=max(t["accepted"] for t in intervals),
                retried_train=sum(v - 1 for t in intervals for v in t["outer"]),
                validation_failures=sum(not r["complete"] for r in validation if r["model"] == v.name),
                test_internal=sum(r["internal"] for r in group),
                inference_s=sum(r["seconds"] for r in group) / 3 if done == 3 else None,
            )
        )
    table(out / "summary.csv", totals)
    table(out / "by_power.csv", individual)
    table(out / "validation.csv", validation)
    if frames:
        table(out / "frames.csv", frames)
    if len(runs) == len(VARIANTS) * len(TEST):
        rows, costs = [], []
        for item in totals:
            row = item.copy()
            row["method"] = row.pop("model")
            costs.append(dict(method=row["method"], train_s=row.pop("train_s")))
            rows.append(row)
        data = data_for_explorer(dict(summary=rows, costs=costs), runs)
        render(out, dict(data, architecture=method.name, train_cap=cap))
    for r in totals:
        print("RESULT", r["model"], r["update"], r["val_score"], r["score"], r["complete"], flush=True)


def execute(args):
    parent = args.parent.resolve(strict=True)
    out = output(args.output)
    require(not out.is_relative_to(parent) and not parent.is_relative_to(out), "Choose a sibling experiment")
    method, base = parent_choice(parent)
    print("19 MW METHOD", method.name, base["score"], flush=True)
    with exclusive(out):
        cap = args.train_cap
        if cap is None:
            cap = TRAIN_CAP if args.command == "train" else read(out / "config.json")["train_cap"]
        print("TRAIN CAP", cap, "EVAL CAP", EVAL_CAP, "REFIT", [v.name for v in arms(cap)], flush=True)
        if args.command == "summary":
            require(cap == read(out / "config.json")["train_cap"], "Use the recorded training cap")
            return summary(parent, out, method, freeze(parent, out, method, base, verify_only=True))
        with monitor(out, args.command, args.backend), isolated(out, args.backend) as (original, _, env):
            from .solver import Solver

            binding = configure(parent, out, method, env, cap)
            initial = original.load_params(EX / "weights/B.pkl")
            plain_model, _ = original.q.load_model(EX / "weights/A")
            plain_output = np.asarray(
                original.q.predict(initial, original.pointdata("train")[0], plain_model)
            )
            with hidden_layers(original), training_limit(cap):
                s = Solver(original)
                params = {v.name: original.jax.device_put(v.initialize(initial)) for v in VARIANTS}
                interface = check_interface(s, original, plain_output, params)
                seal(out / "interface.json", interface)
                print("ZERO CORRECTION CHECK", interface, flush=True)
                if args.command == "train":
                    train(parent, out, method, binding, s, original, params, args.stop_after)
                    if args.stop_after == UPDATES:
                        freeze(parent, out, method, base)
                else:
                    records = freeze(parent, out, method, base, verify_only=True)
                    forecast(parent, out, method, records, s, original, params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "test", "summary"))
    parser.add_argument("parent", type=Path, help="Locked full 12-model experiment")
    parser.add_argument("output", type=Path, help="New sibling output directory")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--stop-after", type=int, default=UPDATES)
    parser.add_argument(
        "--train-cap",
        type=int,
        help="Uniform training step limit. Changing it refits all four arms from B in a new directory.",
    )
    args = parser.parse_args()
    require(
        0 < args.stop_after <= UPDATES and (args.command == "train" or args.stop_after == UPDATES),
        "Use --stop-after only for a short training run",
    )
    execute(args)


if __name__ == "__main__":
    main()
