"""Optional execution of the last complete paired order on CPU during GPU contention.

Keep train/design.json as the immutable common experiment identifier. The execution
record is a separate, explicit device override per order, also stored in the final
selection. No checkpoint or optimizer state may cross the device boundary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from multistep.files import ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import require
from multistep.resources import monitor

from .design import BUDGET, SAMPLERS, SEEDS, STRATEGIES, Arm


def matched_environment(old, other):
    require(old["backend"] == "gpu" and other["backend"] == "cpu", "Expected a GPU to CPU replication")

    def environment(v):
        return {k: value for k, value in v.items() if k not in ("backend", "device")}

    require(
        environment(old) == environment(other) and old["x64"], "Different precision or dependency set"
    )


def check_replica(primary, alternate, report):
    require(
        {k: v for k, v in primary.items() if k != "env"}
        == {k: v for k, v in alternate.items() if k != "env"},
        "Only the device may change",
    )
    matched_environment(primary["env"], alternate["env"])
    checks = report["comparisons"]
    require(
        report["environments"] == [primary["env"], alternate["env"]]
        and report["coverage"] == 99
        and [r["update"] for r in checks] == list(range(0, 121, 20))
        and all(0 <= r["params"] < 1e-10 and 0 <= r["relative"] < 1e-6 for r in checks),
        "Check the comparison of all seven CPU and GPU checkpoints",
    )


def compare(base):
    """Reproduce the comparison receipt from the two independently saved runs."""
    import numpy as np

    from .freeze import checkpoint, design

    arm = Arm("A", "mean", SEEDS[0])
    roots = (base, base / "device-check")
    setups = [read(d / "train/design.json") for d in roots]
    folders = [d / "train" / arm.label for d in roots]
    for d, src in zip(roots, folders, strict=True):
        p, b, s = design(d)
        _, coverage, _ = checkpoint(
            d / "train", arm, p, s[arm.seed], b, load_arrays(src / "params_000.npz")
        )
    checks = []
    for t in range(0, 121, 20):
        w, v = [load_arrays(d / f"params_{t:03}.npz") for d in folders]
        x, y = [load_arrays(d / f"val_{t:03}.npz")["prediction"] for d in folders]
        require(w.keys() == v.keys(), "Replica parameter mismatch")
        e = max(float(np.max(abs(w[k] - v[k]))) for k in w)
        diff = float(np.max(abs(x / y - 1.0)))
        checks.append(dict(update=t, params=e, relative=diff))
    result = dict(
        environments=[r["env"] for r in setups],
        records=[sha(d / "done.json") for d in folders],
        coverage=coverage["unique_windows"],
        comparisons=checks,
    )
    check_replica(*setups, result)
    seal(roots[1] / "comparison.json", result)
    print("Replicated first A fit", checks, flush=True)


def override(base):
    root = base / "train"
    src = base / "device-check"
    probe = src / "comparison.json"
    report = read(probe)
    case = Arm("A", "mean", SEEDS[0])
    require(
        report["records"] == [sha(d / "train" / case.label / "done.json") for d in (base, src)],
        "Replica changed",
    )
    a = read(root / "design.json")
    b = read(src / "train/design.json")
    check_replica(a, b, report)
    return dict(
        order=SEEDS[-1],
        common_protocol=sha(root / "design.json"),
        effective_environment=b["env"],
        replica=sha(probe),
        implementation=sha(Path(__file__)),
        trainer=sha(ROOT / "four/train.py"),
    )


def execution(base):
    """Return a verifiable device record only for an explicitly declared CPU order."""
    folder = base / "train"
    manifest = folder / "final_order_cpu.json"
    seen = {f.parent.name for f in folder.glob("*/execution.json")}
    if not manifest.exists():
        require(not seen, "Unacknowledged device change")
        return None
    spec = override(base)
    require(read(manifest) == spec, "Changed final-order environment")
    arms = {Arm(a, b, SEEDS[-1]).label for a in SAMPLERS for b in STRATEGIES}
    require(seen == arms, "The entire last order must use the same device")
    evidence = {}
    for name in sorted(arms):
        log = folder / name / "execution.json"
        require(
            read(log.with_name("device.json")) == dict(manifest=sha(manifest), backend="cpu"),
            "Changed initial environment",
        )
        require(
            read(log)
            == dict(
                manifest=sha(manifest),
                label=name,
                backend="cpu",
                complete=sha(folder / name / "done.json"),
            ),
            "Unverified CPU arm",
        )
        evidence[name] = sha(log)
    return dict(**spec, records=evidence)


def run(old, base, strategy):
    from qlk711.physics import session

    from .audit import design
    from .pilot import setup
    from .train import train_arm, verify_pilot

    folder = base / "train"
    tag = folder / "final_order_cpu.json"
    experiment = override(base)
    with exclusive(folder):
        if not tag.exists():
            require(
                not any(folder.glob(f"*-{SEEDS[-1]}/config.json")),
                "Cannot mix devices in the final order",
            )
        seal(tag, experiment)
    worker = output(base / "cpu_workers" / strategy)
    with (
        exclusive(worker),
        monitor(worker, "final_order", "cpu"),
        session(worker, "cpu") as (o, net, env),
    ):
        require(env == experiment["effective_environment"], "Changed CPU environment")
        pilot = verify_pilot(base / "pilot")
        _, signature, schedules = design(base)
        sim, warm = setup(o, net, old)
        for name in SAMPLERS:
            arm = Arm(name, strategy, SEEDS[-1])
            destination = output(folder / arm.label)
            with exclusive(destination):
                seal(destination / "device.json", dict(manifest=sha(tag), backend="cpu"))
                train_arm(sim, warm, folder, arm, schedules[arm.seed], pilot, signature, BUDGET)
                seal(
                    destination / "execution.json",
                    dict(
                        manifest=sha(tag),
                        label=arm.label,
                        backend="cpu",
                        complete=sha(destination / "done.json"),
                    ),
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("strategy", choices=(*STRATEGIES, "compare"))
    args = cli.parse_args()
    if args.strategy == "compare":
        compare(args.base.resolve())
    else:
        run(args.old.resolve(), args.base.resolve(), args.strategy)
