"""Separate validation and training for a fixed finer initial interval. No change in label times."""

from __future__ import annotations

import argparse
from pathlib import Path

from multistep.files import exclusive, output, read, seal, sha
from multistep.protocol import CANDIDATES, SEED
from multistep.resources import monitor

from .fit import freeze, perform
from .protocol import Arm, method
from .schemes import STARTUP


def arms():
    return [
        Arm("single2", method("single2")),
        Arm("multi2", method("multi2")),
        Arm("multi8", method("multi8")),
        Arm("local2", method("multi2"), init="local"),
        *(
            Arm(f"{label}_te{k}", method(f"multi{k}"), init=src, lr=1.0e-5, te_weight=4.0, start_bias=24)
            for label, src in (("balanced", "B"), ("local", "local"))
            for k in (2, 8)
        ),
    ]


def select_startup(root):
    folder = root / "startup"
    freeze(root, folder, arms(), "startup", True)
    candidates = []
    for arm in arms():
        src = folder / arm.key
        for i in CANDIDATES:
            v = read(src / f"val_{i:03}.json")
            if v["complete"]:
                candidates.append(
                    dict(
                        arm=arm.key,
                        update=i,
                        directory=str(src.relative_to(root)),
                        metrics=v["metrics"],
                        snapshot=v["snapshot"],
                    )
                )
    limit = read(folder / "multi2/val_000.json")["score"]
    good = [c for c in candidates if c["metrics"]["score"] <= limit]

    def te_key(c):
        return (c["metrics"]["te_keV"], c["metrics"]["score"], c["update"], c["arm"])

    def total_key(c):
        return (c["metrics"]["score"], c["metrics"]["te_keV"], c["update"], c["arm"])

    return dict(
        total=min(candidates, key=total_key),
        te=min(candidates, key=te_key),
        guarded=min(good, key=te_key),
        count=len(candidates),
        limit=limit,
        lock=sha(folder / "lock.json"),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--cap", type=int, default=32)
    cli.add_argument("--backend", choices=["cpu", "gpu"], default="gpu")
    args = cli.parse_args()
    root = output(args.root)
    folder = output(root / "startup")
    with exclusive(folder), monitor(root, "startup", args.backend):
        perform(
            root,
            folder,
            arms(),
            "startup",
            args.backend,
            args.cap,
            SEED,
            dt=STARTUP,
            parent=dict(study=sha(Path(__file__)), warm=sha(root / "warm/lock.json")),
        )
        choices = select_startup(root)
        seal(folder / "selected.json", choices)
        print("STARTUP LOCK", choices, flush=True)


if __name__ == "__main__":
    main()
