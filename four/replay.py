"""Run a trusted native 7_11 checkpoint with explicit time-step controls and no model selection."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from multistep.files import ROOT, exclusive, output, seal, sha
from multistep.protocol import TEST, TRAIN, VAL, require

from .integrators import SCHEMES
from .steps import cases, create_step

POWERS = tuple(sorted((*TRAIN, VAL, *TEST)))


def settings(model, powers, rules):
    require(model.is_file() and model.suffix == ".qlknn", "Use a trusted native QLKNN file")
    require(
        len(powers) == len(set(powers)) > 0 and set(powers) <= set(POWERS),
        "Choose distinct available powers",
    )
    require(
        len(rules) == len(set(rules)) > 0 and set(rules) <= SCHEMES.keys(),
        "Choose distinct controller names",
    )
    scripts = ("four/steps.py", "four/integrators.py", "four/metrics.py", "qlk711/stock.py")
    return {
        "model": sha(model),
        "powers": list(powers),
        "rules": list(rules),
        "controllers": {k: asdict(SCHEMES[k]) for k in rules},
        "code": sha(Path(__file__)),
        "sources": {name: sha(ROOT / name) for name in scripts},
    }


def replay(model, dest, powers, rules):
    plan = settings(model, powers, rules)
    packages = {k: version(k) for k in ("torax", "fusion_surrogates", "jax", "jaxlib")}
    require(
        packages["torax"] == "2.0.0" and packages["fusion_surrogates"] == "0.4.8",
        "Use the release environment",
    )
    with exclusive(dest):
        fp = dest / "setup.json"
        seal(fp, dict(**plan, versions=packages))
        digest = sha(fp)
        records = cases(create_step(model), dest, powers, rules, digest)
        require(sha(model) == plan["model"], "File changed during prediction")
        failures = [f"{v['name']}_{v['power']}" for v in records if not v["complete"]]
        seal(
            dest / "done.json",
            {
                "setup": digest,
                "cost": sha(dest / "cost.csv"),
                "files": {
                    p.stem: sha(p) for p in (dest / f"{r}_{m}.json" for m in powers for r in rules)
                },
                "failures": failures,
            },
        )
        require(not failures, f"Incomplete forecasts recorded in {dest}: {failures}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, help="Trusted .qlknn export")
    cli.add_argument("dest", type=Path, help="New run folder outside this checkout")
    cli.add_argument("--powers", nargs="+", type=int, choices=POWERS, default=TEST)
    cli.add_argument("--rules", nargs="+", choices=tuple(SCHEMES), default=("resolved", "short"))
    args = cli.parse_args()
    replay(args.model.resolve(), output(args.dest), args.powers, args.rules)
