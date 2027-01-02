"""Collect all stronger old-domain penalty models with their reference checks."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
)
from multistep.protocol import require

from . import audit_circular as previous
from . import audit_penalty as audit
from . import circular_penalty as fit
from . import circular_report as report


def package(old, runs, folder, prior, dest):
    previous.verify(prior)
    models = fit.catalogue(old, runs, folder)
    before = read(prior / "manifest.json")
    prev = load_arrays(prior / "paths.npz")
    inputs = runs / "circular-history/data/input.json"
    require(
        sha(inputs) == sha(prior / "input.json")
        and sha(runs / "circular-history/fit/lock.json") == sha(prior / "lock.json"),
        "Changed history",
    )
    z = {}
    for case, levels in previous.LEVELS.items():
        for lev in levels:
            k = f"{case}_L{lev}"
            for key in (case + "_rho", k, k + "_w"):
                z[key] = prev[key]
        for key, orig in audit.REPEATS.items():
            z[f"before_{case}_{key}"] = prev[f"{case}_{orig}"]
    with patch.object(report, "fit", fit):
        ledger = report.forecasts(runs, folder, z, before)
    dest = output(dest)
    with exclusive(dest), TemporaryDirectory(dir=dest) as stage:
        root = Path(stage)
        output(root / "weights")
        for name, (parent, rec) in models.items():
            file = rec["file"]
            shutil.copyfile(parent / file, root / "weights" / file)
            if name in fit.MEANS:
                p = name + ".qlknn"
                shutil.copyfile(parent / p, root / "weights" / p)
        sources = list(
            map(Path, [audit.__file__, previous.__file__, previous.a.__file__])
        )
        for file in (
            inputs,
            fit.DOC,
            prior / "LICENSE-fusion_surrogates",
            *sources,
            *(
                folder / "fit" / k
                for k in ("plan.json", "lock.json", "history.npz", "local.npz")
            ),
        ):
            shutil.copyfile(file, root / file.name)
        save_arrays(root / "paths.npz", **z)
        proof = {
            "sources": {p.name: sha(p) for p in sources},
            "code": sha(Path(__file__)),
            "previous": sha(prior / "manifest.json"),
            "lock": sha(root / "lock.json"),
            "paths": sha(root / "paths.npz"),
            "targets": before["targets"],
            "predictions": ledger,
        }
        tables = audit.compute(z, proof, load_arrays(root / "local.npz"))
        for k, rows in tables.items():
            table(root / (k + ".csv"), rows)
        proof["tables"] = {k: sha(root / (k + ".csv")) for k in tables}
        seal(root / "manifest.json", proof)
        audit.verify(root, prior)
        for p in sorted(root.rglob("*"), key=lambda p: p.name == "manifest.json"):
            if not p.is_file():
                continue
            target = dest / p.relative_to(root)
            target.parent.mkdir(exist_ok=True, mode=0o700)
            require(not target.exists() or sha(p) == sha(target), "Different target")
            p.replace(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "runs", "folder", "prior", "dest"):
        cli.add_argument(k, type=Path)
    package(**vars(cli.parse_args()))
