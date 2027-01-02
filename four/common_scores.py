"""Seal actual call histories and scored predictions from the paired training experiment."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import exclusive, output, read, save_arrays, seal, sha, table
from multistep.metrics import UNITS
from multistep.protocol import require

from . import audit_common as audit
from . import common_training as run
from .metrics import original
from .score_neural import reference


def inputs(weights, base):
    z = {}
    proofs = reference(z)
    models = {}
    records = {}
    env = None
    expected = {}
    for order in run.ORDERS:
        root = base / str(order)
        setup = read(root / "setup.json")
        if env is None:
            env = setup["env"]
        _, control = run.specification(weights, order)
        sig = sha(root / "setup.json")
        done = read(root / "done.json")
        require(
            env["backend"] == "cpu"
            and env["x64"]
            and setup == {**control, "env": env}
            and done["setup"] == sig
            and len(done["files"]) == 16,
            "Changed common settings",
        )
        models[str(order)] = setup["models"]
        proofs[str(order)] = sha(root / "done.json")
        for mw, scheme in product(run.POWERS, run.SCHEMES):
            trials = {}
            for mode in run.MODES:
                paths, record = run.trial(root, sig, mw, scheme, mode)
                require(done["files"][record.name] == sha(record), "Unverified run")
                key = audit.key(order, mw, scheme, mode)
                records[key] = read(record)
                if paths is None:
                    continue
                trials[mode] = paths
                for side, v in zip(("a", "d"), paths, strict=True):
                    y = v["internal_state"][v["targets"]]
                    observed = original(mw, y)
                    cells = (observed.rho >= 0.25) & (observed.rho < 0.9)
                    np.testing.assert_array_equal(observed.rho[cells], z[f"rho_{mw}"])
                    z[key + "_" + side] = y[:, cells] / UNITS
                    z[key + "_" + side + "_steps"] = np.column_stack(
                        (v["calls"], v["attempts"][:, 6])
                    )
                    expected[(order, mw, scheme, mode, side)] = observed.score()[0]
            if len(trials) == 2:
                run.prefix(**trials)
    tables = audit.compute(z, records)
    for row in tables["results"]:
        if row["grid"] != "fine":
            continue
        for side in ("a", "d"):
            prior = expected.pop(
                (row["order"], row["mw"], row["schedule"], row["mode"], side)
            )
            np.testing.assert_allclose(
                [row[side + "_" + k] for k in ("ti", "te", "ne")],
                [prior[k] for k in ("ti_keV", "te_keV", "ne_1e19_m3")],
                rtol=1.0e-10,
                atol=1.0e-13,
            )
    require(not expected, "Unscored trajectory")
    return (
        z,
        tables,
        {"inputs": proofs, "models": models, "env": env, "records": records},
    )


def report(weights, base, dest):
    dest = output(dest)
    with exclusive(dest), TemporaryDirectory(dir=dest) as tmp:
        p = Path(tmp)
        z, tables, meta = inputs(weights, base)
        checks = {}
        for k, rows in tables.items():
            fp = p / (k + ".csv")
            table(fp, rows)
            checks[k] = sha(fp)
        save_arrays(p / "paths.npz", **z)
        proof = {
            **meta,
            "code": sha(Path(__file__)),
            "audit": sha(Path(audit.__file__)),
            "tables": checks,
            "paths": sha(p / "paths.npz"),
        }
        seal(p / "manifest.json", proof)
        audit.verify(p)
        require(
            not (dest / "manifest.json").exists()
            or read(dest / "manifest.json") == proof,
            "Changed comparison",
        )
        for fp in sorted(p.iterdir(), key=lambda f: f.name == "manifest.json"):
            fp.replace(dest / fp.name)
