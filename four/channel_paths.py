"""Bind the 48 reviewed late substitutions to a portable profile-only comparison."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import (
    REF,
    ROOT,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
)
from multistep.metrics import FIELDS, UNITS, volume_weights
from multistep.protocol import require

from . import audit_channels as audit


def previous(scored):
    proof = read(scored / "proof.json")
    require(
        proof["analysis"] == sha(ROOT / "four/channel_results.py")
        and proof["code"] == sha(ROOT / "four/channel_fine.py"),
        "Changed adjudication",
    )
    require(
        set(proof["inputs"])
        == {f"{mw}_{key}_{n}" for mw, key, n in product(audit.POWERS, audit.CELLS, audit.STEPS)},
        "Incomplete path inventory",
    )
    require(
        set(proof["tables"]) == {"endpoint", "grids", "r066", "effects"}
        and all(sha(scored / (name + ".csv")) == sig for name, sig in proof["tables"].items()),
        "Changed earlier results",
    )
    return proof["inputs"]


def extract(prior, fine, mw, inputs):
    fp = REF / f"{mw}MW/reference_2s.npz"
    verify_inputs([fp])
    ref = load_arrays(fp)
    volume = ref["volume_m3"]
    volume_weights(ref["rho"], volume)
    np.testing.assert_allclose(
        volume, np.broadcast_to(volume[-1], volume.shape), rtol=1.0e-11, atol=0
    )
    y = np.stack([ref[k] for k in FIELDS], axis=-1)
    require(y.shape == (41, 25, 3), "Unexpected reference")
    items = {
        "rho": ref["rho"],
        "volume": volume[-1],
        "start": y[-2] / UNITS,
        "target": y[-1] / UNITS,
    }
    for n, key in product(audit.STEPS, audit.CELLS):
        home = (prior if n <= 128 else fine) / f"{mw}MW"
        d = home / f"{key}-{n}"
        path = d / "done.json"
        require(sha(path) == inputs[f"{mw}_{key}_{n}"], "Unreviewed path")
        done = read(path)
        require(
            done["setup"] == sha(home / "setup.json")
            and done["complete"]
            and done["key"] == key
            and done["steps"] == n
            and done["profiles"] == sha(d / "states.npz"),
            "Incomplete or changed experiment",
        )
        with np.load(d / "states.npz", allow_pickle=False) as z:
            state = z["prediction"]
            np.testing.assert_array_equal(z["target"], y[-1])
            np.testing.assert_array_equal(state[0], y[-2])
            np.testing.assert_array_equal(z["t"], np.linspace(78.0, 80.0, n + 1))
            items[f"t_{n}"] = z["t"]
            items[f"{key}_{n}"] = state / UNITS
    return items


def crosscheck(scored, rows):
    for name, index in (("endpoint", "n"), ("grids", "upper")):
        a = (
            [{"n": r["steps"], **r} for r in rows["metrics"] if r["window"] == "archive"]
            if name == "endpoint"
            else rows["grids"]
        )
        lookup = {(r["power"], r["key"], r[index]): r for r in a}
        require(len(a) == len(lookup) == (48 if name == "endpoint" else 32), "Duplicate entries")
        with (scored / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
            for v in csv.DictReader(stream):
                key = (int(v["mw"]), v["key"], int(v[index]))
                require(key in lookup and v["complete"] == "True", "Missing previous comparison")
                r = lookup.pop(key)
                if name == "grids":
                    require(
                        str(r["passed"]) == v["passes"] and int(v["lower"]) * 2 == key[-1],
                        "Time-mesh classification changed",
                    )
                for field in audit.FIELDS if name == "endpoint" else ("peak",):
                    np.testing.assert_allclose(
                        r[field], float(v[field]), atol=1.0e-13, rtol=1.0e-10
                    )
        require(not lookup, "Incomplete previous table")


def export(prior, fine, scored, dest):
    home = output(dest)
    with exclusive(home), TemporaryDirectory(dir=home) as tmp:
        work = Path(tmp)
        inputs = previous(scored)
        for mw in audit.POWERS:
            save_arrays(work / f"{mw}.npz", **extract(prior, fine, mw, inputs))
        rows = audit.compute(work)
        crosscheck(scored, rows)
        for k, v in rows.items():
            table(work / (k + ".csv"), v)
        proof = {
            "paths": {p.name: sha(p) for p in work.glob("*.npz")},
            "tables": {name: sha(work / (name + ".csv")) for name in rows},
            "prior": sha(scored / "proof.json"),
            "code": sha(Path(__file__)),
            "audit": sha(Path(audit.__file__)),
        }
        seal(work / "manifest.json", proof)
        audit.verify(work)
        require(
            not (home / "manifest.json").exists() or read(home / "manifest.json") == proof,
            "Use a different output folder for a new run",
        )
        for p in sorted(work.iterdir(), key=lambda item: item.name == "manifest.json"):
            p.replace(home / p.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior", "fine", "scored", "dest"):
        cli.add_argument(arg, type=Path)
    export(**vars(cli.parse_args()))
