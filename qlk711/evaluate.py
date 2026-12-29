"""Predict a sealed 7_11 catalog. A single simulation is shared only for byte-identical weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.archive import cross_check, reference
from multistep.files import (
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    write,
)
from multistep.metrics import Profiles
from multistep.protocol import TEST, TIMES, require
from multistep.resources import monitor
from multistep.selection import validate_steps

from .catalog import lock_catalog
from .network import load
from .physics import Physics, session
from .schemes import SCHEMES, SELECTION_SCHEMES, own_setting, requested


def representatives(catalog, scheme):
    unique = {}
    which = catalog["entries"]
    names = requested(catalog, scheme)
    for name in names:
        record = which[name]
        checksum = record["snapshot"]["sha256"]
        if checksum in unique:
            other = unique[checksum]
            require(other["snapshot"]["variant"] == record["snapshot"]["variant"], "Variant mismatch")
            if (
                other["metrics"] is not None
                and record["metrics"] is not None
                and own_setting(name, scheme)
                and own_setting(other["name"], scheme)
            ):
                np.testing.assert_allclose(
                    record["metrics"]["score"], other["metrics"]["score"], rtol=1.0e-9
                )
        if checksum not in unique or (
            record["metrics"] is not None
            and own_setting(name, scheme)
            and (
                unique[checksum]["metrics"] is None or not own_setting(unique[checksum]["name"], scheme)
            )
        ):
            unique[checksum] = dict(record, name=name)
    return unique


def run(root, scheme, backend):
    catalog = lock_catalog(root)
    chosen = representatives(catalog, scheme)
    folder = output(root / "test" / scheme)
    dt, tol = SCHEMES[scheme]
    with session(folder, backend) as (o, net, env):
        sim = Physics(o, net, dt, tol)
        setup = dict(
            dt=dt,
            tolerance=tol,
            cap=128,
            scheme=scheme,
            env=env,
            catalog=sha(root / "catalog.json"),
            source=sha(Path(__file__)),
            models={d: rec["name"] for d, rec in chosen.items()},
        )
        seal(folder / "setup.json", setup)
        key = sha(folder / "setup.json")
        weights = {}
        for digest, rec in chosen.items():
            weights[digest] = load(root / rec["directory"], rec["snapshot"])
        # Reproduce each distinct selected score before accessing any held-out frames.
        if scheme in SELECTION_SCHEMES:
            proof = folder / "validation.json"
            if not proof.exists():
                checks = {}
                for d, rec in chosen.items():
                    if rec["metrics"] is None or not own_setting(rec["name"], scheme):
                        continue
                    info, _, _ = sim.predict(weights[d], sim.validation)
                    require(info["complete"], "Validation replay interrupted")
                    expected = rec["metrics"]
                    for k, v in expected.items():
                        np.testing.assert_allclose(v, info["metrics"][k], rtol=1e-8, atol=1e-12)
                    checks[d] = dict(name=rec["name"], score=info["score"], te=info["metrics"]["te_keV"])
                    print("LOCK REPLAY", rec["name"], info["score"], flush=True)
                write(proof, dict(setup=key, checked=checks))
            require(
                read(proof)["setup"] == key
                and set(read(proof)["checked"])
                == {
                    d
                    for d, r in chosen.items()
                    if r["metrics"] is not None and own_setting(r["name"], scheme)
                },
                "Incomplete lock replay",
            )
        else:
            require(
                read(root / "test/main/done.json")["catalog"] == setup["catalog"],
                "Run the main score first",
            )
        results = {}
        for power in TEST:
            ref = sim.test_reference(power)
            grid, truth = reference(power)
            for digest, record in chosen.items():
                path = folder / f"{digest}_{power}.npz"
                receipt = path.with_suffix(".json")
                if not receipt.exists():
                    info, pred, saved = sim.predict(weights[digest], ref)
                    np.testing.assert_array_equal(saved, truth)
                    save_arrays(
                        path,
                        prediction=pred,
                        reference=truth,
                        power=power,
                        scales=np.asarray(sim.scale),
                        fields=np.array(["T_i_keV", "T_e_keV", "n_e_m3"]),
                        **grid,
                    )
                    write(
                        receipt, dict(info, model=digest, name=record["name"], path=sha(path), setup=key)
                    )
                rec = read(receipt)
                require(
                    rec["setup"] == key
                    and rec["model"] == digest
                    and rec["power"] == power
                    and rec["path"] == sha(path),
                    "Broken prediction binding",
                )
                if rec["complete"]:
                    validate_steps(rec["steps"], TIMES[1:], 128)
                    pair = Profiles.from_arrays(load_arrays(path))
                    cross_check(pair)
                    np.testing.assert_array_equal(pair.reference, truth)
                    for k, value in pair.score()[0].items():
                        np.testing.assert_allclose(value, rec["metrics"][k], rtol=1e-11, atol=1e-14)
                results[receipt.name] = sha(receipt)
                print(
                    "TEST",
                    scheme,
                    record["name"],
                    power,
                    rec["end_s"],
                    rec["score"],
                    rec["metrics"].get("te_keV"),
                    flush=True,
                )
        count = sum(not read(folder / name)["complete"] for name in results)
        seal(
            folder / "done.json",
            dict(catalog=setup["catalog"], setup=key, files=results, incomplete=count),
        )
        print("PREDICTIONS DONE", scheme, len(results), "failed", count, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--backend", default="gpu", choices=("gpu", "cpu"))
    cli.add_argument("--scheme", choices=tuple(SCHEMES), default="main")
    args = cli.parse_args()
    root = args.root.resolve()
    with exclusive(root), monitor(root, "forecast_" + args.scheme, args.backend):
        run(root, args.scheme, args.backend)


if __name__ == "__main__":
    main()
