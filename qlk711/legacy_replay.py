"""Hold the 10D checkpoints fixed and change only the integrator, using the archived 10D provider.

The previous 8-step residual is optional. It must be the exact validation-selected
model from the preceding experiment. The published 2-step model is in the release.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.archive import cross_check
from multistep.files import (
    EX,
    REF,
    exclusive,
    load_arrays,
    output,
    read,
    save_arrays,
    seal,
    sha,
    table,
    verify_inputs,
    write,
)
from multistep.metrics import FIELDS, Profiles
from multistep.protocol import TEST, VAL, require
from multistep.replay import SCHEMES as LEGACY_SCHEMES
from multistep.replay import make_step, replay
from multistep.runtime import isolated
from multistep.selection import snapshot
from multistep.solver import host_reference
from multistep.variants import RESIDUAL, VariantWeights, hidden_layers

from .audit import decompose
from .schemes import SCHEMES

PREVIOUS_LOCK = "0ceb8c5a66c58b834d40894a40420f74afa0887fee1820cf25ea91eed61f6738"


def archived_weights(src, prior):
    published = EX / "runs/point/multi_120.pkl"
    choices = EX / "validation/reselect128_ADYL01"
    records = sorted(choices.glob("point_multi_*.json"))
    verify_inputs([published, *records])
    require(
        len(records) == 7
        and min(records, key=lambda p: read(p)["score"]) == choices / "point_multi_120.json",
        "Wrong 10D checkpoint",
    )
    p = src.load_params(published)
    src.verify_params(p)
    yield "published", p, sha(published), read(choices / "point_multi_120.json")["score"]
    if prior:
        source = prior / "lock.json"
        require(sha(source) == PREVIOUS_LOCK, "Expected the prior frozen structure-128 experiment")
        rows = read(source)["records"]
        require(
            min(rows, key=lambda n: rows[n]["selected"]["score"]) == "residual", "Wrong prior choice"
        )
        choice = rows["residual"]["selected"]
        path = snapshot(prior / "residual/seed-20261210/multi8", choice)
        p = src.load_params(path)
        proof = VariantWeights(src, RESIDUAL.initialize(src.load_params(EX / "weights/B.pkl")))
        require(proof.verify_params(p) == choice["snapshot"]["tree"], "Wrong previous checkpoint")
        yield "previous", p, sha(path), choice["score"]


def load_case(mw):
    folder = REF / f"{mw}MW"
    src = folder / "torax_states_2s.pkl"
    path = folder / "reference_2s.npz"
    rule = EX / "checks/training_windows.json"
    verify_inputs([src, path, rule])
    z = load_arrays(path)
    grid = {k: z[k] for k in ("t_s", "rho", "volume_m3")}
    grid.update(
        power=mw,
        scales=np.array(read(rule)["scales"]),
        reference=np.stack([z[k] for k in FIELDS], axis=-1),
    )
    return src, grid


def run(folder, prior, schemes, test_root=None):
    prior = prior.resolve() if prior else None
    if test_root:
        require(
            read(test_root / "test/main/done.json")["catalog"] == sha(test_root / "catalog.json"),
            "Run after the 7_11 main experiments",
        )
        from .inspector import legacy_predictions

        published = legacy_predictions(prior)
    powers = TEST if test_root else (VAL,)
    rows = []
    with isolated(folder, "cpu") as (old, _, env), hidden_layers(old):
        params = list(archived_weights(old, prior))
        seal(
            folder / "setup.json",
            dict(
                env=env,
                schemes={k: SCHEMES[k] for k in schemes},
                powers=powers,
                checkpoints={n: h for n, _, h, _ in params},
                source=sha(Path(__file__)),
                catalog=sha(test_root / "catalog.json") if test_root else None,
            ),
        )
        cases = {mw: load_case(mw) for mw in powers}
        refs = {mw: host_reference(old.j, case[0]) for mw, case in cases.items()}
        for scheme in schemes:
            name = "prior-" + scheme
            LEGACY_SCHEMES[name] = SCHEMES[scheme]
            step = make_step(old, name)
            directory = output(folder / scheme)
            for model, p, digest, val in params:
                for mw in powers:
                    path = directory / f"{model}_{mw}.npz"
                    meta = path.with_suffix(".json")
                    if not meta.exists():
                        y, log = replay(old, step, p, refs[mw])
                        if not log["complete"]:
                            write(directory / f"failed_{model}_{mw}.json", log)
                            raise ArithmeticError(f"Incomplete 10D trajectory for {scheme} {model} {mw}")
                        result = Profiles(**cases[mw][1], prediction=y)
                        cross_check(result)
                        save_arrays(path, **result.arrays())
                        write(meta, dict(log, checkpoint=digest, hash=sha(path)))
                    log = read(meta)
                    require(
                        log["hash"] == sha(path) and log["checkpoint"] == digest and log["complete"],
                        "Invalid 10D replay",
                    )
                    run_data = Profiles.from_arrays(load_arrays(path))
                    np.testing.assert_array_equal(run_data.reference, cases[mw][1]["reference"])
                    cross_check(run_data)
                    metrics = run_data.score()[0]
                    if scheme == "main":
                        if test_root:
                            np.testing.assert_allclose(
                                run_data.prediction,
                                published["legacy." + model, mw].prediction,
                                rtol=1e-7,
                                atol=1e-9,
                            )
                        else:
                            np.testing.assert_allclose(metrics["score"], val, rtol=1e-8)
                    row = dict(
                        name="legacy." + model,
                        scheme=scheme,
                        power=mw,
                        **metrics,
                        **decompose(run_data)[0],
                        internal=sum(h["accepted"] for h in log["steps"]),
                        first_steps=log["steps"][0]["accepted"],
                    )
                    print("10D", scheme, model, mw, metrics["te_keV"], metrics["score"], flush=True)
                    rows.append(row)
                    table(folder / "by_power.csv", rows)
    seal(
        folder / "done.json",
        dict(settings=sha(folder / "setup.json"), cases=len(rows), scores=sha(folder / "by_power.csv")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--prior", type=Path)
    cli.add_argument(
        "--test-root",
        type=Path,
        help="Default to validation only. Specify sealed 7_11 results for tests.",
    )
    cli.add_argument(
        "--schemes",
        choices=tuple(SCHEMES),
        nargs="+",
        default=["main", "startup", "resolved", "sharper"],
    )
    args = cli.parse_args()
    dest = output(args.out)
    with exclusive(dest):
        run(dest, args.prior, args.schemes, args.test_root)
