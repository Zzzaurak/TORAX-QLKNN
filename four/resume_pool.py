"""Continue a verified SBDF2 prefix in another allocation without losing rank history.

The original setup describes the first part of the run. Never revise it to claim
a uniform allocation. The append-only manifest identifies each later rank count.
A repeated flux is checked and reported separately from the profile comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import REF, ROOT, exclusive, load_arrays, output, read, seal, sha
from multistep.protocol import require

from . import reference
from .continue_ref import change
from .physical_data import check_input
from .probe_fortran import fluxes
from .regimes import physical, time_grid
from .revisit import compare


def replay_check(source, a, b):
    require(0 < a < b, "Invalid spectrum numbers at restart")
    x, y = [source / "spectra" / f"call{n:05}.npz" for n in (a, b)]
    left, right = load_arrays(x), load_arrays(y)
    columns = set(left) - {"efi_GB", "efe_GB", "pfe_GB", "elapsed", "mode"}
    require(left.keys() == right.keys() and len(columns) == 20, "Missed restart inputs")
    gap = 0.0
    for k in columns:
        u, v = left[k][7:24], right[k][7:24]
        np.testing.assert_allclose(u, v, rtol=1e-8, atol=1e-9, err_msg=k)
        gap = max(gap, float(np.max(abs(u - v))))
    report = compare(fluxes(left), fluxes(right))
    report["face"] = int(report["face"])
    return dict(
        old=a,
        new=b,
        before=sha(x),
        after=sha(y),
        input_peak=gap,
        **report,
    )


def segments(source, data):
    cfg = check_input(source)
    runs = sorted((source / "allocations").glob("start_*.json"))
    table = []
    last = 0
    for path in runs:
        spec = read(path)
        ix = spec["index"]
        require(
            last <= ix
            and ix < len(data["t_s"]) - 1
            and spec["code"] == sha(Path(__file__))
            and spec["transition"] == sha(source / "transition.json")
            and spec["driver"] == cfg["driver"]
            and spec["checkpoint"] == sha(source / "blocks" / f"block_{ix:05}.json")
            and spec["time"] == data["t_s"][ix]
            and spec["initial_ranks"] == cfg["cpu"],
            "Wrong resource checkpoint",
        )
        last = ix
        old = int(data["spectrum"][ix])
        new = int(data["spectrum"][ix + 1]) - 1
        require(old <= spec["previous_count"] < new, "Restart log mismatch")
        table.append(dict(**spec, record=sha(path), replay=replay_check(source, old, new)))
    return table


def finish(root):
    if not (root / "done.json").is_file():
        return
    d = load_arrays(root / "evolution.npz")
    schedule = segments(root, d)
    require(schedule, "Missing allocation record")
    seal(root / "allocations.json", dict(records=schedule, result=sha(root / "done.json")))
    seal(
        root / "branch_done.json",
        dict(
            change=sha(root / "transition.json"),
            result=sha(root / "done.json"),
            allocations=sha(root / "allocations.json"),
        ),
    )


def verify(source, data):
    manifest = source / "allocations.json"
    branch = read(source / "branch_done.json")
    if not manifest.exists():
        require(
            "allocations" not in branch and not (source / "allocations").exists(),
            "Allocation proof absent",
        )
        return []
    require(branch["allocations"] == sha(manifest), "Resource log changed")
    spec = read(manifest)
    expected = segments(source, data)
    require(
        spec["result"] == sha(source / "done.json") and spec["records"] == expected,
        "Bad resource ledger",
    )
    return expected


def run(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from check_qualikiz import require_mpi
    from replay_reference import prepare_driver
    from run_stage import isolated_torax
    from verify import verify_manifest

    require_mpi(args.cores)
    verify_manifest()
    root = args.source.resolve()
    cfg = check_input(root)
    args.level = cfg["level"]
    args.case = cfg["case"]
    args.power = 20
    args.recorded_transport = args.recorded_flux = args.use_archived = False
    grid = time_grid(args.level)
    sig = sha(root / "setup.json")
    tr = read(root / "transition.json")
    prefix = read(root / "prefix.json")
    require(
        tr["implementation"] == sha(ROOT / "four/continue_ref.py")
        and tr["original"] == sha(root / "prefix.json")
        and tr["after"] == dict(chi=10.0, D=5.0)
        and tr["since"] == prefix["stop"] == 2.0
        and prefix["setup"] == sig
        and prefix["last"] == sha(root / "blocks" / f"block_{prefix['index']:05}.json"),
        "Invalid coefficient transition",
    )
    require(
        sha(args.build / "qlk_repeat") == cfg["driver"]
        and sha(args.build / "build.json") == cfg["build"],
        "Changed build",
    )
    with exclusive(root), TemporaryDirectory(dir=root, prefix=".live-") as tmp:
        if (root / "done.json").exists():
            finish(root)
            return
        state, index, chain = reference.recover(root / "blocks", sig, grid)
        require(
            state is not None and index > prefix["index"] and (args.stop is None or args.stop > index),
            "Use an existing post-transition restart",
        )
        work = Path(tmp)
        with isolated_torax(work, trainable=False):
            spec = prepare_driver(work, args, REF / "20MW")
            config = change(spec, args.case, 10.0, 5.0)
            require(
                physical(config) == cfg["inputs"]
                and all(
                    v == sha(work / "qlk_reference/src" / (name + ".py"))
                    for name, v in cfg["reference"].items()
                ),
                "Original solver build and physical inputs required",
            )
            import advance_series as engine
            from absl import flags

            if not flags.FLAGS.is_parsed():
                flags.FLAGS(["rank-restart"])
            rg = engine.rg
            rg.jax.config.update("jax_disable_jit", False)
            tc = rg.torax.ToraxConfig.from_dict(config)
            engine.root = output(root / "status")
            store = engine.alg.outdir = output(root / "spectra")
            count = max(int(p.stem[4:]) for p in store.glob("call*.npz"))
            manifest = output(root / "allocations") / f"start_{index:05}_{count:06}.json"
            seal(
                manifest,
                dict(
                    code=sha(Path(__file__)),
                    transition=sha(root / "transition.json"),
                    driver=cfg["driver"],
                    initial_ranks=cfg["cpu"],
                    ranks=args.cores,
                    index=index,
                    checkpoint=chain,
                    previous_count=count,
                    time=float(grid[index]),
                ),
            )
            worker = engine.p.w = engine.Worker(args.cores)
            worker.count = count
            rg.qtm.QualikizTransportModel._run_qualikiz = engine.alg.realflux
            try:
                reference.propagate(root, engine, tc, grid, sig, args)
            finally:
                worker.close()
        finish(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--build", required=True, type=Path)
    cli.add_argument("--cores", required=True, type=int)
    cli.add_argument("--block", type=int, default=16)
    cli.add_argument("--stop", type=int)
    run(cli.parse_args())
