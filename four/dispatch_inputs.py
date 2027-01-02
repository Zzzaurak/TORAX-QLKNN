"""Recreate the nine 20 MW scans without running the solver or changing a label."""

from __future__ import annotations

import argparse
import pickle
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from multistep.files import REF, ROOT, exclusive, output, read, seal, sha, verify_inputs
from multistep.protocol import require

from . import dispatch_build as build
from . import rank_repeat as previous
from .replay_scheduling import fingerprint


def export(args):
    sys.path.insert(0, str(ROOT / "tools"))
    from recheck_fluxes import get_plan_builder
    from replay_reference import prepare_driver
    from run_stage import isolated_torax

    setup = read(args.previous / "setup.json")
    done = read(args.previous / "done.json")
    require(
        sha(args.previous / "setup.json") == done["setup"]
        and sha(args.previous / "comparisons.npz") == done["arrays"]
        and sha(args.previous / "done.json")
        == read(args.previous / "manifest.json")["receipt"],
        "Unbound comparison control",
    )
    data, stamp = previous.scans(args.source, setup["binary"])
    require(stamp == setup["source"], "Different physical inputs")
    args.cores = 6
    args.power = 20
    args.recorded_transport = args.recorded_flux = args.use_archived = False
    archive = REF / "20MW/torax_states_2s.pkl"
    verify_inputs([archive])
    require(sha(archive) == setup["archive"], "Different reference")
    dest = output(args.dest)
    with (
        exclusive(dest),
        TemporaryDirectory(dir=dest) as tmp,
        isolated_torax(Path(tmp), trainable=False),
    ):
        config = prepare_driver(Path(tmp), args, archive.parent)
        import advance_series as engine

        builder = get_plan_builder(engine, config)
        with archive.open("rb") as f:
            frame = pickle.load(f)["states"][0]
        template = builder(frame)
        require(set(template["scan_dict"]) == set(data[0][0]), "Unexpected inputs")
        for k, x in template["scan_dict"].items():
            np.testing.assert_allclose(x[7:24], data[0][0][k], rtol=1.0e-8, atol=1.0e-9)
        for t in previous.SAMPLES:
            plan = deepcopy(template)
            for k, x in data[t][0].items():
                plan["scan_dict"][k] = x.copy()
            plan["xpoint_base"]["meta"].update(
                simple_mpi_only=False, maxruns=1, verbose=False
            )
            tag = str(t)
            folder = dest / tag
            if not folder.exists():
                step = engine.rg.qrun.QuaLiKizRun(
                    parent_dir=str(dest),
                    binaryrelpath=str(args.build.resolve() / "QuaLiKiz"),
                    name=tag,
                    qualikiz_plan=plan,
                    verbose=False,
                )
                step.prepare()
                step.generate_input()
            require(
                fingerprint(folder) == done["inputs"]["dynamic"][tag],
                f"File mismatch at {tag}",
            )
        seal(
            dest / "inputs.json",
            {
                "previous": sha(args.previous / "done.json"),
                "doc": sha(build.DOC),
                "source": stamp,
                "code": sha(Path(__file__)),
                "times": list(previous.SAMPLES),
            },
        )
    print("Matched", len(data), "scans x 53 binary inputs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "previous", "build", "dest"):
        cli.add_argument(k, type=Path)
    export(cli.parse_args())
