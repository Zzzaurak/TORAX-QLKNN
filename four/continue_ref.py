"""Start a separately recorded numerical branch from an immutable physical prefix.

Only the SBDF2 stabilizing terms change. The existing t=0 setup, grid, target
times, Fortran executable, number of ranks and paired BDF history must match. No
profiles are synthesized. The original numerical run always remains replayable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from multistep.files import load_arrays, output, read, seal, sha, writer
from multistep.protocol import require

from . import reference
from .boundary import alternate
from .physical_data import ALL, check_input
from .regimes import settings, time_grid


def copy(source, dest):
    if not dest.exists():
        with writer(dest) as out:
            out.write(source.read_bytes())
    require(sha(source) == sha(dest), "A copied prefix is inconsistent")


def clone_prefix(src, dest, stop):
    """Copy complete, already committed blocks only. Ignore any live later writes."""
    cfg = check_input(src)
    grid = time_grid(cfg["level"])
    n = int(np.searchsorted(grid, stop))
    require(grid[n] == stop and n > 0, "Unknown numerical fork time")
    srcb = src / "blocks"
    end = srcb / f"block_{n:05}.json"
    require(end.exists(), "The requested fork time has not yet been committed")
    require(
        src.name == dest.name
        and src.resolve() != dest.resolve()
        and not (src / "transition.json").exists(),
        "Use the original trajectory and a separate destination",
    )
    target = output(dest / "blocks")
    for file in ("setup.json", "geometry.json", "intervention.json"):
        if (src / file).exists():
            copy(src / file, dest / file)
    summary = sha(src / "setup.json")
    parent = summary
    i = -1
    for f in sorted(srcb.glob("block_*.json")):
        if f.name > end.name:
            break
        b = read(f)
        i += b["records"]
        require((i, parent, grid[i]) == (b["index"], b["parent"], b["t"]), "Invalid committed prefix")
        for fp, field in ((f.with_suffix(".npz"), "data"), (srcb / b["state_file"], "state")):
            require(fp.parent == srcb and b[field] == sha(fp), "Broken committed state")
            copy(fp, target / fp.name)
        copy(f, target / f.name)
        parent = sha(f)
    require(i == n and sha(end) == parent, "Incomplete prefix")
    last = int(load_arrays(end.with_suffix(".npz"))["spectrum"][-1])
    fingerprints = {}
    for num in range(1, last + 1):
        for file in (f"call{num:05}.npz", f"warn_{num}.txt"):
            old = src / "spectra" / file
            if file.startswith("call") or old.exists():
                copy(old, dest / "spectra" / file)
                fingerprints[file] = sha(old)
    seal(
        dest / "prefix.json", dict(setup=summary, last=parent, stop=stop, index=n, spectra=fingerprints)
    )
    return sha(dest / "prefix.json")


def change(config, name, chi, particle):
    cfg = (alternate if name == "boundary" else settings)(config, name)
    cfg["solver"].update(chi_pereverzev=float(chi), D_pereverzev=float(particle))
    return cfg


def branch(args):
    src = args.original.resolve()
    dest = output(args.dest)
    cfg = read(src / "setup.json")
    require(
        cfg["cpu"] == args.cores
        and cfg["case"] in ALL
        and cfg["driver"] == sha(args.build / "qlk_repeat")
        and cfg["build"] == sha(args.build / "build.json"),
        "This branch must use the same build and ranks",
    )
    stamp = clone_prefix(src, dest, args.fork)
    info = dict(
        original=stamp,
        since=args.fork,
        implementation=sha(Path(__file__)),
        method="stabilized SBDF2",
        before=dict(chi=30.0, D=15.0),
        after=dict(chi=args.chi, D=args.particle),
        physical_inputs="unchanged",
        history="continued",
    )
    seal(dest / "transition.json", info)
    args.level = cfg["level"]
    args.case = cfg["case"]
    old = reference.settings
    try:
        reference.settings = lambda config, name: change(config, name, args.chi, args.particle)
        reference.run_cli(args)
    finally:
        reference.settings = old
    if (dest / "done.json").is_file():
        seal(
            dest / "branch_done.json",
            dict(change=sha(dest / "transition.json"), result=sha(dest / "done.json")),
        )


def transition(src):
    if not (src / "transition.json").exists():
        return None
    meta = read(src / "transition.json")
    done = read(src / "branch_done.json")
    prefix = read(src / "prefix.json")
    require(
        meta["implementation"] == sha(Path(__file__))
        and meta["original"] == sha(src / "prefix.json")
        and done["change"] == sha(src / "transition.json")
        and done["result"] == sha(src / "done.json")
        and prefix["last"] == sha(src / "blocks" / f"block_{prefix['index']:05}.json")
        and prefix["setup"] == sha(src / "setup.json")
        and meta["since"] == prefix["stop"]
        and all(sha(src / "spectra" / k) == v for k, v in prefix["spectra"].items()),
        "Changed numeric branch",
    )
    return dict(**meta, binding=sha(src / "branch_done.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--fork", type=float, default=2.0)
    cli.add_argument("--build", type=Path, required=True)
    cli.add_argument("--cores", type=int, required=True)
    cli.add_argument("--chi", type=float, required=True)
    cli.add_argument("--particle", type=float, required=True)
    cli.add_argument("--block", type=int, default=16)
    cli.add_argument("--stop", type=int)
    args = cli.parse_args()
    require(args.chi > 0 and args.particle >= 0, "Bad solver stabilization")
    branch(args)
