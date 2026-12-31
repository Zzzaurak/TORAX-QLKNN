"""Audit physical calls and reduce the committed SBDF2 blocks into a portable data set.

No pickles are opened here. The solver's state, spectral evaluation and restart ledger
are checked separately. Restart-only initial calls do not enter the training arrays.
"""

from __future__ import annotations

import argparse
from pathlib import Path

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
from multistep.protocol import TIMES, require
from qlk711.config import CHANNELS

from .boundary import alternate
from .metrics import FIELDS
from .probe_fortran import fluxes
from .reference import assemble, recover
from .regimes import physical, settings, time_grid

TRAIN_EXTRA = ("wave", "location", "width", "temperature", "density")
EXTERNAL = ("current", "boundary", "circular", "jprofile")
ALL = ("control", *TRAIN_EXTRA, *EXTERNAL)
INPUTS = ("Ati0", "Ate", "Ane", "Ani0", "q", "smag", "x", "Ti0", "Te", "ne", "ni0", "alpha")


def check_input(source):
    cfg = read(source / "setup.json")
    name = cfg["case"]
    level = cfg["level"]
    require(source.name == f"{name}-{level}" and name in ALL, "Physical run mismatch")
    grid = time_grid(level)
    require(
        cfg["count"] == len(grid)
        and cfg["source"] == sha(ROOT / "four/reference.py")
        and cfg["regimes"] == sha(ROOT / "four/regimes.py"),
        "Reference code mismatch",
    )
    initial = REF / "20MW/configuration.json"
    verify_inputs([initial])
    expected = (alternate if name == "boundary" else settings)(read(initial), name)
    require(cfg["inputs"] == physical(expected), "Case definition mismatch")
    if name == "boundary":
        require(
            read(source / "intervention.json")["implementation"] == sha(ROOT / "four/boundary.py"),
            "Boundary intervention drift",
        )
    np.testing.assert_array_equal(cfg["grid"], grid)
    return cfg


def pack_spectra(source, data):
    geo = read(source / "geometry.json")
    y = []
    raw = []
    spectra = []
    expected = np.asarray(geo["rho_face"])[7:24]
    require(np.all(np.diff(data["spectrum"]) > 0), "Missing separate physical evaluations")
    for i, idx in enumerate(data["spectrum"]):
        fp = source / "spectra" / f"call{idx:05}.npz"
        q = load_arrays(fp)
        np.testing.assert_allclose(q["rho"][7:24], expected, rtol=1e-11, atol=1e-12)
        y.append(fluxes(q).T)
        raw.append(np.stack([q[k][7:24] for k in INPUTS], axis=-1))
        spectra.append(
            dict(
                index=i,
                spectrum=int(idx),
                t_s=data["t_s"][i],
                seconds=float(q["elapsed"]),
                mode=int(q["mode"]),
                sha256=sha(fp),
            )
        )
    raw = np.stack(raw)
    require(np.isfinite(raw).all(), "Invalid raw scan")
    errs = {}
    for k, key, scale in zip(("Ti0", "Te", "ne"), FIELDS, (1.0, 1.0, 1e19), strict=True):
        v = data[key] / scale
        expect = 0.5 * (v[:, 6:23] + v[:, 7:24])
        got = raw[:, :, INPUTS.index(k)]
        errs[k] = float(np.max(np.abs(expect - got)))
        np.testing.assert_allclose(
            got, expect, atol=1e-11, rtol=1e-10, err_msg=f"{k} is not aligned with this spectrum"
        )
    return (
        dict(
            flux=np.stack(y),
            channels=np.array(CHANNELS),
            raw=raw,
            inputs=np.array(INPUTS),
            rho=np.asarray(geo["rho"]),
            rho_face=np.asarray(geo["rho_face"]),
        ),
        spectra,
        errs,
    )


def check_restarts(source, grid):
    parent = sha(source / "setup.json")
    files = {}
    last = -1
    for file in sorted((source / "blocks").glob("block_*.json")):
        v = read(file)
        last += v["records"]
        require(
            last == v["index"] and v["parent"] == parent and v["t"] == grid[last],
            "Unexpected restart chain",
        )
        parent = sha(file)
        if grid[last] in TIMES:
            state = source / "blocks" / v["state_file"]
            require(
                state.name == f"state_{last:05}.pkl" and sha(state) == v["state"],
                "Changed restart pair",
            )
            files[str(int(grid[last]))] = dict(name=state.name, sha256=sha(state), index=last)
    require(set(map(int, files)) == set(TIMES), "Not all restart pairs exist")
    return files, parent


def verified(dest, name, level):
    meta = dest / (f"{name}-{level}.json")
    report = read(meta)
    array = meta.with_suffix(".npz")
    require(
        report["name"] == name
        and report["level"] == level
        and report["data"] == sha(array)
        and report["ledger"] == sha(meta.with_suffix(".csv")),
        "Changed physical dataset",
    )
    return load_arrays(array), report


def reduce(source, dest):
    cfg = check_input(source)
    name, level = cfg["case"], cfg["level"]
    grid = time_grid(level)
    sig = sha(source / "setup.json")
    done = read(source / "done.json")
    require(
        done["setup"] == sig
        and done["full"]
        and done["count"] == len(grid)
        and done["profiles"] == sha(source / "evolution.npz"),
        "Incomplete reference",
    )
    base = source / "blocks"
    _, _, parent = recover(base, sig, grid)
    restarts, final = check_restarts(source, grid)
    require(parent == done["last"] == final, "Last physical state changed")
    d = assemble(base, grid, sig)
    saved = load_arrays(source / "evolution.npz")
    require(saved.keys() == d.keys(), "Field set")
    for k, v in d.items():
        np.testing.assert_array_equal(v, saved[k])
    require(
        np.max(d["largest_increment"]) <= 0.25
        and np.min(d["q_face"]) > 0
        and all(np.min(d[k]) > 0 for k in (*FIELDS, "volume_m3")),
        "Invalid states",
    )
    np.testing.assert_allclose(d["dt"][1:], np.diff(grid), atol=1e-10, rtol=0)
    scans, rows, gaps = pack_spectra(source, d)
    times = np.array([v["seconds"] for v in rows])
    tags = [int(p.stem[5:]) for p in (source / "spectra").glob("warn_*.txt")]
    flagged = np.intersect1d(tags, d["spectrum"])
    idx = np.searchsorted(grid, TIMES)
    fp = dest / (source.name + ".npz")
    fields = dict(**d, **scans, anchors=idx)
    if not fp.exists():
        save_arrays(fp, **fields)
    else:
        prev = load_arrays(fp)
        for k, v in fields.items():
            np.testing.assert_array_equal(prev[k], v)
    table(fp.with_suffix(".csv"), rows)
    from .continue_ref import transition
    from .resume_pool import verify as verify_allocations

    extra = verify_allocations(source, d)
    report = dict(
        transition=transition(source),
        name=name,
        level=level,
        setup=sig,
        source=sha(source / "done.json"),
        flux_fields=list(CHANNELS),
        driver=cfg["driver"],
        revision=cfg["modules"],
        cpu=cfg["cpu"],
        ranks_at_end=extra[-1]["ranks"] if extra else cfg["cpu"],
        allocations=extra,
        anchor_pairs=restarts,
        states=len(grid),
        accepted=len(grid) - 1,
        calls=done["calls"],
        warnings=len(tags),
        flagged_spectra=flagged.tolist(),
        max_gap=gaps,
        seconds=float(times.sum()),
        median=float(np.median(times)),
        max_seconds=float(times.max()),
        peak_residual=float(np.max(d["residual"])),
        max_increment=float(np.max(d["largest_increment"])),
        data=sha(fp),
        ledger=sha(fp.with_suffix(".csv")),
        code=sha(Path(__file__)),
    )
    seal(fp.with_suffix(".json"), report)
    print("VERIFIED", source.name, len(grid), gaps, "warnings", len(flagged), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--cases", nargs="+", choices=ALL, default=ALL)
    cli.add_argument("--levels", nargs="+", type=int, choices=(1, 2), default=(1, 2))
    args = cli.parse_args()
    dest = output(args.dest)
    with exclusive(dest):
        for name in args.cases:
            for level in args.levels:
                reduce(args.reference / (f"{name}-{level}"), dest)
