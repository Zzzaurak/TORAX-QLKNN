"""Summaries of integration checks against the existing 20 MW training trajectory."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from multistep.files import REF, load_arrays, output, read, sha, verify_inputs, write
from multistep.protocol import TIMES, require

from .freeze import dense_table
from .probe_fortran import fluxes
from .regime_score import CHANNELS, pair_quality, values


def scan_checks(directory):
    src = directory / "probe.csv"
    meta = read(directory / "done.json")
    file = REF / "20MW/physical_fluxes.npz"
    verify_inputs([file])
    actual = load_arrays(file)
    with src.open() as f:
        rows = list(csv.DictReader(f))
    require(sha(src) == meta["table"] and len(rows) == len(TIMES) == meta["n"], "Partial probe")
    gaps = []
    for i, row in enumerate(rows):
        f = directory / "spectra" / f"call{i + 1:05}.npz"
        require(sha(f) == row["saved"] and int(row["time_s"]) == TIMES[i], "Probe order mismatch")
        target = actual["half_flux_GB"][np.searchsorted(actual["half_t_s"], TIMES[i])]
        calc = fluxes(load_arrays(f))
        gaps.append(abs(calc - target))
    gaps = np.array(gaps)
    return dict(
        nodes=len(gaps),
        values=gaps.size,
        max_abs=float(np.max(gaps)),
        different=int(np.count_nonzero(gaps)),
        seconds=sum(float(r["seconds"]) for r in rows),
        driver=meta["driver"],
    )


def relative(x, y, v):
    return np.sqrt(np.sum(v[..., None] * (x - y) ** 2, axis=1) / np.sum(v[..., None] * y**2, axis=1))


def overlap(target, t, w, x):
    s = target["t_s"]
    y = values(target)
    idx = np.searchsorted(s, t)
    hit = t == s[idx]
    u = (t - s[idx - 1]) / (s[idx] - s[idx - 1])
    yhat = (1 - u[:, None, None]) * y[idx - 1] + u[:, None, None] * y[idx]
    delta = relative(x, yhat, w)
    return hit, delta


def interval(d, dest):
    ref = REF / "20MW/fine_all_steps.npz"
    verify_inputs([ref])
    z = load_arrays(ref)
    raw = []
    summary = []
    config = read(d / "setup.json")
    runs = {}
    w = z["volume_m3"][0]
    np.testing.assert_allclose(z["volume_m3"], np.broadcast_to(w, z["volume_m3"].shape), rtol=1e-12)
    for k in config["settings"]:
        a = d / k
        done = read(a / "done.json")
        file = a / "physics.npz"
        require(
            done["data"] == sha(file) and done["source"] == sha(d / "setup.json"),
            "Physical rerun changed",
        )
        q = load_arrays(file)
        time = q["t_s"]
        x = q["prediction"]
        hit, delta = overlap(z, time, w, x)
        summaryitem = dict(
            setting=k,
            complete=done["complete"],
            time=time[-1],
            matches=hit.sum(),
            all=len(time),
            failure=done["failure"],
            max_increment=q["diagnostics"][:, -1].max() if len(time) > 1 else None,
        )
        if done["complete"]:
            np.testing.assert_allclose(done["relative"], delta[-1], rtol=1e-10, atol=1e-14)
            require(hit[-1], "Missing endpoint")
            for j, name in enumerate(CHANNELS):
                summaryitem.update(
                    {
                        name + "_end": delta[-1, j],
                        name + "_direct_max": delta[hit, j].max(),
                        name + "_all_max": delta[:, j].max(),
                        name + "_all_rms": np.sqrt((delta[:, j] ** 2).mean()),
                    }
                )
            runs[k] = q
        summary.append(summaryitem)
        for t, is_node, r in zip(time, hit, delta, strict=True):
            raw.append(dict(variant=k, t_s=t, exact=is_node, ti=r[0], te=r[1], ne=r[2]))
    for k, x in runs.items():
        chi, d, n = map(int, k.split("-"))
        fine = f"{chi}-{d}-{2 * n}"
        if fine in runs:
            a, b = x["prediction"], runs[fine]["prediction"][::2]
            np.testing.assert_array_equal(x["t_s"], runs[fine]["t_s"][::2])
            r = relative(a, b, w)
            summary.append(
                dict(
                    setting=k + " vs " + fine,
                    complete=True,
                    time=x["t_s"][-1],
                    matches=len(r),
                    all=len(r),
                    **{name + "_direct_max": r[:, j].max() for j, name in enumerate(CHANNELS)},
                    **{name + "_end": r[-1, j] for j, name in enumerate(CHANNELS)},
                )
            )
    dense_table(dest / "interval.csv", summary)
    dense_table(dest / "interval_traces.csv", raw)


def mesh(paths, dest):
    data = []
    reference = load_arrays(REF / "20MW/reference_2s.npz")
    for path in paths:
        for fp in sorted(path.glob("c*_l1.json")):
            key = fp.stem[:-2]
            first = read(fp)
            second = read(path / (key + "l2.json"))
            chi, d = [int(v[1:]) for v in key.strip("_").split("_")]
            item = dict(
                chi=chi,
                D=d,
                coarse_error=first.get("failure"),
                fine_error=second.get("failure"),
                te_c=first.get("te_keV"),
                te_f=second.get("te_keV"),
                ne_c=first.get("ne_1e19_m3"),
                ne_f=second.get("ne_1e19_m3"),
                jump_c=first.get("jump"),
                jump_f=second.get("jump"),
            )
            if not (item["coarse_error"] or item["fine_error"]):
                grids = []
                for level, record in enumerate((first, second), 1):
                    file = path / (key + f"l{level}.npz")
                    require(
                        sha(file) == record["data"] and sha(path / "setup.json") == record["setup"],
                        "Bad solver sweep",
                    )
                    x = load_arrays(file)
                    grids.append(
                        dict(
                            anchors=x["targets"],
                            t_s=x["internal_t"],
                            internal_state=x["internal_state"],
                            volume_m3=np.repeat(
                                reference["volume_m3"][:1], len(x["internal_t"]), axis=0
                            ),
                            rho=reference["rho"],
                        )
                    )
                stats, _ = pair_quality(key, *grids)
                item.update(stats)
            data.append(item)
    dense_table(dest / "stability.csv", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--mesh", type=Path, nargs="+")
    cli.add_argument("--interval", type=Path)
    cli.add_argument("--probe", type=Path)
    args = cli.parse_args()
    dest = output(args.dest)
    if args.mesh:
        mesh(args.mesh, dest)
    if args.interval:
        interval(args.interval, dest)
    if args.probe:
        write(dest / "fortran_probe.json", scan_checks(args.probe))
