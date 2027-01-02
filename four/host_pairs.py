"""Compare the two executions of the locked 19 MW MPI scheduling experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from multistep.files import exclusive, output, read, seal, sha, table
from multistep.protocol import require

from . import replay_scheduling as replay
from . import scheduling_review as review
from .revisit import compare


def cross(refs, laptop, server):
    """Match by mode, worker sequence and within-worker position, never by value."""
    pairs, faces, points = [], [], []
    expected = {
        (mode, name, j): i
        for mode, name, seq in replay.paired_runs()
        for j, i in enumerate(seq, 1)
    }
    require(
        set(laptop) == set(server) == set(expected) and len(expected) == 48,
        "Incomplete or unexpected run keys",
    )
    for key, call in expected.items():
        i, a = laptop[key]
        j, b = server[key]
        require(i == j == call, "Unmatched input indices")
        mode, name, step = key
        label = {"mode": mode, "sequence": name, "step": step, "call": call}
        r, f, p = review.inspect(label, a, b, refs[call][0]["rho"])
        comp = compare(a["flux"], b["flux"])
        for k in ("strict", "flagged", "ion_rel", "electron_rel", "particle_rel"):
            r[k] = comp[k]
        pairs.append(r)
        faces.extend(f)
        points.extend(p)
    return {"host_pairs": pairs, "host_faces": faces, "host_modes": points}


def load(args, path):
    return review.load_trials(
        argparse.Namespace(
            trial=path,
            local=args.local,
            remote=args.remote,
            build=args.build,
            previous=args.previous,
        )
    )


def run(args):
    a, b = args.laptop, args.server
    require(not a.samefile(b), "Use two execution folders")
    for name in ("details.csv", "results.npz"):
        require(not (a / name).samefile(b / name), "Inputs share the same output file")
    refs, first = load(args, a)
    _, second = load(args, b)
    left = read(a / "done.json")
    right = read(b / "done.json")
    require(
        left["setup"] == right["setup"] and left["inputs"] == right["inputs"],
        "Different experiment or binary input files",
    )
    results = cross(refs, first, second)
    for where, trials in (("laptop", first), ("server", second)):
        within = review.evaluate(refs, trials)
        results.update({where + "_" + k: v for k, v in within.items()})
    dest = output(args.dest)
    with exclusive(dest):
        require(
            not list(dest.glob("*.csv")) and not (dest / "audit.json").exists(),
            "Use a new comparison folder",
        )
        files = {}
        for name, rows in results.items():
            if rows:
                path = dest / (name + ".csv")
                table(path, rows)
                files[path.name] = sha(path)
        seal(
            dest / "audit.json",
            {
                "code": {
                    p.name: sha(p)
                    for p in (
                        Path(__file__),
                        Path(review.__file__),
                        Path(replay.__file__),
                    )
                },
                "laptop": sha(a / "done.json"),
                "server": sha(b / "done.json"),
                "setup": left["setup"],
                "counts": {k: len(v) for k, v in results.items()},
                "files": files,
            },
        )
    for mode in replay.MODES:
        for i in range(1, 7):
            rows = [
                x for x in results["host_pairs"] if x["mode"] == mode and x["call"] == i
            ]
            print(
                mode,
                i,
                len(rows),
                "above tolerance",
                sum(x["flagged"] for x in rows),
                "changed modes",
                sum(x["mode_points"] for x in rows),
                "max relative",
                max(x["max_relative"] for x in rows),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("local", "remote", "build", "previous", "laptop", "server", "dest"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
