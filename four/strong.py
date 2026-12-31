"""Export three previously explored checkpoints as strictly secondary transfer controls."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from multistep.files import output, read, seal, sha
from multistep.protocol import require

HASHES = {
    "eight": "7b69e29e0629f3ff34a475473906c99a9a72465bb9e026653ee08d0a527321d4",
    "average": "8563f1cc0c2c7255cc5e4f5b1cde51990283acf4170b5bbafc4962edf71ddf49",
    "full": "8ef6a1bf08d8869a7759509bc5bb26ce88d9c459b2559959683ee199d289a989",
}


def run(old, horizon, dest):
    avg = old / "extended/joint"
    selection = read(avg / "lock.json")
    require(
        selection["winner"]["arm"] == "fast8"
        and selection["winner"]["update"] == 100
        and selection["average"] == sha(avg / "average_val.json"),
        "Changed historical choice",
    )
    files = {
        "eight": avg / "20261210/fast8/val_100.json",
        "average": avg / "average_val.json",
        "full": horizon / "val_060.json",
    }
    targets = {}
    for key, fp in files.items():
        record = read(fp)
        snap = record["snapshot"]
        require(
            record["power"] == 19
            and record["complete"]
            and HASHES[key] == snap["sha256"] == sha(fp.parent / snap["file"]),
            "Changed historical weight",
        )
        targets[key] = dict(folder=os.path.relpath(fp.parent, dest), snapshot=snap)
    seal(dest / "catalog.json", targets)
    seal(
        dest / "source.json",
        dict(
            catalog=sha(dest / "catalog.json"),
            inputs={k: sha(v) for k, v in files.items()},
            code=sha(Path(__file__)),
            label="Historical exploratory checks only. Neither checkpoint participates in selection.",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "horizon", "dest"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.old, args.horizon, output(args.dest))
