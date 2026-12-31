"""Export verified numeric references, keeping the physical holdouts separate from training."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from multistep.files import ROOT, exclusive, output, seal, sha, table
from multistep.protocol import require

from .audit_dataset import PARTS, inspect, verify
from .features import new_block
from .physical_data import ALL, EXTERNAL, TRAIN_EXTRA
from .portion import identifier, verified


def pack(reference, dest, end, features=None):
    require(
        PARTS["training"] == TRAIN_EXTRA
        and PARTS["held_out"] == EXTERNAL
        and set(ALL) == {k for v in PARTS.values() for k in v},
        "Different physical partition",
    )
    require((end == 80) == (features is not None), "Training labels require the 80 s edition")
    sources = {}
    files = {}

    def put(src, fp):
        fp.parent.mkdir(exist_ok=True, parents=True)
        digest = sha(src)
        if not fp.exists():
            shutil.copyfile(src, fp)
        require(sha(fp) == digest, "Data changed")
        files[str(fp.relative_to(dest))] = digest

    for group, names in PARTS.items():
        for name in names:
            for level in (1, 2):
                _, info = verified(reference, name, level, end)
                key = identifier(name, level, end)
                target = dest / group / f"{name}-L{level}.npz"
                put(reference / (key + ".npz"), target)
                sources[key] = {
                    k: info[k]
                    for k in (
                        "case",
                        "level",
                        "setup",
                        "profiles",
                        "chain",
                        "transition",
                        "alignment",
                        "features",
                    )
                }
                if group == "training" and features is not None:
                    new_block(features, name, level)
                    source = features / f"{name}-{level}.npz"
                    sources[key]["training"] = sha(source.with_suffix(".json"))
                    put(source, dest / group / "flux" / target.name)
    rows, n = inspect(dest, end, features is not None)
    table(dest / "quality.csv", rows)
    shutil.copyfile(ROOT / "four" / "audit_dataset.py", dest / "audit_dataset.py")
    shutil.copyfile(ROOT / "four" / "DATASET.zh-CN.md", dest / "README.md")
    seal(
        dest / "manifest.json",
        {
            "end": end,
            "training": features is not None,
            "rows": n,
            "partition": PARTS,
            "npz": files,
            "provenance": sources,
            "code": sha(Path(__file__)),
            "check": sha(dest / "audit_dataset.py"),
            "quality": sha(dest / "quality.csv"),
        },
    )
    verify(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--end", type=int, choices=(18, 80), required=True)
    cli.add_argument("--features", type=Path)
    args = cli.parse_args()
    with exclusive(output(args.dest)):
        pack(args.reference, args.dest, args.end, args.features)
