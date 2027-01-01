"""Archive complete numeric ramps and accepted neural steps without pickled solver state."""

from __future__ import annotations

import argparse
import shutil
from itertools import product
from pathlib import Path

import numpy as np

from multistep.files import exclusive, output, read, save_arrays, seal, sha
from multistep.metrics import UNITS
from multistep.protocol import require

from . import audit_response, response_ref, response_scores
from .power_response import CAPS, CASES, DOC, DRIVES, LEVELS, START
from .response_nn import models


def paths(base, root, case, catalogue, proof):
    fine, truth = response_ref.context(base / "revised", case)
    paths = {"volume": truth["volume"][-1]}
    for lv, drive in product(LEVELS, DRIVES):
        p = response_ref.directory(root, case, drive, lv)
        proof[p.name] = sha(p / "verified.json")
        ref = response_ref.verified(base / "revised", p, fine, truth, case, drive, lv)
        require(ref is not None, "Incomplete physical branch")
        key = f"L{lv}_{drive}"
        paths[key] = ref["y"] / UNITS
        paths[key + "_t"] = ref["t"]
        power = np.asarray(read(p / "verified.json")["power"], dtype=float)
        np.testing.assert_allclose(paths.setdefault("power_" + drive, power), power)
    bank = dict(
        response_scores.records(
            root,
            case,
            catalogue,
            fine["anchors"][START],
            fine["setup"]["inputs"],
            proof,
        )
    )
    complete = 0
    for k, cap, drive in product(catalogue, CAPS, DRIVES):
        z = bank[k, cap, drive]
        if z is not None:
            key = f"{k}_c{CAPS.index(cap)}_{drive}"
            paths[key] = z["y"] / UNITS
            paths[key + "_records"] = z["records"]
            complete += 1
    return paths, complete


def archive(base, study, root, dest):
    src = root / "summary"
    spec = read(src / "proof.json")
    catalogue = models(base, study)
    require(
        spec["protocol"] == sha(DOC)
        and spec["code"] == sha(Path(response_scores.__file__))
        and spec["models"] == {k: row[1]["sha256"] for k, row in catalogue.items()}
        and set(spec["files"]) == audit_response.FILES
        and all(sha(src / k) == v for k, v in spec["files"].items()),
        "Unexpected source files or weights",
    )
    with exclusive(dest):
        if (dest / "archive.json").is_file():
            require(
                sha(src / "proof.json") == sha(dest / "proof.json")
                and sha(Path(audit_response.__file__))
                == sha(dest / "audit_response.py"),
                "Archive already used",
            )
            return audit_response.verify(dest)
        require(
            {p.name for p in dest.iterdir()} == {".lock"},
            "Choose a new archive directory",
        )
        digests = {}
        proof = {}
        count = 0
        for case in CASES:
            values, complete = paths(base, root, case, catalogue, proof)
            count += complete
            p = dest / (case + "-paths.npz")
            save_arrays(p, **values)
            digests[p.name] = sha(p)
        require(spec["inputs"] == proof, "Different source runs")
        for name in [*spec["files"], "proof.json"]:
            shutil.copyfile(src / name, dest / name)
        shutil.copyfile(Path(audit_response.__file__), dest / "audit_response.py")
        seal(
            dest / "archive.json",
            {
                "proof": sha(src / "proof.json"),
                "paths": digests,
                "complete": count,
                "code": sha(Path(__file__)),
                "audit": sha(dest / "audit_response.py"),
            },
        )
        return audit_response.verify(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "study", "root", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    archive(
        args.base.resolve(),
        args.study.resolve(),
        args.root.resolve(),
        output(args.dest),
    )
