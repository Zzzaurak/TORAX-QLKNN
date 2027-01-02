"""Per-frame errors from six frozen pairs in the offline explorer."""

from __future__ import annotations

from itertools import product

import numpy as np

from multistep.files import load_arrays, read, sha
from multistep.protocol import require

from . import audit_neural as audit
from .design import SEEDS


def pack(z, records, pairs):
    rows = {}
    failures = 0
    for pair, mw, clock in product(pairs, audit.POWERS, audit.SCHEMES):
        for mask in audit.MASKS:
            key = audit.names(pair, mw, clock, mask)
            r = records[key]
            if not r["complete"]:
                require(key not in z, "Uncommitted forecast")
                failures += 1
                continue
            traces = {}
            for level in audit.GRIDS:
                ref = audit.reference_key(mw, level)
                series = audit.powers(z[key], z[ref], z[ref + "_weight"])
                trace = np.sqrt(series).T.round(11)
                require(trace.shape == (3, 40), "Unexpected time axis")
                if level == "fine":
                    np.testing.assert_allclose(
                        np.sqrt((trace**2).mean(axis=1)), r["fine"], atol=1.0e-10, rtol=1.0e-9
                    )
                traces[level] = trace.tolist()
            rows[key] = {**traces, "calls": r["calls"], "inner": r["inner"]}
    require(len(rows) + failures == len(records), "Unexpected neural forecast")
    return {"runs": rows, "failures": failures, "masks": audit.MASKS}


def contents(base, folder):
    if folder is None:
        return None
    stamp = folder / "manifest.json"
    proof = sha(stamp)
    audit.verify(folder)
    meta = read(stamp)
    previous = read(base / "transfer_average/weights/models.json")["models"]
    for k in ("OldOld", "MixOld"):
        v = previous[k]
        require(meta["models"]["warm"][k] == [v["native"], v["numpy"]], "Wrong transfer models")
    for i, seed in enumerate(SEEDS):
        for mask, label in [("000", "A-mean"), ("111", "D-pcgrad")]:
            for power in audit.POWERS:
                p = base / "evaluation" / f"{label}-120-{seed}" / f"{power}.json"
                key = audit.names(str(i), power, "regular", mask)
                if meta["records"][key]["complete"]:
                    require(meta["inputs"]["previous_" + key] == sha(p), "Wrong reference run")
    bundle = pack(load_arrays(folder / "profiles.npz"), meta["records"], audit.PAIRS)
    require(proof == sha(stamp), "Changed channel comparison")
    return {"receipt": proof, **bundle}
