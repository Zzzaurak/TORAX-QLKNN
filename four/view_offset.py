"""Offline output-only corrections linked to the 128-step native controls."""

from __future__ import annotations

import numpy as np

from multistep.files import read, sha
from multistep.protocol import TEST, require

from .audit_offsets import METHODS, NUMBERS, required, verify
from .profile_offset import read_anchor
from .view_native import FILES

FIELDS = ("te", "ti", "ne", "te_no_events")


def pack(rows, native):
    """Preserve the same metric window in denominators and the three-power mean."""
    needed = required(len(rows))
    bank = {}
    for row in rows:
        c = row["case"]
        if isinstance(c, (float, int)):
            require(float(c).is_integer(), "Invalid power")
            c = str(int(c))
        j, n = row["level"], row["end"]
        key = c, row["model"], row["method"], j, n
        require(
            key in needed and type(row["positive"]) is bool, "Duplicate record or invalid label"
        )
        needed.remove(key)
        data = [row[name] for name in FIELDS[: (4 if c in NUMBERS else 3)]]
        require(np.isfinite(data).all() and min(data) >= 0, "Bad score")
        if c not in NUMBERS:
            view = native["cases"][f"{c}/{int(j)}/{int(n)}"]
            require(
                row["passed"] == view["passed"] and row["peak"] == view["peak"],
                "Different reference",
            )
        if key[2] == "raw":
            require(row["positive"], "Bad raw prediction")
            slot = 3 * list(FILES).index(key[1]) + 1
            if c not in NUMBERS or j == 2:
                peer = (native["powers"][c] if c in NUMBERS else view["values"])[slot]
                require(peer is not None, "Missing raw controls")
                np.testing.assert_allclose(
                    data[:3], [peer[0], peer[2], peer[3]], atol=1e-10, rtol=1e-7
                )
        bank[key] = data if row["positive"] else None
    require(not needed, "Partial output table")
    output = {}
    for c, j, n in sorted({(k[0], k[3], k[4]) for k in bank}):
        names = METHODS if c in NUMBERS else ("raw", "offset20")
        output[f"{c}/{int(j)}/{int(n)}"] = [
            {q: bank[c, key, q, j, n] for q in names} for key in FILES
        ]
    for level in (1, 2):
        group = []
        for key in FILES:
            means = {}
            for tag in METHODS:
                vals = [bank[str(m), key, tag, level, 80] for m in TEST]
                means[tag] = None if None in vals else np.mean(vals, axis=0).tolist()
            group.append(means)
        output[f"test/{level}/80"] = group
    return output


def check_sources(src, receipts, profiles):
    """The archive stores transfer evidence separately from the four power paths."""
    require(set(src["native"]) == set(FILES.values()), "Unexpected native model set")
    expected = dict(src["native"])
    if profiles:
        expected["physical"] = sha(profiles / "proof.json")
    if "transfer" in src:
        require(profiles and src["transfer"] == expected["physical"], "Wrong transfer scores")
    require(expected == receipts, "Native paths differ")


def offsets(root, path, profiles, native, table):
    if not path:
        return None
    require(native is not None, "Enable native-file comparisons")
    verify(path)
    m = read(path / "manifest.json")
    src = m["sources"]
    check_sources(src, native["receipts"], profiles)
    beta = []
    for k in FILES:
        anchor = path / "anchors" / (k + ".npz")
        p = root / "power_anchors" / k
        control = p / "controls"
        require(
            src[k] == sha(control / "done.json")
            and read(control / "setup.json")["fit"] == sha(p / "fit.json")
            and read(p / "fit.json")["anchors"] == sha(anchor),
            "Different calibration",
        )
        beta.append(read_anchor(anchor)["fraction"][[1, 0, 2, 1]].tolist())
    return {
        "scores": pack(table(path / "scores.csv"), native),
        "beta": beta,
        "receipt": sha(path / "manifest.json"),
    }
