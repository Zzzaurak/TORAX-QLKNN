"""Recompute the D training diagnostics without altering the frozen main-trial verifier."""

import numpy as np

from multistep.protocol import TRAIN, require
from multistep.selection import validate_steps

from . import audit
from .balance import balance, cosine, initial
from .design import BUDGET, CAP


def checked(x, y):
    np.testing.assert_allclose(x, y, rtol=1.0e-8, atol=1.0e-11)


def history(pilot, arm, sched, rows, *, cap):
    require(
        arm.sampler == "D"
        and arm.strategy in ("mean", "pcgrad")
        and len(rows) == BUDGET,
        "Only the full paired D training design is allowed",
    )
    state = initial()
    priority = np.array(pilot["priority"])
    base = np.array(pilot["means"])
    results = []
    for k, (r, origin, order) in enumerate(
        zip(rows, sched["D"], sched["order"], strict=True), 1
    ):
        p, t = map(int, origin)
        slot = TRAIN.index(p), t // 2
        require(
            (p, t, k, priority[slot], None)
            == (r["power"], r["start"], r["update"], r["prior"], r["probability"]),
            "Different origin, order or sampling history",
        )
        seg = r["steps"]
        validate_steps(seg, [t + 2, t + 4], cap)
        loss = np.asarray(r["loss"])
        np.testing.assert_allclose(
            loss.mean(), r["objective"], rtol=1.0e-11, atol=1.0e-16
        )
        priority[slot] = r["objective"]
        g = np.asarray(r["full"])
        coef, state, proj = balance(
            arm.strategy, state, g, np.asarray(r["last"]), loss, base, order
        )
        direction = np.r_[coef, 1.0]
        dots = g @ direction
        actual = np.asarray(r["descent_dots"]) / np.maximum(
            r["delta_norm"] * np.sqrt(np.diag(g)), 1.0e-40
        )
        post = cosine(proj @ g[:3, :3] @ proj.T)
        checked(coef, r["coef"])
        checked(proj, r["transform"])
        checked(np.sqrt(max(0.0, direction @ dots)), r["norm"])
        checked(actual, r["actual_cos"])
        checked(post, r["post_cos"])
        require(
            np.isfinite(actual).all() and np.max(abs(actual)) <= 1.0000001,
            "Invalid Adam descent",
        )
        fields = {f"post_{q}": post[i, j] for q, (i, j) in audit.PAIRS.items() if j < 3}
        for i, task in enumerate(audit.TASKS):
            fields.update(
                {
                    f"coef_{task}": direction[i],
                    f"raw_{task}": dots[i],
                    f"adam_{task}": actual[i],
                }
            )
        results.append(
            {
                "update": k,
                "prior": r["prior"],
                "probability": None,
                "power": p,
                "start": t,
                "band": t // 10 * 10,
                "late": t >= 60,
                "tail": t >= 72,
                "ti": loss[0],
                "te": loss[1],
                "ne": loss[2],
                "local": r["auxiliary"],
                "seconds": r["seconds"],
                "norm": r["norm"],
                "delta": r["delta_norm"],
                "accepted": sum(x["accepted"] for x in seg),
                "inner": sum(sum(x["inner"]) for x in seg),
                "outer": sum(sum(x["outer"]) for x in seg),
                **audit.matrix(r),
                **fields,
            }
        )
    # The old solver settings fit the original cap, so both implementations
    # must give the same derived training statistics in the overlapping case.
    if cap == CAP:
        ref = audit.history(pilot, arm, sched, rows)
        for a, b in zip(results, ref, strict=True):
            require(a.keys() == b.keys(), "Different audit fields")
            for key in a:
                require(a[key] == b[key], "Audit discrepancy in " + key)
    return results
