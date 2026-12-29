"""Separate the original experiment, two fixed onset settings and numerical sensitivity checks."""

STARTUP = {"0": 0.5, "2": 2.0}
SCHEMES = {
    "main": (2.0, 1e-5),
    "startup": (STARTUP, 1e-5),
    "resolved": ({"0": 0.125, "2": 2.0}, 1e-5),
    "sharper": ({"0": 0.0625, "2": 2.0}, 1e-5),
    "one": (1.0, 1e-5),
    "half": (0.5, 1e-5),
    "quarter": (0.25, 1e-5),
    "fine": (0.125, 1e-5),
    "tight": (2.0, 1e-6),
}
SELECTION_SCHEMES = ("main", "startup", "resolved")
DIAG_KEYS = (
    "warm.A",
    "warm.B",
    "warm.local",
    "selected.total",
    "selected.te",
    "selected.guarded",
    "startup.guarded",
    "longfit.guarded",
    "resolved.guarded",
)


def requested(catalog, scheme):
    if scheme not in SCHEMES:
        raise ValueError(scheme)
    keys = catalog["entries"]
    if scheme in SELECTION_SCHEMES:
        return sorted(
            k
            for k in keys
            if own_setting(k, scheme)
            or k in DIAG_KEYS
            or k.startswith("warm.")
            or (scheme == "main" and k in ("longfit.fine_q1_e24", "longfit.paired_q1_e24"))
        )
    rollout = (
        "matrix.multi2.score",
        "matrix.multi4.score",
        "matrix.multi8.score",
        "structures.mlp.score",
        "structures.residual.score",
    )
    return [k for k in (*DIAG_KEYS, *rollout) if k in keys]


def own_setting(name, scheme):
    if name.startswith("startup."):
        return scheme == "startup"
    if name.startswith(("resolved.", "resolved_", "longfit.")):
        return scheme == "resolved"
    return scheme == "main"
