"""Separate the original solver protocol, the startup experiment and numerical sensitivity checks."""

STARTUP = {"0": 0.5, "2": 2.0}
SCHEMES = {
    "main": (2.0, 1e-5),
    "startup": (STARTUP, 1e-5),
    "half": (0.5, 1e-5),
    "fine": (0.125, 1e-5),
    "tight": (2.0, 1e-6),
}
DIAG_KEYS = ("warm.A", "warm.B", "selected.total", "selected.te", "selected.guarded", "startup.guarded")


def requested(catalog, scheme):
    if scheme not in SCHEMES:
        raise ValueError(scheme)
    if scheme == "main":
        return sorted(
            k for k in catalog["entries"] if not k.startswith("startup.") or k == "startup.guarded"
        )
    if scheme == "startup":
        return sorted(k for k in catalog["entries"] if k.startswith(("startup.", "warm.", "selected.")))
    return list(DIAG_KEYS)


def own_setting(name, scheme):
    return scheme == ("startup" if name.startswith("startup.") else "main")
