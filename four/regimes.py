"""Physical inputs for true QuaLiKiz, stock TORAX forecasts and numerical controls.

Cases have no model-specific adjustments. The analytic geometry requires an
initial current profile, so we also provide the same initialization in CHEASE.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from multistep.protocol import require

CASES = (
    "control",
    "wave",
    "location",
    "width",
    "temperature",
    "density",
    "current",
    "circular",
    "jprofile",
)
WAVE_MW = {0: 20, 10: 24, 20: 20, 30: 16, 40: 20, 50: 24, 60: 20, 70: 16, 80: 20}
SIGNAL = (
    "geometry",
    "profile_conditions",
    "sources",
    "neoclassical",
    "pedestal",
    "plasma_composition",
    "numerics",
)
START = (
    (0.002, 5),
    (0.006, 6),
    (0.014, 8),
    (0.030, 10),
    (0.062, 16),
    (0.126, 16),
    (0.25, 20),
    (0.5, 25),
    (1.0, 40),
    (1.5, 25),
    (2.0, 20),
)


def settings(config: dict, case: str) -> dict:
    """Apply to the 20 MW configuration, leaving the transport model and solver untouched."""
    require(case in CASES, "Unknown scenario")
    c = deepcopy(config)
    pc = c["profile_conditions"]
    h = c["sources"]["generic_heat"]
    require(h["P_total"] == 20e6 and pc["I_p"]["80"] == 10.5e6, "Expected original ramp")
    if case == "wave":
        h["P_total"] = {str(t): float(v) * 1e6 for t, v in WAVE_MW.items()}
    elif case == "location":
        h["gaussian_location"] = 0.32
    elif case == "width":
        h["gaussian_width"] = 0.145
    elif case == "temperature":
        modify(pc, "T_e", 0.20)
        modify(pc, "T_i", -0.10)
    elif case == "density":
        modify(pc, "n_e", 0.18)
    elif case == "current":
        pc["I_p"]["80"] = 9.0e6
    if case in ("circular", "jprofile"):
        pc.update(psi_source="j", initial_j_is_total_current=True)
        if case == "circular":
            c["geometry"] = dict(
                model_name="circular", n_rho=25, R_major=6.2, a_minor=2.0, B_0=5.3, elongation_LCFS=1.55
            )
    return c


def modify(pc: dict, key: str, amount: float) -> None:
    initial = pc[key]["0.0"]
    for pos, v in initial.items():
        u = min(float(pos) / 0.9, 1.0)
        initial[pos] = v * (1 + amount * (1 - u * u) ** 2)


def physical(config: dict) -> dict:
    """Path independent common inputs, used to check that both simulators see the same case."""
    d = deepcopy({k: config[k] for k in SIGNAL})
    if d["geometry"]["model_name"] == "chease":
        d["geometry"].pop("geometry_directory", None)
        d["geometry"]["geometry_file"] = d["geometry"]["geometry_file"].split("/")[-1]
    return d


def time_grid(level: int) -> np.ndarray:
    """Two matched grids with every 2 s target as an actual integration state."""
    require(level in (1, 2, 4), "Refinement factor must be 1, 2 or 4")
    blocks = [*START, (4.0, 40), *((float(t), 32 if t <= 46 else 64) for t in range(6, 81, 2))]
    result = [0.0]
    for end, steps in blocks:
        result.extend(np.linspace(result[-1], end, steps * level + 1)[1:])
    t = np.array(result)
    dt = np.diff(t)
    require(np.all(dt > 0) and np.max(dt[1:] / dt[:-1]) < 2.1, "Bad BDF step ratio")
    require(np.isin(np.arange(0, 81, 2), t).all(), "Missing evaluation target")
    return t
