"""One runtime configuration for extracting features, fitting and evaluating."""

from importlib.metadata import version
from pathlib import Path

from multistep.files import EX, SOURCE, read, sha, verify_inputs
from multistep.protocol import require

MODEL = "qlknn_7_11_v1"
MODEL_SHA = "937025d681f2403c213fb88daf3ceec1ff244a39ad5c6a16eb7220ed9a871663"
FEATURES = ("Ati", "Ate", "Ane", "Ani", "q", "smag", "x", "Ti_Te", "LogNuStar", "normni")
TARGETS = (
    "itgleading",
    "itgqediv",
    "temleading",
    "temqidiv",
    "tempfediv",
    "etgleading",
    "itgpfediv",
    "gamma_max",
)
CHANNELS = ("efi_GB_main_ion", "efe_GB", "pfe_GB")


def configuration(dt=2.0, tol=1e-5):
    import torax
    from fusion_surrogates.qlknn.models import registry

    verify_inputs([EX / "configs/baseline.json", SOURCE / "vendor/iterhybrid.mat2cols"])
    require(
        version("torax") == "2.0.0"
        and version("fusion_surrogates") == "0.4.8"
        and sha(Path(registry.MODELS[MODEL])) == MODEL_SHA,
        "Unexpected package or 7_11 model",
    )
    cfg = read(EX / "configs/baseline.json")
    cfg["geometry"]["geometry_directory"] = str(SOURCE / "vendor")
    tr = cfg["transport"]["core_transport_models"]["qlknn"]
    del tr["model_path"]
    tr.update(
        qlknn_model_name=MODEL,
        collisionality_multiplier=1.0,
        ITG_flux_ratio_correction=1.0,
        ETG_correction_factor=1 / 3,
        clip_inputs=False,
    )
    cfg["time_step_calculator"]["dt"] = dt
    cfg["solver"].update(residual_tol=tol, residual_coarse_tol=tol)
    tc = torax.ToraxConfig.from_dict(cfg)
    runtime = tc.transport.core_transport_models["qlknn"]
    require(
        runtime.qlknn_model_name == MODEL
        and runtime.rotation_mode.name == "OFF"
        and runtime.collisionality_multiplier == 1
        and runtime.ETG_correction_factor == 1 / 3
        and runtime.ITG_flux_ratio_correction == 1
        and not runtime.clip_inputs,
        "Transport mismatch",
    )
    return tc
