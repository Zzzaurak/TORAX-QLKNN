"""Frozen neural predictions on archived and new 22-24 s forcing pairs."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from multistep.protocol import require

from . import circular_penalty as fit
from . import circular_ramp as ramp
from . import response_nn as prior


def models(runs, old):
    result = fit.catalogue(old, runs, runs / "circular-penalty")
    require(
        set(result) == set(fit.MODELS) and len(result) == 37, "Incomplete catalogue"
    )
    return {k: result[k] for k in fit.MODELS}


@contextmanager
def experiment():
    sources = (*prior.SOURCES, "circular_penalty", "circular_ramp", "ramp_predict")
    with patch.multiple(
        prior, context=ramp.context, models=models, DOC=ramp.DOC, SOURCES=sources
    ):
        yield


def run(old, runs, case, drive, backend):
    require(case in ramp.CASES and drive in ramp.DRIVES, "Unexpected forcing")
    root = runs / "circular-ramp"
    with experiment():
        prior.evaluate(runs, old, root, case, drive, backend)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "runs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("case", choices=ramp.CASES)
    cli.add_argument("drive", choices=ramp.DRIVES)
    cli.add_argument("--backend", choices=("gpu", "cpu"), required=True)
    run(**vars(cli.parse_args()))
