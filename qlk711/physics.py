"""Use the archived restart pairs and convergence rules in a 7_11 step function."""

from __future__ import annotations

from contextlib import contextmanager

import jax
import numpy as np

from multistep.files import EX, REF, read, verify_inputs
from multistep.protocol import TEST, TRAIN, VAL, require
from multistep.solver import Solver, host_reference, reference_values

from .config import configuration
from .network import Network, trainable


@contextmanager
def session(out, backend):
    from multistep.runtime import isolated

    with isolated(out, backend) as (original, _, env):
        net = Network()
        with trainable(net):
            yield original, net, env


class Physics(Solver):
    """Ignore the old QLKNN10D constructor. Reuse only its generic TORAX methods."""

    def __init__(self, original, net, dt=2.0, tol=1e-5):
        self.original = original
        self.joint = original.j
        self.net = net
        self.step = self.joint.experimental.make_step_fn(configuration(dt, tol))
        self.base = self.step.runtime_params_provider
        self.base(0.0)
        self.refs = {p: host_reference(self.joint, EX / f"references/ref_train_{p}.pkl") for p in TRAIN}
        self.validation = host_reference(self.joint, EX / f"references/ref_val_{VAL}.pkl")
        for mw, ref in {**self.refs, VAL: self.validation}.items():
            require(mw == ref["power_MW"], "Wrong power")
            reference_values(ref)
        with jax.default_device(jax.devices("cpu")[0]):
            scales = self.joint.training_scales(list(self.refs.values()))
        self.scale, self.weight = jax.device_put(jax.device_get(scales))
        expected = read(EX / "checks/training_windows.json")
        np.testing.assert_allclose(self.scale, expected["scales"], rtol=1e-12)
        np.testing.assert_allclose(self.weight, expected["weight"], rtol=1e-12)
        self.forward = jax.jit(self._free)

    def test_reference(self, p):
        require(p in TEST, "Unknown test power")
        path = REF / f"{p}MW/torax_states_2s.pkl"
        verify_inputs([path])
        ref = host_reference(self.joint, path)
        require(ref["power_MW"] == p, "Wrong test power")
        return ref

    def bank(self):
        pairs = [
            (s, p) for r in self.refs.values() for s, p in zip(r["states"], r["posts"], strict=True)
        ]
        self.structure = jax.tree.structure(pairs[0])
        flat = [self.structure.flatten_up_to(pair) for pair in pairs]
        frames = tuple(np.stack(col) for col in zip(*flat, strict=True))
        truth = np.concatenate([reference_values(r) for r in self.refs.values()])
        self.data = jax.device_put((frames, truth))
