"""Differentiable two-output rollouts from the five added training regimes."""

from __future__ import annotations

import numpy as np

from multistep.files import read, sha
from multistep.protocol import TIMES, TRAIN, require
from multistep.selection import validate_steps
from qlk711.schemes import SCHEMES

from .features import trusted_pair
from .physical_data import TRAIN_EXTRA, verified
from .regimes import WAVE_MW, physical
from .scenario import parameters
from .tasks import PLAN, TWO


def new_providers(sim, names):
    import torax

    group = {}
    for case in names:
        require(case in (*TRAIN_EXTRA, "control"), "Held-out regimes cannot enter training")
        cfg = parameters(case)
        cfg["time_step_calculator"]["dt"] = SCHEMES["resolved"][0]
        step = sim.joint.experimental.make_step_fn(torax.ToraxConfig.from_dict(cfg))
        rp = step.runtime_params_provider
        for time in (0.0, 10.0, 30.0, 80.0):
            dynamic = rp(time)
            channel = dynamic.sources["generic_heat"]
            h = cfg["sources"]["generic_heat"]
            expected = WAVE_MW[int(time)] * 1e6 if case == "wave" else 20e6
            np.testing.assert_allclose(
                [channel.P_total, channel.gaussian_location, channel.gaussian_width],
                [expected, h["gaussian_location"], h["gaussian_width"]],
                rtol=1e-12,
            )
        group[case] = rp
    return group


def load_refs(base, reference=None):
    from multistep.solver import reference_values

    from .metrics import FIELDS

    refs = {}
    sources = {}
    for case in TRAIN_EXTRA:
        name = case + "-2"
        folder = (reference if reference is not None else base / "ref") / name
        data, info = verified(base / "physical", case, 2)
        require(
            info["setup"] == sha(folder / "setup.json")
            and info["source"] == sha(folder / "done.json")
            and read(folder / "setup.json")["inputs"] == physical(parameters(case)),
            "Expansion case not matched",
        )
        s, p = zip(
            *(trusted_pair(folder / "blocks", info["anchor_pairs"][str(t)]) for t in TIMES), strict=True
        )
        ref = dict(states=s, posts=p)
        require(case not in refs, "Duplicate regime")
        np.testing.assert_array_equal(
            reference_values(ref), np.stack([data[k][data["anchors"]] for k in FIELDS], axis=-1)
        )
        sources[case] = sha(base / "physical" / (name + ".json"))
        refs[case] = ref
    return refs, sources


class ExtraWindows:
    def __init__(self, sim, refs):
        import jax

        from multistep.solver import reference_values

        self.names = tuple(refs)
        self.sim = sim
        self.providers = new_providers(sim, self.names)
        pairs = [(s, p) for r in refs.values() for s, p in zip(r["states"], r["posts"], strict=True)]
        self.structure = jax.tree.structure(pairs[0])
        flat = [self.structure.flatten_up_to(pair) for pair in pairs]
        frames = tuple(np.stack(col) for col in zip(*flat, strict=True))
        truth = np.concatenate([reference_values(r) for r in refs.values()])
        self.data = jax.device_put((frames, truth))
        self.gradient = jax.jit(jax.value_and_grad(self.objective, has_aux=True))

    def objective(self, p, data, runtime, index):
        import jax
        import jax.numpy as jnp

        from multistep.solver import advance

        sim = self.sim
        bank, target = data
        provider = sim.joint.tq.provider_with_params(runtime, p)
        pair = self.structure.unflatten([v[index] for v in bank])

        def run(tup, i):
            stop = ((i % len(TIMES)) + 1) * 2.0
            tup, ev = advance(sim.joint, sim.step, provider, tup, stop, sim.cap)
            dy = (ev[2] - target[i + 1]) / sim.scale
            return tup, (jnp.sum(dy**2 * sim.weight[:, None], axis=0), ev)

        _, (loss, evidence) = jax.lax.scan(run, pair, index + jnp.arange(2, dtype=jnp.int32))
        mean = loss.mean(axis=0)
        return mean.mean(), (evidence, mean)

    def solve(self, p, case, t0):
        require(case in self.names and t0 in range(0, 78, 2), "Unsupported training slot")
        idx = self.names.index(case) * len(TIMES) + t0 // 2
        return self.gradient(p, self.data, self.providers[case], np.int32(idx))


def compare(sim, p):
    """Check the dynamic-provider path against a known full JAX gradient for 20 MW."""
    import jax

    from qlk711.rollout import unpack

    require(20 in TRAIN, "Bad plan")
    control = ExtraWindows(sim, {"control": sim.refs[20]})
    data = []
    for t in (0, 22, 76):
        (loss, (steps, mse)), g = sim.gradient(p, *sim.arguments(20, t, PLAN, TWO))
        (alt, (records, other)), h = control.solve(p, "control", t)
        np.testing.assert_allclose(loss, alt, rtol=1e-9, atol=1e-14)
        np.testing.assert_allclose(mse, other, rtol=1e-9, atol=1e-14)
        a, aa = unpack(steps, [t + 2, t + 4], sim.cap)
        b, bb = unpack(records, [t + 2, t + 4], sim.cap)
        validate_steps(a, [t + 2, t + 4], sim.cap)
        validate_steps(b, [t + 2, t + 4], sim.cap)
        np.testing.assert_allclose(aa, bb, rtol=1e-9, atol=1e-10)
        x, y = [np.concatenate([np.asarray(v).ravel() for v in jax.tree.leaves(r)]) for r in (g, h)]
        gap = float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-12))
        require(gap <= 1e-7, "Unmatched task gradient")
        data.append(dict(start=t, mse=np.asarray(other).tolist(), relative_gradient=gap))
        print("PROVIDER", t, gap, flush=True)
    return data
