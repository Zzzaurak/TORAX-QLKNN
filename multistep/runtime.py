"""Enter the patched package copy before any training import."""

from __future__ import annotations

import importlib.metadata
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from .files import EX, ROOT, SOURCE, sha, training_inputs
from .protocol import require


@contextmanager
def isolated(out: Path, backend: str):
    require(not sys.flags.optimize, "Python assertions must remain enabled")
    require(sys.platform == "linux" and sys.version_info[:2] == (3, 13), "Use Linux and Python 3.13")
    os.environ.update(JAX_ENABLE_X64="true", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(out.parent / ".jax-cache"))
    if backend == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    sys.dont_write_bytecode = True
    hashes = training_inputs()
    sys.path[:0] = [str(ROOT / "tools"), str(EX / "src")]
    from run_stage import isolated_torax, relocate_step

    with isolated_torax(out) as tmp:
        relocate_step(EX, tmp)
        import paired_support as original

        jax = original.jax
        require(Path(original.q.TORAX_PATH) == tmp / "torax", "Wrong TORAX patch destination")
        require(
            jax.config.x64_enabled and jax.default_backend() == backend,
            f"Expected {backend} with x64, got {jax.devices()}",
        )
        versions = {
            x: importlib.metadata.version(x)
            for x in ("torax", "jax", "jaxlib", "optax", "flax", "numpy", "scipy")
        }
        pins = (SOURCE / "configs/requirements.final.lock.txt").read_text().splitlines()
        require(all(f"{x}=={v}" in pins for x, v in versions.items()), "Environment differs from lock")
        env = dict(
            python=sys.version.split()[0],
            versions=versions,
            backend=backend,
            device=jax.devices()[0].device_kind,
            x64=True,
            preallocate=False,
            isolated=True,
            relocated=sha(tmp / "baseline.json"),
        )
        print("RUNTIME", env, flush=True)
        yield original, hashes, env
