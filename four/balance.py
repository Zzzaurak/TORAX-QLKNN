"""Three regression tasks. Local flux regularization is always added after their combination."""

from __future__ import annotations

import numpy as np

from multistep.protocol import require


def cosine(gram: np.ndarray) -> np.ndarray:
    norm = np.sqrt(np.maximum(0, np.diag(gram)))
    denom = np.outer(norm, norm)
    return np.clip(
        np.divide(gram, denom, out=np.zeros_like(gram, dtype=float), where=denom > 0), -1.0, 1.0
    )


def surgery(gram: np.ndarray, order: np.ndarray) -> np.ndarray:
    """PCGrad in the basis of the three raw gradients. Each row is a projected task."""
    x = np.eye(3)
    for i in range(3):
        for j in order[i]:
            if i == j or gram[j, j] <= 0.0:
                continue
            dot = x[i] @ gram[:, j]
            if dot < 0:
                x[i, j] -= dot / gram[j, j]
    return x


def initial() -> dict:
    return dict(iteration=0, logvar=np.zeros(3), weight=np.ones(3), m=np.zeros(3), v=np.zeros(3))


def balance(
    method: str,
    state: dict,
    gram: np.ndarray,
    shared: np.ndarray,
    loss: np.ndarray,
    base: np.ndarray,
    order: np.ndarray,
):
    """Return the coefficients for this update, plus the state for the next update."""
    require(
        np.isfinite(gram).all() and np.isfinite(loss).all() and np.min(base) > 0, "Invalid task norms"
    )
    step = state["iteration"] + 1
    updated = dict(state, iteration=step)
    weights = state["weight"]
    transform = np.eye(3)
    if method == "pcgrad":
        transform = surgery(gram[:3, :3], order)
    elif method in ("gradnorm", "uncertainty"):
        if method == "gradnorm":
            # L1 matching with a detached target on the last shared hidden layer.
            norms = np.sqrt(np.maximum(np.diag(shared)[:3], 0.0))
            relative = loss / base
            target = np.mean(weights * norms) * (relative / max(relative.mean(), 1e-15)) ** 1.5
            grad = np.sign(weights * norms - target) * norms
            lr = 0.025
        else:
            # Gaussian log variance, using one common initial MSE to set the units.
            grad = 0.5 * (1.0 - np.exp(-state["logvar"]) * loss / base.mean())
            lr = 0.04
        m = 0.9 * state["m"] + 0.1 * grad
        v = 0.999 * state["v"] + 0.001 * grad**2
        change = lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        if method == "gradnorm":
            next_weights = np.maximum(0.05, weights - change)
        else:
            updated["logvar"] = np.clip(state["logvar"] - change, -8.0, 8.0)
            next_weights = np.exp(-updated["logvar"])
        updated.update(weight=next_weights / next_weights.mean(), m=m, v=v)
        transform = np.diag(weights)
    else:
        require(method in ("mean", "shared", "heads", "sparse"), "Unknown optimizer")
    return transform.mean(axis=0), updated, transform
