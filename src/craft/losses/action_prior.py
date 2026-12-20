"""Moments of a frozen tanh-Gaussian in executed action coordinates."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import ndtr

# Integrate each side of the tanh transition separately. Truncate standard
# normal tails beyond 8 sigma and use tanh(x) = +/-1 for |x| >= 8.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


def action_moments(distribution):
    """Return E[tanh(X)] and Var[tanh(X)] for independent Gaussian X."""
    mu, log_std = jax.lax.stop_gradient(distribution)
    std = jnp.exp(log_std)
    lo, mid, hi = [jnp.clip((x - mu) / std, -8, 8) for x in (-8, 0, 8)]
    left, right = ndtr(lo), ndtr(-hi)

    def interval(a, b):
        half = (b - a)[..., None] / 2
        z = a[..., None] + half * (1 + _NODES)
        mass = half * _WEIGHTS * jnp.exp(-0.5 * z**2) / jnp.sqrt(2 * jnp.pi)
        return jnp.tanh(mu[..., None] + std[..., None] * z), mass

    parts = (interval(lo, mid), interval(mid, hi))
    mean = right - left + sum((y * w).sum(-1) for y, w in parts)
    mean = jnp.clip(mean, -1, 1)
    # Center before squaring to avoid cancellation near saturated actions.
    variance = left * (1 + mean) ** 2 + right * (1 - mean) ** 2
    variance += sum((w * (y - mean[..., None]) ** 2).sum(-1) for y, w in parts)
    return mean, variance
