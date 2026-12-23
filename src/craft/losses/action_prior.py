"""Likelihood of bounded demonstrations under a tanh-Gaussian policy."""

import jax.numpy as jnp
from jax.scipy.special import log_ndtr


def action_nll(actions, distribution):
    """Mean NLL per coordinate, censoring the outer 0.001 at either bound."""
    mean, log_std = distribution
    limit = 0.999
    bounded = jnp.clip(actions, -limit, limit)
    raw = jnp.arctanh(bounded)
    residual = (raw - mean) * jnp.exp(-log_std)
    # Interior density includes the change of variables. At either endpoint
    # integrate the tail beyond the threshold instead of inverting +/-1.
    interior = (
        0.5 * (residual**2 + jnp.log(2 * jnp.pi)) + log_std + jnp.log1p(-(bounded**2))
    )
    tail = -log_ndtr(jnp.where(actions > 0, -residual, residual))
    return jnp.where(jnp.abs(actions) >= limit, tail, interior).mean()
