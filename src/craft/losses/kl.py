"""Diagonal Gaussian KL(q || p), elementwise; callers choose the reduction."""

import jax.numpy as jnp


def gaussian_kl(q, p):
    """`q`, `p`: (mean, log_std) pairs of equal shape -> elementwise KL in nats."""
    (mean_q, log_std_q), (mean_p, log_std_p) = q, p
    log_ratio = log_std_q - log_std_p
    return (
        -log_ratio
        + 0.5
        * (
            jnp.exp(2 * log_ratio)
            + jnp.square(mean_q - mean_p) * jnp.exp(-2 * log_std_p)
        )
        - 0.5
    )
