"""Actor objective: normalized critic score plus (weighted) BC.

L = -score / sg(mean|score|) + bc_weight * mean_i(w_i * mean((y_hat_i - sg(y_i))^2)) / v

y is a dataset latent, dataset action or frozen prior action mean, so
the raw BC scale depends on the space. v = 1, or with `normalize` the batch
variance of y per output dimension, averaged over dimensions (stop-gradient):
BC is then a fraction of the data spread in either space.
For variance-weighted prior BC, divide each squared residual by its own
frozen action variance before averaging over time and coordinates.

The score normalization follows the reference CRL+AC actor (scale-invariant Q
term). w_i = 1, or advantage weights exp(beta * A_i) clipped at max_weight,
with A_i = (score(s, z_data, g) - baseline) / sg(mean|score(s, z_data, g)|).
"""

import jax
import jax.numpy as jnp


def advantage_weights(data_score, baseline, beta, max_weight):
    scale = jax.lax.stop_gradient(jnp.abs(data_score).mean() + 1e-6)
    advantage = jax.lax.stop_gradient((data_score - baseline) / scale)
    weights = jnp.minimum(jnp.exp(beta * advantage), max_weight)
    return weights, advantage


def data_variance(target):
    """Per-dimension batch variance of [B, H, D] data, averaged over D."""
    return target.reshape(-1, target.shape[-1]).var(0).mean()


def actor_loss(
    score,
    prediction,
    target,
    bc_weight,
    weights=None,
    normalize=False,
    guided=True,
    *,
    variance=None,
):
    """`prediction`, `target`: [B, H, Z] latents or [B, H, A] action chunks.

    With `guided=False` the loss is the BC term alone; `q_loss` is still
    returned as a metric.
    """
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("BC prediction and target must share a [B, H, D] shape")
    scale = jax.lax.stop_gradient(jnp.abs(score).mean() + 1e-6)
    q_loss = -score.mean() / scale
    target = jax.lax.stop_gradient(target)
    squared = jnp.square(prediction - target)
    if variance is not None:
        if variance.shape != prediction.shape:
            raise ValueError("Prior variance must match every action coordinate")
        squared = squared / jax.lax.stop_gradient(variance)
    per_sample = squared.mean((1, 2))
    if normalize:
        per_sample = per_sample / (data_variance(target) + 1e-6)
    if weights is not None:
        per_sample = jax.lax.stop_gradient(weights) * per_sample
    bc = per_sample.mean()
    loss = q_loss + bc_weight * bc if guided else bc_weight * bc
    return loss, (q_loss, bc)
