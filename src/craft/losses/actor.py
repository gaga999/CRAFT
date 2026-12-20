"""Actor objective: normalized critic score plus (weighted) chunk BC.

L = -critic_weight * score / sg(mean|score|)
    + bc_weight * mean_i(w_i * mean((prediction_i - sg(target_i))^2))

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


def actor_loss(
    score, prediction, target, bc_weight, weights=None, *, critic_weight=1.0
):
    scale = jax.lax.stop_gradient(jnp.abs(score).mean() + 1e-6)
    q_loss = -score.mean() / scale
    per_sample = jnp.square(prediction - jax.lax.stop_gradient(target)).mean((1, 2))
    if weights is not None:
        per_sample = jax.lax.stop_gradient(weights) * per_sample
    bc = per_sample.mean()
    loss = bc_weight * bc
    if critic_weight:
        loss = critic_weight * q_loss + loss
    return loss, (q_loss, bc)
