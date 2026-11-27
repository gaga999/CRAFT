"""Actor objective: normalized critic score plus (weighted) BC.

L = -score / sg(mean|score|) + bc_weight * mean_i(w_i * mean((y_hat_i - sg(y_i))^2))

y is the dataset latent z (actor_output "latent") or the dataset action chunk
(actor_output "action"); the BC term's scale therefore depends on the space.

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


def dataset_advantage_weights(data_score, baseline, beta, max_weight):
    """Mean-one BC weights from detached dataset scores and value predictions."""
    scale = jnp.abs(data_score).mean() + 1e-6
    advantage = jax.lax.stop_gradient((data_score - baseline) / scale)
    cap = jnp.log(max_weight)
    logits = jnp.minimum(beta * advantage, cap)
    weights = logits.size * jax.nn.softmax(logits)
    return weights, advantage, (logits >= cap).mean()


def expectile_loss(prediction, target, expectile):
    residual = jax.lax.stop_gradient(target) - prediction
    weight = jnp.where(residual > 0, expectile, 1 - expectile)
    return (weight * jnp.square(residual)).mean()


def actor_loss(score, prediction, target, bc_weight, weights=None):
    """Compare [B, H, D] predictions and targets. A None score disables Q."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("BC prediction and target must share a [B, H, D] shape")
    q_loss = jnp.zeros((), dtype=prediction.dtype)
    if score is not None:
        scale = jax.lax.stop_gradient(jnp.abs(score).mean() + 1e-6)
        q_loss = -score.mean() / scale
    per_sample = jnp.square(prediction - jax.lax.stop_gradient(target)).mean((1, 2))
    if weights is not None:
        per_sample = jax.lax.stop_gradient(weights) * per_sample
    bc = per_sample.mean()
    return q_loss + bc_weight * bc, (q_loss, bc)
