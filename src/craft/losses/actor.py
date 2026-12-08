"""Flow Q-learning objectives (Park et al. 2025, official `agents/fql.py`).

flow:  mean |v(s, g, x_t, t) - (y - x_0)|^2,  x_t = (1 - t) x_0 + t y,
       x_0 ~ N(0, I), t ~ U[0, 1] per sample
actor: -score / sg(mean|score|) + distill_weight * mean |y_hat - sg(teacher)|^2

y is the dataset latent z (actor_output "latent") or the dataset action chunk
(actor_output "action"); every mean runs over batch, chunk and feature axes.
The score normalization is FQL's `normalize_q_loss` (always on in the
goal-conditioned GCFQL) and the reference CRL+AC actor's.
"""

import jax
import jax.numpy as jnp


def _require_chunks(*arrays):
    if any(x.ndim != 3 or x.shape != arrays[0].shape for x in arrays):
        raise ValueError("Flow/actor tensors must share a [B, H, D] shape")


def flow_matching_loss(velocity_fn, target, key):
    """Conditional flow-matching loss on the linear path from noise to target."""
    noise_key, time_key = jax.random.split(key)
    target = jax.lax.stop_gradient(target)
    x0 = jax.random.normal(noise_key, target.shape, target.dtype)
    t = jax.random.uniform(time_key, (target.shape[0], 1), target.dtype)
    x_t = (1 - t[:, :, None]) * x0 + t[:, :, None] * target
    prediction = velocity_fn(x_t, t)
    _require_chunks(prediction, target)
    return jnp.square(prediction - (target - x0)).mean()


def actor_loss(score, distilled, teacher, distill_weight):
    """Normalized guidance plus distillation to the detached flow teacher."""
    _require_chunks(distilled, teacher)
    scale = jax.lax.stop_gradient(jnp.abs(score).mean() + 1e-6)
    q_loss = -score.mean() / scale
    distill = jnp.square(distilled - jax.lax.stop_gradient(teacher)).mean()
    return q_loss + distill_weight * distill, (q_loss, distill)
