"""Flow Q-learning policy networks on chunk-shaped outputs [B, H, D].

D is the representation latent size (`agent.actor_output: latent`, executed
through the decoder) or the action size (`action`, executed directly).
Both networks follow FQL's `ActorVectorField`: one MLP over the concatenated
inputs (s, g[, condition], flatten(x)[, t]); the BC flow reads the time t,
the one-step actor reads only noise.
"""

import jax.numpy as jnp
from flax import nnx

from craft.models.mlp import MLP
from craft.models.representation import normalize_latent

ACTOR_INPUTS = ("goal_embedding", "state_embedding")


def actor_condition_dim(config):
    sizes = {
        "goal_embedding": config["embedding_dim"],
        "state_embedding": config["state_encoder_width"],
    }
    return sum(sizes[name] for name in config["actor_inputs"])


def output_width(config, action_dim):
    return config["latent_dim"] if config["actor_output"] == "latent" else action_dim


def project(output_space, x):
    """Executable output: LayerNorm sphere for latents, [-1, 1] box for actions.

    FQL clips flow and actor actions; latents use the encoder's own
    parameter-free LayerNorm, so projected outputs lie on the encoder's set.
    """
    return normalize_latent(x) if output_space == "latent" else jnp.clip(x, -1, 1)


class ChunkVectorField(nnx.Module):
    """(s, g, x[, t][, condition]) -> chunk-shaped vector, unprojected.

    `time=True`: the BC flow's velocity v(s, g, x_t, t), t in [0, 1].
    `time=False`: the one-step actor mu(s, g, eps).
    `condition` holds the detached representation features named by
    `actor_inputs`; neither network updates the representation.
    """

    def __init__(self, observation_dim, action_dim, config, *, time, rngs):
        self.output_space = config["actor_output"]
        self.shape = (config["chunk_length"], output_width(config, action_dim))
        self.time = time
        size = self.shape[0] * self.shape[1]
        self.network = MLP(
            2 * observation_dim + actor_condition_dim(config) + size + int(time),
            (config["actor_width"],) * config["actor_depth"],
            size,
            layer_norm=True,
            rngs=rngs,
        )

    def __call__(self, states, goals, x, times=None, condition=None):
        if (times is None) == self.time:
            raise ValueError("Pass times exactly to the time-conditioned flow")
        if x.shape[1:] != self.shape:
            raise ValueError(f"Expected input of shape [B, {self.shape}]")
        parts = [states, goals, x.reshape(x.shape[0], -1)]
        if times is not None:
            parts.append(times)
        if condition is not None:
            parts.append(condition)
        out = self.network(jnp.concatenate(parts, -1))
        return out.reshape(states.shape[0], *self.shape)
