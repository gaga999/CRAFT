"""CVAE on the CRL latent: Gaussian posterior head, conditional prior, actor.

posterior q(z | s, A): the CRL token backbone with a Gaussian head per action
  token; the critic head reads its mean, so phi never depends on the goal.
prior p(z | s, g) and actor pi(z | s, g): GaussianPolicy, the same
  architecture (the actor may start from the prior's weights).
decoder D(s, z): the CRAFT ChunkDecoder.
`agent.critic_encoder: separate` splits the shared representation into a
critic-free GaussianRepresentation (posterior + decoder) and a CRLCritic with
its own encoder.
"""

import jax
import jax.numpy as jnp
from flax import nnx

from craft.models.mlp import MLP
from craft.models.representation import Representation, normalize_latent

# Same range as SPiRL's Gaussian clamp (log_sigma in [-10, 2]), applied as a
# smooth bound so the gradient never vanishes at the clamp; log_std is 0 at
# a zero raw output.
LOG_STD_MIN, LOG_STD_MAX = -10.0, 2.0
_LOG_STD_OFFSET = float(jnp.log(-LOG_STD_MIN / LOG_STD_MAX))


def bounded_log_std(raw):
    return LOG_STD_MIN + (LOG_STD_MAX - LOG_STD_MIN) * jax.nn.sigmoid(
        raw + _LOG_STD_OFFSET
    )


def sample(distribution, key):
    """Reparameterized z = mean + std * eps."""
    mean, log_std = distribution
    return mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape, mean.dtype)


class GaussianRepresentation(Representation):
    """CRAFT representation whose latent is the posterior mean (no LayerNorm).

    `latent(s, A)` (the critic's input and the re-encoding used by guidance)
    is mu_q; the KL to the prior, not a normalization, fixes its support.
    `critic=False` keeps only the posterior and the decoder.
    """

    def __init__(
        self, observation_dim, action_dim, config, *, rngs, batch_size, critic=True
    ):
        super().__init__(
            observation_dim,
            action_dim,
            config,
            rngs=rngs,
            batch_size=batch_size,
            critic=critic,
        )
        # Small init: log_std starts near 0 (std 1) for every token.
        self.log_std_projection = nnx.Linear(
            config["action_encoder_width"],
            config["latent_dim"],
            kernel_init=nnx.initializers.normal(0.01),
            rngs=rngs,
        )

    def posterior(self, states, actions):
        tokens = self.backbone(states, actions)[:, 1:]
        return (
            self.latent_projection(tokens),
            bounded_log_std(self.log_std_projection(tokens)),
        )

    def latent(self, states, actions):
        return self.posterior(states, actions)[0]


class CRLCritic(Representation):
    """Decoder-free CRL critic with its own encoder (separate-critic ablation).

    Same critic path as the shared model, backbone -> linear latent -> head,
    with a deterministic latent (no posterior noise), so only weight sharing
    differs. `critic_latent: normalized` adds CRAFT's parameter-free LayerNorm
    per action token, which bounds the latent scale.
    """

    def __init__(self, observation_dim, action_dim, config, *, rngs, batch_size):
        super().__init__(
            observation_dim,
            action_dim,
            config,
            rngs=rngs,
            batch_size=batch_size,
            decoder=False,
        )
        self.normalized = config["critic_latent"] == "normalized"

    def latent(self, states, actions):
        z = self.latent_projection(self.backbone(states, actions)[:, 1:])
        return normalize_latent(z) if self.normalized else z


class GaussianPolicy(nnx.Module):
    """(s, g[, condition]) -> diagonal Gaussian over the chunk latent [B,H,Z]."""

    def __init__(self, observation_dim, condition_dim, config, *, rngs):
        self.shape = (config["chunk_length"], config["latent_dim"])
        self.network = MLP(
            2 * observation_dim + condition_dim,
            (config["policy_width"],) * config["policy_depth"],
            2 * self.shape[0] * self.shape[1],
            layer_norm=True,
            # Starts near N(0, I): a random log_std head would put some
            # dimensions at std ~e^-5 and inflate every KL by ~e^10.
            output_kernel_init=nnx.initializers.normal(0.01),
            rngs=rngs,
        )

    def __call__(self, states, goals, condition=None):
        parts = [states, goals] + ([] if condition is None else [condition])
        out = self.network(jnp.concatenate(parts, -1))
        mean, raw = jnp.split(out.reshape(states.shape[0], *self.shape, 2), 2, -1)
        return mean[..., 0], bounded_log_std(raw[..., 0])
