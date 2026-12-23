"""CVAE on the CRL latent: Gaussian posterior head, conditional prior, actor.

posterior q(z | s, A): the CRL token backbone with a Gaussian head per action
  token; the critic head reads its mean, so phi never depends on the goal.
prior p(z | s, g) and actor pi(z | s, g): GaussianPolicy, the same
  architecture (the actor may start from the prior's weights).
decoder D(s, z): the CRAFT ChunkDecoder.
"""

import jax
import jax.numpy as jnp
from flax import nnx

from craft.models.mlp import MLP
from craft.models.representation import ExtraCritic, Representation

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


def visible_goal(goals, start):
    """Goals with the entries before `start` zeroed."""
    return goals.at[..., :start].set(0) if start else goals


class ExtraGoalCritic(ExtraCritic):
    """An ensemble member that reads the same goal entries as the first critic."""

    def __init__(self, observation_dim, config, *, rngs, batch_size):
        super().__init__(observation_dim, config, rngs=rngs, batch_size=batch_size)
        self.goal_start = config["goal_start"]

    def goal(self, goals):
        return super().goal(visible_goal(goals, self.goal_start))


class GaussianRepresentation(Representation):
    """CRAFT representation whose latent is the posterior mean (no LayerNorm).

    `latent(s, A)` (the critic's input and the re-encoding used by guidance)
    is mu_q; the KL to the prior, not a normalization, fixes its support.
    """

    def __init__(self, observation_dim, action_dim, config, *, rngs, batch_size):
        super().__init__(
            observation_dim, action_dim, config, rngs=rngs, batch_size=batch_size
        )
        self.goal_start = config["goal_start"]
        # Small init: log_std starts near 0 (std 1) for every token.
        self.log_std_projection = nnx.Linear(
            config["action_encoder_width"],
            config["latent_dim"],
            kernel_init=nnx.initializers.normal(0.01),
            rngs=rngs,
        )
        # Absent for a single critic, so its parameter tree is unchanged.
        self.critics = nnx.List(
            [
                ExtraGoalCritic(
                    observation_dim, config, rngs=rngs, batch_size=batch_size
                )
                for _ in range(config["critic_ensemble"] - 1)
            ]
        )

    def goal(self, goals):
        return super().goal(visible_goal(goals, self.goal_start))

    def critic_logits(self, states, z, goals):
        """Pairwise [B,B] logits of every ensemble member."""
        return [
            c.logits(c.embed(z, c.state_features(states)), c.goal(goals), pairwise=True)
            for c in (self, *self.critics)
        ]

    def paired_logits(self, states, z, goals):
        """Logits of matching rows, one row per ensemble member -> [E,B]."""
        return jnp.stack(
            [
                c.logits(c.embed(z, c.state_features(states)), c.goal(goals))
                for c in (self, *self.critics)
            ]
        )

    def score(self, states, z, goals):
        """Guidance score: the minimum over the ensemble (reference CRL+AC)."""
        scores = [super().score(states, z, goals)]
        scores += [c.score(states, z, goals) for c in self.critics]
        return jnp.stack(scores).min(0)

    def posterior(self, states, actions):
        tokens = self.backbone(states, actions)[:, 1:]
        return (
            self.latent_projection(tokens),
            bounded_log_std(self.log_std_projection(tokens)),
        )

    def latent(self, states, actions):
        return self.posterior(states, actions)[0]


class GaussianPolicy(nnx.Module):
    """(s, g[, condition]) -> diagonal Gaussian over latent or pre-tanh action chunks."""

    def __init__(
        self,
        observation_dim,
        condition_dim,
        action_dim,
        config,
        *,
        rngs,
        output_space=None,
    ):
        self.output_space = (
            config["actor_output"] if output_space is None else output_space
        )
        if self.output_space not in ("latent", "action"):
            raise ValueError("GaussianPolicy output_space must be latent or action")
        dim = action_dim if self.output_space == "action" else config["latent_dim"]
        self.shape = (config["chunk_length"], dim)
        self.goal_start = config["goal_start"]
        width = (
            config["policy_width"]
            if self.output_space != "action" or config.get("action_policy_width") is None
            else config["action_policy_width"]
        )
        depth = (
            config["policy_depth"]
            if self.output_space != "action" or config.get("action_policy_depth") is None
            else config["action_policy_depth"]
        )
        self.network = MLP(
            2 * observation_dim + condition_dim,
            (width,) * depth,
            2 * self.shape[0] * self.shape[1],
            layer_norm=True,
            # Starts near N(0, I): a random log_std head would put some
            # dimensions at std ~e^-5 and inflate every KL by ~e^10.
            output_kernel_init=nnx.initializers.normal(0.01),
            rngs=rngs,
        )

    def execute(self, rep, states, output):
        if self.output_space == "action":
            return jnp.tanh(output)
        return rep.decode(states, output)

    def __call__(self, states, goals, condition=None):
        goals = visible_goal(goals, self.goal_start)
        parts = [states, goals] + ([] if condition is None else [condition])
        out = self.network(jnp.concatenate(parts, -1))
        mean, raw = jnp.split(out.reshape(states.shape[0], *self.shape, 2), 2, -1)
        return mean[..., 0], bounded_log_std(raw[..., 0])
