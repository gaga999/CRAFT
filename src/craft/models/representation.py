"""CRL representation whose action latent is also the decoder/actor space.

(s, A) -> token backbone -> per-action latent z [B,H,Z] (parameter-free LayerNorm)
s -> state encoder e_s;  phi = head([flatten(z); e_s]);  psi = goal_encoder(g)
similarity "cosine": logit = t * unit(phi).unit(psi) + b, t = min(exp(log_scale), max_scale)
similarity "dot":    logit = phi.psi / sqrt(D) + b (confidence lives in the norms)
decoder(s, z) -> A.
The actor (ChunkActor) outputs a latent for the decoder or the chunk itself.

StateActionRepresentation (agent.action_representation "none") drops the
action representation: phi = encoder([s; flatten(A)]) as in CRL's sa_encoder,
with the same goal encoder, similarity, temperature and bias.
"""

import math

import jax.numpy as jnp
from flax import nnx

from craft.models.mlp import MLP
from craft.models.tokens import TokenBackbone, TokenMixer


def unit(x):
    return x / jnp.sqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-8)


def normalize_latent(x):
    """Parameter-free LayerNorm per action token: mean 0, RMS 1 over Z.

    Shared by encoder and actor, so generated latents lie on the encoder's
    output set (a (Z-2)-sphere of radius sqrt(Z) per token).
    """
    x = x - x.mean(-1, keepdims=True)
    return x / jnp.sqrt(jnp.square(x).mean(-1, keepdims=True) + 1e-6)


class ChunkDecoder(nnx.Module):
    """(s, z) -> bounded chunk. State enters as a token AND as an additive skip."""

    def __init__(self, observation_dim, action_dim, config, *, rngs):
        w, h = config["decoder_width"], config["chunk_length"]
        self.state_token = nnx.Linear(observation_dim, w, rngs=rngs)
        self.state_skip = nnx.Linear(observation_dim, w, rngs=rngs)
        self.latent_projection = nnx.Linear(config["latent_dim"], w, rngs=rngs)
        self.position = nnx.Param(
            nnx.initializers.normal(0.02)(rngs.params(), (1, h + 1, w))
        )
        self.mixer = TokenMixer(
            h + 1, w, config["decoder_depth"], config["exchange_every"], rngs=rngs
        )
        self.output = nnx.Linear(
            w, action_dim, kernel_init=nnx.initializers.normal(0.01), rngs=rngs
        )

    def __call__(self, states, z):
        actions = self.latent_projection(z) + self.state_skip(states)[:, None]
        x = jnp.concatenate([self.state_token(states)[:, None], actions], 1)
        return jnp.tanh(self.output(self.mixer(x + self.position[...])[:, 1:]))


class ContrastiveCritic(nnx.Module):
    """Critic logit shared by both representations; subclasses set goal_encoder."""

    def _init_logit(self, config, batch_size):
        self.similarity = config["similarity"]
        if self.similarity == "cosine":
            self.log_scale = nnx.Param(jnp.log(jnp.array(10.0, jnp.float32)))
            # Upper bound on the temperature; above it log_scale gets no gradient.
            self.max_log_scale = math.log(config["max_scale"])
        else:
            # Reference CRL scaling: the norms carry confidence; no temperature.
            self.dot_scale = 1 / math.sqrt(config["embedding_dim"])
        # Optimal binary-NCE logit offset for 1 positive : B-1 negatives.
        self.bias = nnx.Param(-jnp.log(jnp.array(batch_size - 1.0, jnp.float32)))

    def _embedding(self, raw):
        return unit(raw) if self.similarity == "cosine" else raw

    def goal(self, goals):
        return self._embedding(self.goal_encoder(goals))

    def temperature(self):
        if self.similarity == "cosine":
            return jnp.exp(jnp.minimum(self.log_scale[...], self.max_log_scale))
        return self.dot_scale

    def logits(self, phi, psi, *, pairwise=False):
        similarity = (
            jnp.einsum("id,jd->ij", phi, psi) if pairwise else jnp.sum(phi * psi, -1)
        )
        return self.temperature() * similarity + self.bias[...]


class Representation(ContrastiveCritic):
    """`goal_dim` defaults to `observation_dim` (OGBench goals are observations)."""

    def __init__(
        self, observation_dim, action_dim, config, *, rngs, batch_size, goal_dim=None
    ):
        h, z, d = (config[k] for k in ("chunk_length", "latent_dim", "embedding_dim"))
        goal_dim = observation_dim if goal_dim is None else goal_dim
        w = config["action_encoder_width"]
        self.backbone = TokenBackbone(
            observation_dim,
            action_dim,
            h,
            width=w,
            depth=config["action_encoder_depth"],
            exchange_every=config["exchange_every"],
            rngs=rngs,
        )
        self.latent_projection = nnx.Linear(w, z, rngs=rngs)
        sw = config["state_encoder_width"]
        self.state_encoder = MLP(
            observation_dim,
            (sw,) * config["state_encoder_depth"],
            sw,
            layer_norm=True,
            rngs=rngs,
        )
        # Nonlinear fuse over [flatten(z); e_s].
        self.head = MLP(
            h * z + sw, (config["head_width"],) * config["head_depth"], d, rngs=rngs
        )
        self.goal_encoder = MLP(
            goal_dim,
            (config["goal_encoder_width"],) * config["goal_encoder_depth"],
            d,
            layer_norm=True,
            rngs=rngs,
        )
        self.decoder = ChunkDecoder(observation_dim, action_dim, config, rngs=rngs)
        self._init_logit(config, batch_size)

    def latent(self, states, actions):
        tokens = self.backbone(states, actions)[:, 1:]
        return normalize_latent(self.latent_projection(tokens))

    def critic_actions(self, states, actions):
        """The critic's action input for an executed chunk: its latent."""
        return self.latent(states, actions)

    def state_features(self, states):
        return self.state_encoder(states)

    def head_output(self, z, state_features):
        """Unnormalized phi (its norm is a diagnostic in both similarity modes)."""
        return self.head(
            jnp.concatenate([z.reshape(z.shape[0], -1), state_features], -1)
        )

    def embed(self, z, state_features):
        return self._embedding(self.head_output(z, state_features))

    def phi(self, states, actions):
        return self.embed(self.latent(states, actions), self.state_features(states))

    def score(self, states, z, goals):
        """Actor objective: the critic logit of latent z under the TRUE state.

        The bias is a constant (no gradient) and is omitted so that score
        normalization reflects similarity, not the batch-size offset.
        """
        phi = self.embed(z, self.state_features(states))
        return self.temperature() * jnp.sum(phi * self.goal(goals), -1)

    def decode(self, states, z):
        return self.decoder(states, z)


class StateActionRepresentation(ContrastiveCritic):
    """Critic on the raw pair: phi = encoder([s; a_1..a_H]), psi = goal_encoder(g).

    CRL's sa_encoder design: one MLP over the concatenated state and chunk,
    symmetric to the goal encoder. There is no action encoder, latent or
    decoder; the critic's action input is the chunk itself.
    """

    def __init__(
        self, observation_dim, action_dim, config, *, rngs, batch_size, goal_dim=None
    ):
        goal_dim = observation_dim if goal_dim is None else goal_dim
        self.chunk_shape = (config["chunk_length"], action_dim)
        self.state_action_encoder = MLP(
            observation_dim + config["chunk_length"] * action_dim,
            (config["state_action_encoder_width"],)
            * config["state_action_encoder_depth"],
            config["embedding_dim"],
            layer_norm=True,
            rngs=rngs,
        )
        self.goal_encoder = MLP(
            goal_dim,
            (config["goal_encoder_width"],) * config["goal_encoder_depth"],
            config["embedding_dim"],
            layer_norm=True,
            rngs=rngs,
        )
        self._init_logit(config, batch_size)

    def critic_actions(self, states, actions):
        """The critic's action input for an executed chunk: the chunk itself."""
        if states.ndim != 2 or actions.shape != (states.shape[0], *self.chunk_shape):
            raise ValueError(
                "Expected states [B,O] and configured action chunks [B,H,A]"
            )
        return actions

    def phi_raw(self, states, actions):
        """Unnormalized phi (its norm is a diagnostic in both similarity modes)."""
        actions = self.critic_actions(states, actions)
        return self.state_action_encoder(
            jnp.concatenate([states, actions.reshape(actions.shape[0], -1)], -1)
        )

    def phi(self, states, actions):
        return self._embedding(self.phi_raw(states, actions))

    def score(self, states, actions, goals):
        """Critic logit of (s, A, g) without the bias, as Representation.score."""
        return self.temperature() * jnp.sum(
            self.phi(states, actions) * self.goal(goals), -1
        )


ACTOR_INPUTS = ("goal_embedding", "state_embedding")


def actor_condition_dim(config):
    sizes = {
        "goal_embedding": config["embedding_dim"],
        "state_embedding": config["state_encoder_width"],
    }
    return sum(sizes[name] for name in config["actor_inputs"])


class ChunkActor(nnx.Module):
    """Deterministic (s, g[, condition]) -> one chunk-shaped output per sample.

    `output_space` (`agent.actor_output`) selects the only difference:
    "latent": z_hat [B,H,Z] on the encoder's latent set, executed via the decoder;
    "action": A_hat [B,H,A] in (-1, 1) via tanh, executed directly.
    Backbone, widths and inputs are shared; the last layer's width follows the
    output. `condition` is the detached representation features named by
    `actor_inputs`; the actor never updates the representation.
    """

    def __init__(self, observation_dim, action_dim, config, *, rngs, goal_dim=None):
        self.output_space = config["actor_output"]
        width = config["latent_dim"] if self.output_space == "latent" else action_dim
        self.shape = (config["chunk_length"], width)
        goal_dim = observation_dim if goal_dim is None else goal_dim
        self.network = MLP(
            observation_dim + goal_dim + actor_condition_dim(config),
            (config["actor_width"],) * config["actor_depth"],
            self.shape[0] * self.shape[1],
            layer_norm=True,
            rngs=rngs,
        )

    def __call__(self, states, goals, condition=None):
        parts = [states, goals] + ([] if condition is None else [condition])
        out = self.network(jnp.concatenate(parts, -1))
        out = out.reshape(states.shape[0], *self.shape)
        return normalize_latent(out) if self.output_space == "latent" else jnp.tanh(out)
