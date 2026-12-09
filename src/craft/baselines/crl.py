"""JaxGCRL CRL baseline on the shared online schedule and lifecycle.

The networks, losses, replay buffer, `flatten_batch`, `Transition`,
`TrainingState` and `CRL` hyperparameter class are the vendored upstream
objects (`craft.vendor.jaxgcrl`). Upstream `CRL.train_fn` defines its
collection and update steps as closures, drives them by `num_evals` epochs
and cannot resume. `CRLTrainer` restates those closures line for line
(`actor_step`, `get_experience`, `update_networks`, `training_step`, each
marked `upstream`) so CRL runs on the same schedule, evaluator and
checkpoints as online CRAFT. A test checks that prefill and training steps
reproduce upstream `train_fn` parameters for the same keys.

Additions that do not change the algorithm: collection metrics read from
the env states, a finiteness check before the host commits an iteration,
and the rollout's update metrics averaged per iteration (upstream: per epoch).

The explicit binary_nce_corrected ablation replaces only update_critic's
objective with CRAFT's sum-pairs/mean-anchors binary NCE, without an LSE
penalty. Other selectors continue to use the unmodified upstream update.

Action chunks (`crl.chunk_length` H > 1, an extension; H = 1 is upstream):
the upstream actor outputs a tanh-Gaussian over the whole H-action chunk
(`action_size` = H * A) and the upstream critic encodes (s_t, a_t..a_{t+H-1}).
The losses, the goal sampling and the target entropy per action dimension are
upstream's. Collection samples a chunk and executes its first action, and
evaluation executes the first action of tanh(mean); both replan every step.
Critic/actor anchors are the window rows whose executed chunk stays in one
trajectory and in the window (`window_chunks`); the few others are replaced
by repeats of valid anchors, so every rollout keeps upstream's update count.
"""

from dataclasses import dataclass
from functools import partial
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training.train_state import TrainState

from craft.agents.craft import all_finite
from craft.envs.jaxgcrl import wrap_training
from craft.losses.contrastive import contrastive_loss
from craft.trainers.online import ScheduledTrainer
from craft.vendor.jaxgcrl.agents.crl.crl import (
    CRL,
    TrainingState,
    Transition,
    flatten_batch,
)
from craft.vendor.jaxgcrl.agents.crl.losses import (
    apply_logit_scale,
    pairwise_energy_fn,
    update_actor_and_alpha,
    update_critic,
)
from craft.vendor.jaxgcrl.agents.crl.networks import Actor, Encoder
from craft.vendor.jaxgcrl.utils.replay_buffer import TrajectoryUniformSamplingQueue

# Upstream CRL fields set from the CRAFT config (all others keep upstream defaults).
CRL_FIELDS = (
    "policy_lr",
    "critic_lr",
    "alpha_lr",
    "logsumexp_penalty_coeff",
    "h_dim",
    "n_hidden",
    "skip_connections",
    "use_relu",
    "repr_dim",
    "use_ln",
    "contrastive_loss_fn",
    "energy_fn",
)


def update_critic_binary_nce(config, networks, transitions, training_state, key):
    """Upstream critic update with only its objective replaced by CRAFT's NCE.

    No new critic parameters, bias, normalization, clipping or optimizer.
    The upstream binary_nce selector is kept intact for saved-run provenance.
    """

    def objective(params):
        state = transitions.observation[:, : config["state_size"]]
        goal = transitions.observation[:, config["state_size"] :]
        sa_repr = networks["sa_encoder"].apply(
            params["sa_encoder"], jnp.concatenate([state, transitions.action], axis=-1)
        )
        g_repr = networks["g_encoder"].apply(params["g_encoder"], goal)
        logits = apply_logit_scale(
            config, params, pairwise_energy_fn(config["energy_fn"], sa_repr, g_repr)
        )
        return contrastive_loss(logits), logits

    (loss, logits), grad = jax.value_and_grad(objective, has_aux=True)(
        training_state.critic_state.params
    )
    training_state = training_state.replace(
        critic_state=training_state.critic_state.apply_gradients(grads=grad)
    )
    n = logits.shape[0]
    eye = jnp.eye(n)
    return training_state, {
        "critic_loss": loss,
        "contrastive_loss": loss,
        "logsumexp_penalty": jnp.zeros((), logits.dtype),
        "critic_grad_norm": optax.global_norm(grad),
        "categorical_accuracy": (jnp.argmax(logits, axis=1) == jnp.arange(n)).mean(),
        "logits_pos": jnp.diag(logits).mean(),
        "logits_neg": jnp.sum(logits * (1 - eye)) / (n * (n - 1)),
        "logsumexp": jax.nn.logsumexp(logits + 1e-6, axis=1).mean(),
    }


def updates_per_rollout(config):
    """Upstream training_step: num_envs * (episode_length - 1) / batch_size."""
    env = config["env"]
    return (
        env["num_envs"] * (env["episode_length"] - 1) // config["replay"]["batch_size"]
    )


class CRLNetworks:
    """Upstream `CRL` hyperparameters and the networks `train_fn` builds."""

    def __init__(self, config, spec):
        replay = config["replay"]
        self.crl = CRL(
            **{key: config["crl"][key] for key in CRL_FIELDS},
            batch_size=replay["batch_size"],
            discounting=replay["discount"],
            max_replay_size=replay["capacity"],
            min_replay_size=replay["prefill_steps"],
            unroll_length=config["collection"]["unroll_length"],
        )
        self.spec = spec
        self.state_size, self.action_size = spec.state_dim, spec.action_dim
        self.goal_size = spec.goal_dim
        self.obs_size = self.state_size + self.goal_size
        # Actor output and critic action input: the flattened action chunk.
        self.chunk_length = config["crl"]["chunk_length"]
        self.chunk_size = self.chunk_length * self.action_size
        # upstream -0.5 * action_size: -0.5 nats per actor output dimension.
        self.target_entropy = -0.5 * self.chunk_size
        crl = self.crl
        # upstream train_fn: "Network setup"
        self.actor = Actor(
            action_size=self.chunk_size,
            network_width=crl.h_dim,
            network_depth=crl.n_hidden,
            skip_connections=crl.skip_connections,
            use_relu=crl.use_relu,
        )
        self.sa_encoder, self.g_encoder = (
            Encoder(
                repr_dim=crl.repr_dim,
                network_width=crl.h_dim,
                network_depth=crl.n_hidden,
                skip_connections=crl.skip_connections,
                use_relu=crl.use_relu,
                use_ln=crl.use_ln,
            )
            for _ in range(2)
        )

    def init(self, actor_key, sa_key, g_key):
        """upstream train_fn: actor/critic/alpha TrainStates and TrainingState."""
        crl = self.crl
        actor_state = TrainState.create(
            apply_fn=self.actor.apply,
            params=self.actor.init(actor_key, np.ones([1, self.obs_size])),
            tx=optax.adam(learning_rate=crl.policy_lr),
        )
        sa_encoder_params = self.sa_encoder.init(
            sa_key, np.ones([1, self.state_size + self.chunk_size])
        )
        g_encoder_params = self.g_encoder.init(g_key, np.ones([1, self.goal_size]))
        critic_params = {"sa_encoder": sa_encoder_params, "g_encoder": g_encoder_params}
        if crl.energy_fn == "cosine":
            critic_params["log_logit_scale"] = jnp.log(
                jnp.asarray(1 / 0.07, dtype=jnp.float32)
            )
        critic_state = TrainState.create(
            apply_fn=None,
            params=critic_params,
            tx=optax.adam(learning_rate=crl.critic_lr),
        )
        alpha_state = TrainState.create(
            apply_fn=None,
            params={"log_alpha": jnp.asarray(0.0, dtype=jnp.float32)},
            tx=optax.adam(learning_rate=crl.alpha_lr),
        )
        return TrainingState(
            env_steps=jnp.zeros(()),
            gradient_steps=jnp.zeros(()),
            actor_state=actor_state,
            critic_state=critic_state,
            alpha_state=alpha_state,
        )

    def init_from_key(self, key):
        """`init` with array leaves (TrainState.step starts as a Python int),
        so checkpoints restore into an identical structure."""
        return jax.tree.map(jnp.asarray, self.init(*jax.random.split(key, 3)))


@dataclass(frozen=True)
class CRLPlan:
    """Upstream `deterministic_actor_step`: tanh(mean), as an [E, H, A] chunk."""

    actor: Actor
    chunk_length: int
    action_size: int

    @classmethod
    def of(cls, networks):
        return cls(networks.actor, networks.chunk_length, networks.action_size)

    def __call__(self, params, observations):
        means, _ = self.actor.apply(params, observations)
        return nn.tanh(means).reshape(-1, self.chunk_length, self.action_size)


def window_chunks(actions, traj_id, chunk_length):
    """Executed chunks of one sampled window, aligned with `flatten_batch` rows.

    actions [L, A] and traj_id [L] are one env's window. Returns chunks
    [L-1, H*A] (a_t..a_{t+H-1} for anchors t < L-1) and valid [L-1]: the chunk
    lies in the window and in t's trajectory, so t also has a later state of
    its trajectory as a goal when H > 1. With H = 1 this is `action[:-1]`, all
    valid.
    """
    length = actions.shape[0]
    anchors = jnp.arange(length - 1)
    last = anchors + chunk_length - 1
    index = jnp.minimum(anchors[:, None] + jnp.arange(chunk_length), length - 1)
    chunks = actions[index].reshape(length - 1, -1)
    valid = (last < length) & (
        traj_id[jnp.minimum(last, length - 1)] == traj_id[anchors]
    )
    return chunks, valid


def valid_first(valid):
    """Slot -> row: every valid row once (in the given order), then repeats.

    Invalid rows are never selected; with all rows valid this is the identity.
    """
    order = jnp.argsort(~valid, stable=True)
    count = jnp.sum(valid)
    return order[jnp.arange(valid.shape[0]) % jnp.maximum(count, 1)], count


@struct.dataclass
class CRLTrainerState:
    training: Any  # upstream TrainingState: networks, optimizers, counters
    env_state: Any  # brax State of the wrapped training envs
    buffer: Any  # upstream ReplayBufferState (owns its sampling key)
    key: jax.Array  # raw key chain, one split per iteration
    iteration: jax.Array  # () int32 completed iterations
    env_steps: jax.Array  # () int32 environment steps so far


class CRLTrainer(ScheduledTrainer):
    def __init__(self, networks, env, config, *, keys):
        """`keys`: raw {"environment", "parameters", "replay", "collection"}."""
        from craft.config import online_schedule

        self.networks, self.crl = networks, networks.crl
        self.env = wrap_training(env, config["env"]["episode_length"])
        self.num_envs = config["env"]["num_envs"]
        self.episode_length = config["env"]["episode_length"]
        self.goal_indices = self.env.goal_indices
        self.schedule = online_schedule(config)
        self.env_steps_per_actor_step = self.num_envs * self.crl.unroll_length
        dummy_transition = Transition(
            observation=jnp.zeros((networks.obs_size,)),
            action=jnp.zeros((networks.action_size,)),
            reward=0.0,
            discount=0.0,
            extras={"state_extras": {"truncation": 0.0, "traj_id": 0.0}},
        )
        self.replay_buffer = TrajectoryUniformSamplingQueue(
            max_replay_size=self.crl.max_replay_size,
            dummy_data_sample=dummy_transition,
            sample_batch_size=self.crl.batch_size,
            num_envs=self.num_envs,
            episode_length=self.episode_length,
        )
        self.state = CRLTrainerState(
            training=networks.init_from_key(keys["parameters"]),
            env_state=jax.jit(self.env.reset)(
                jax.random.split(keys["environment"], self.num_envs)
            ),
            buffer=jax.jit(self.replay_buffer.init)(keys["replay"]),
            key=keys["collection"],
            iteration=jnp.zeros((), jnp.int32),
            env_steps=jnp.zeros((), jnp.int32),
        )

    # Upstream closures ------------------------------------------------------------

    def actor_step(self, actor_state, env, env_state, key, extra_fields):
        """upstream `actor_step`: stochastic tanh-Gaussian action. With chunks,
        a sampled chunk's first action (replanned every step)."""
        means, log_stds = self.networks.actor.apply(actor_state.params, env_state.obs)
        stds = jnp.exp(log_stds)
        actions = nn.tanh(
            means + stds * jax.random.normal(key, shape=means.shape, dtype=means.dtype)
        )
        actions = actions[:, : self.networks.action_size]
        nstate = env.step(env_state, actions)
        state_extras = {x: nstate.info[x] for x in extra_fields}
        return nstate, Transition(
            observation=env_state.obs,
            action=actions,
            reward=nstate.reward,
            discount=1 - nstate.done,
            extras={"state_extras": state_extras},
        )

    def get_experience(self, actor_state, env_state, buffer_state, key):
        """upstream `get_experience`; also returns the data and env metrics."""

        def f(carry, unused_t):
            env_state, current_key = carry
            current_key, next_key = jax.random.split(current_key)
            env_state, transition = self.actor_step(
                actor_state,
                self.env,
                env_state,
                current_key,
                extra_fields=("truncation", "traj_id"),
            )
            seen = (env_state.metrics["dist"], env_state.metrics["success"])
            return (env_state, next_key), (transition, seen)

        (env_state, _), (data, seen) = jax.lax.scan(
            f, (env_state, key), (), length=self.crl.unroll_length
        )
        buffer_state = self.replay_buffer.insert(buffer_state, data)
        return env_state, buffer_state, (data, seen)

    def prefill_step(self, training_state, env_state, buffer_state, key):
        """upstream `prefill_replay_buffer` scan body (one actor step)."""
        env_state, buffer_state, collected = self.get_experience(
            training_state.actor_state, env_state, buffer_state, key
        )
        training_state = training_state.replace(
            env_steps=training_state.env_steps + self.env_steps_per_actor_step
        )
        return (training_state, env_state, buffer_state), collected

    def update_networks(self, carry, transitions):
        """upstream `update_networks`.

        Upstream's context also merges the RunConfig fields; the losses read
        none of them.
        """
        training_state, key = carry
        key, critic_key, actor_key = jax.random.split(key, 3)
        n = self.networks
        context = dict(
            **vars(self.crl),
            state_size=n.state_size,
            action_size=n.chunk_size,
            goal_size=n.goal_size,
            obs_size=n.obs_size,
            goal_indices=self.goal_indices,
            target_entropy=n.target_entropy,
        )
        networks = {
            "actor": n.actor,
            "sa_encoder": n.sa_encoder,
            "g_encoder": n.g_encoder,
        }
        training_state, actor_metrics = update_actor_and_alpha(
            context, networks, transitions, training_state, actor_key
        )
        critic_update = (
            update_critic_binary_nce
            if self.crl.contrastive_loss_fn == "binary_nce_corrected"
            else update_critic
        )
        training_state, critic_metrics = critic_update(
            context, networks, transitions, training_state, critic_key
        )
        training_state = training_state.replace(
            gradient_steps=training_state.gradient_steps + 1
        )
        metrics = {}
        metrics.update(actor_metrics)
        metrics.update(critic_metrics)
        return (training_state, key), metrics

    def training_step(self, training_state, env_state, buffer_state, key):
        """upstream `training_step`: collect, insert, then one pass over the
        sampled windows' transitions in shuffled batches. Chunks: transitions
        carry the executed chunk; invalid anchors are replaced (`valid_first`)."""
        crl = self.crl
        experience_key1, experience_key2, sampling_key, training_key = jax.random.split(
            key, 4
        )
        env_state, buffer_state, collected = self.get_experience(
            training_state.actor_state, env_state, buffer_state, experience_key1
        )
        training_state = training_state.replace(
            env_steps=training_state.env_steps + self.env_steps_per_actor_step
        )
        buffer_state, transitions = self.replay_buffer.sample(buffer_state)
        chunks, valid = jax.vmap(window_chunks, in_axes=(0, 0, None))(
            transitions.action,
            transitions.extras["state_extras"]["traj_id"],
            self.networks.chunk_length,
        )
        batch_keys = jax.random.split(sampling_key, transitions.observation.shape[0])
        transitions = jax.vmap(flatten_batch, in_axes=(None, 0, 0))(
            (crl.discounting, self.networks.state_size, tuple(self.goal_indices)),
            transitions,
            batch_keys,
        )
        transitions = transitions._replace(action=chunks)
        transitions, valid = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1,) + x.shape[2:], order="F"),
            (transitions, valid),
        )
        permutation = jax.random.permutation(
            experience_key2, len(transitions.observation)
        )
        transitions, valid = jax.tree_util.tree_map(
            lambda x: x[permutation], (transitions, valid)
        )
        rows, valid_count = valid_first(valid)
        transitions = jax.tree_util.tree_map(lambda x: x[rows], transitions)
        transitions = jax.tree_util.tree_map(
            lambda x: jnp.reshape(x, (-1, crl.batch_size) + x.shape[1:]),
            transitions,
        )
        (training_state, _), metrics = jax.lax.scan(
            self.update_networks, (training_state, training_key), transitions
        )
        metrics["chunk_valid_fraction"] = valid_count / valid.shape[0]
        return (training_state, env_state, buffer_state), metrics, collected

    # Schedule ---------------------------------------------------------------------

    @partial(jax.jit, static_argnums=(0, 2))
    def _iteration(self, state, train):
        step_key, key = jax.random.split(state.key)
        args = (state.training, state.env_state, state.buffer, step_key)
        metrics = {}
        valid = True
        if train:
            (training, env_state, buffer), update_metrics, collected = (
                self.training_step(*args)
            )
            valid_fraction = update_metrics.pop("chunk_valid_fraction")
            valid = valid_fraction > 0
            if self.networks.chunk_length > 1:
                metrics["crl/chunk_valid_fraction_train"] = valid_fraction
            metrics.update(
                {f"crl/{k}_train": jnp.mean(v) for k, v in update_metrics.items()}
            )
        else:
            (training, env_state, buffer), collected = self.prefill_step(*args)
        data, (dist, success) = collected
        finite = valid & all_finite((training, metrics, data.observation, data.action))
        metrics.update(
            {
                "collection/dist_mean": dist.mean(),
                "collection/success": success.mean(),
                "collection/action_abs_mean": jnp.abs(data.action).mean(),
                "progress/replay_rows": self.replay_buffer.size(buffer),
            }
        )
        state = state.replace(
            training=training,
            env_state=env_state,
            buffer=buffer,
            key=key,
            iteration=state.iteration + 1,
            env_steps=state.env_steps + self.schedule["steps_per_iteration"],
        )
        return state, metrics, finite

    def _advance(self, train):
        state, metrics, finite = self._iteration(self.state, train)

        def commit():
            self.state = state

        return commit, metrics, finite

    def updates(self):
        return int(self.state.training.gradient_steps)

    def after_prefill(self):
        if int(self.state.buffer.insert_position) < self.episode_length:
            raise ValueError(
                "CRL prefill must store at least one episode_length window"
            )
