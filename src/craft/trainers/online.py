"""Online schedule: collect with the current policy, insert, then update.

One iteration is JaxGCRL `crl.py:training_step`: `unroll_length` vectorized
env steps with the behaviour policy (pre-update weights), a FIFO insert, then
`updates_per_rollout` CRAFT `joint` updates, each on a fresh replay batch, in
one jitted program. The first `prefill_iterations` collect without updates
(JaxGCRL `prefill_replay_buffer`). The host commits an iteration only if every
collected observation/action and every loss, gradient and metric is finite,
and stops with an error otherwise (as offline training does).

The trainer owns the environment, replay and collection state; the agent owns
its parameters, optimizers, update step and latent-noise RNG.
"""

from functools import partial
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx, struct

from craft.agents.craft import all_finite
from craft.envs.jaxgcrl import wrap_training
from craft.policies.chunk import behavior_chunk, execute_chunks


@struct.dataclass
class TrainerState:
    env_state: Any  # brax State of the wrapped training envs
    chunk: jax.Array  # [E, H, A] current plan per env
    position: jax.Array  # [E] actions executed from the plan
    replay: Any  # ReplayState
    collection_key: jax.Array  # raw key: exploration noise / prefill actions
    replay_key: jax.Array  # raw key: replay sampling
    iteration: jax.Array  # () int32 completed iterations
    env_steps: jax.Array  # () int32 environment steps so far


class ScheduledTrainer:
    """Host loop shared by the online trainers (CRAFT and the CRL baseline).

    Subclasses set `schedule` (config.online_schedule) and `state` (with
    `iteration` and `env_steps`), and implement `_advance(train) -> (commit,
    metrics, finite)`, `updates()` and `after_prefill()`. An iteration is
    committed only if `finite`; otherwise the run stops with state unchanged.
    """

    def stop_iteration(self, max_env_steps=None):
        """Iteration this invocation stops at; --steps rounds up to whole rollouts."""
        total = self.schedule["iterations"]
        done = int(self.state.iteration)
        if not 0 <= done <= total:
            raise ValueError("Trainer iteration is outside the online schedule")
        if max_env_steps is None:
            return total
        return min(
            total, done + -(-max_env_steps // self.schedule["steps_per_iteration"])
        )

    def run(self, *, max_env_steps=None, on_iteration=None):
        """Run remaining iterations; `on_iteration(env_steps, metrics)` after commits."""
        for iteration in range(
            int(self.state.iteration), self.stop_iteration(max_env_steps)
        ):
            train = iteration >= self.schedule["prefill_iterations"]
            started = perf_counter()
            commit, metrics, finite = self._advance(train)
            if not bool(finite):
                raise FloatingPointError(
                    "Rejected online iteration with nonfinite/out-of-bound data, loss "
                    "or gradient, or no valid replay samples; state was not updated"
                )
            commit()
            if iteration + 1 == self.schedule["prefill_iterations"]:
                self.after_prefill()
            env_steps = int(self.state.env_steps)
            seconds = perf_counter() - started
            metrics = dict(metrics)
            metrics["time/iteration_seconds"] = seconds
            metrics["time/env_steps_per_second"] = (
                self.schedule["steps_per_iteration"] / seconds
            )
            metrics["progress/updates"] = self.updates()
            metrics["progress/phase_train"] = float(train)
            if on_iteration is not None:
                on_iteration(env_steps, metrics)


class OnlineTrainer(ScheduledTrainer):
    def __init__(self, agent, env, spec, replay, config, *, keys):
        """`keys`: raw keys {"environment", "collection", "replay"} (independent)."""
        from craft.config import online_schedule

        self.agent, self.spec, self.replay = agent, spec, replay
        self.env = wrap_training(env, config["env"]["episode_length"])
        self.num_envs = config["env"]["num_envs"]
        collection = config["collection"]
        self.unroll_length = collection["unroll_length"]
        self.execution_length = collection["execution_length"]
        self.exploration = collection["exploration"]
        self.exploration_std = float(collection["exploration_std"])
        self.prefill_policy = collection["prefill_policy"]
        self.batch_size = config["replay"]["batch_size"]
        self.updates_per_rollout = config["train"]["updates_per_rollout"]
        self.inputs = tuple(config["agent"]["actor_inputs"])
        self.schedule = online_schedule(config)
        self.state = self._initial_state(keys)

    def _initial_state(self, keys):
        env_state = jax.jit(self.env.reset)(
            jax.random.split(keys["environment"], self.num_envs)
        )
        h, a = self.agent.actor.shape[0], self.spec.action_dim
        return TrainerState(
            env_state=env_state,
            chunk=jnp.zeros((self.num_envs, h, a), jnp.float32),
            position=jnp.full((self.num_envs,), self.execution_length, jnp.int32),
            replay=jax.jit(self.replay.init, static_argnums=(0, 1))(
                self.spec.observation_dim, a
            ),
            collection_key=keys["collection"],
            replay_key=keys["replay"],
            iteration=jnp.zeros((), jnp.int32),
            env_steps=jnp.zeros((), jnp.int32),
        )

    # Device programs ------------------------------------------------------------

    def _rollout(self, agent, state, key, mode):
        """`unroll_length` steps; returns (state, transitions, metrics)."""
        spec = self.spec

        def step(carry, key):
            env_state, chunk, position = carry
            obs = env_state.obs
            if mode == "uniform":
                action = jax.random.uniform(
                    key, (self.num_envs, spec.action_dim), minval=-1.0, maxval=1.0
                )
            else:
                states, goals = obs[:, : spec.state_dim], obs[:, spec.state_dim :]
                action, chunk, position = execute_chunks(
                    lambda: behavior_chunk(
                        agent.representation,
                        agent.actor,
                        states,
                        goals,
                        self.inputs,
                        key,
                        self.exploration,
                        self.exploration_std,
                    ),
                    chunk,
                    position,
                    self.execution_length,
                )
            next_state = self.env.step(env_state, action)
            position = jnp.where(next_state.done > 0, self.execution_length, position)
            # JaxGCRL Transition: pre-step observation, post-step trajectory id.
            row = (obs, action, next_state.info["traj_id"])
            seen = (next_state.metrics["dist"], next_state.metrics["success"])
            return (next_state, chunk, position), (row, seen)

        carry = (state.env_state, state.chunk, state.position)
        keys = jax.random.split(key, self.unroll_length)
        (env_state, chunk, position), (rows, seen) = jax.lax.scan(step, carry, keys)
        state = state.replace(env_state=env_state, chunk=chunk, position=position)
        observations, actions, _ = rows
        valid = all_finite((observations, actions)) & jnp.all(
            jnp.abs(actions) <= 1.0001
        )
        metrics = {
            "collection/dist_mean": seen[0].mean(),
            "collection/success": seen[1].mean(),
            "collection/action_abs_mean": jnp.abs(actions).mean(),
        }
        return state, rows, metrics, valid

    @partial(jax.jit, static_argnums=(0, 1, 4))
    def _iteration(self, graphdef, agent_state, state, train):
        agent = nnx.merge(graphdef, agent_state)
        collection_key, key = jax.random.split(state.collection_key)
        mode = "policy" if train or self.prefill_policy == "policy" else "uniform"
        state, rows, metrics, finite = self._rollout(agent, state, key, mode)
        replay = self.replay.insert(state.replay, *rows)
        train_count, validation_count = self.replay.counts(replay)
        replay_key = state.replay_key
        if train:
            replay_key, key = jax.random.split(replay_key)

            def update(agent_state, key):
                agent = nnx.merge(graphdef, agent_state)
                batch = self.replay.sample(replay, key, self.batch_size)
                update_metrics, ok = agent.train_step(batch, "joint")
                return nnx.state(agent), (update_metrics, ok)

            agent_state, (update_metrics, ok) = jax.lax.scan(
                update, agent_state, jax.random.split(key, self.updates_per_rollout)
            )
            # Mean over this rollout's updates.
            metrics.update(jax.tree.map(jnp.mean, update_metrics))
            finite &= jnp.all(ok) & (train_count > 0)
        state = state.replace(
            replay=replay,
            collection_key=collection_key,
            replay_key=replay_key,
            iteration=state.iteration + 1,
            env_steps=state.env_steps + self.schedule["steps_per_iteration"],
        )
        metrics.update(
            {
                "progress/replay_rows": replay.size,
                "progress/train_anchors": train_count,
                "progress/validation_anchors": validation_count,
            }
        )
        return agent_state, state, metrics, finite

    # Host schedule ----------------------------------------------------------------

    def _advance(self, train):
        graphdef, agent_state = nnx.split(self.agent)
        agent_state, state, metrics, finite = self._iteration(
            graphdef, agent_state, self.state, train
        )

        def commit():
            nnx.update(self.agent, agent_state)
            self.state = state

        return commit, metrics, finite

    def updates(self):
        return int(self.agent.step[...])

    def after_prefill(self):
        train, validation = (int(x) for x in self.replay.counts(self.state.replay))
        if train == 0 or (self.replay.validation_envs and validation == 0):
            raise ValueError(
                "Prefill produced no valid chunk anchors in a split; increase "
                "replay.prefill_steps or reduce agent.chunk_length"
            )
