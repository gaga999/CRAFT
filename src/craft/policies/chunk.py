"""Inference composition: actor output -> executed chunk. No dataset actions.

`behavior_chunk` adds online exploration noise; evaluation never uses it.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx

from craft.models.representation import normalize_latent


def actor_condition(representation, states, goals, inputs):
    """Detached representation features the actor reads (`agent.actor_inputs`)."""
    parts = []
    if "goal_embedding" in inputs:
        parts.append(representation.goal(goals))
    if "state_embedding" in inputs:
        parts.append(representation.state_features(states))
    return jax.lax.stop_gradient(jnp.concatenate(parts, -1)) if parts else None


def generate(representation, actor, states, goals, inputs):
    """Raw actor output: latent `z_hat` or action chunk, per `actor.output_space`."""
    return actor(states, goals, actor_condition(representation, states, goals, inputs))


def executed_chunk(representation, actor, states, output):
    """The action chunk an actor output executes: decoded latent or itself."""
    if actor.output_space == "latent":
        return representation.decode(states, output)
    return output


def act(representation, actor, observations, goals, inputs):
    single = observations.ndim == 1
    if single:
        observations, goals = observations[None], goals[None]
    output = generate(representation, actor, observations, goals, inputs)
    actions = executed_chunk(representation, actor, observations, output)
    return actions[0] if single else actions


def behavior_chunk(representation, actor, states, goals, inputs, key, kind, std):
    """Online data-collection chunk: the inference chunk plus exploration noise.

    "action": iid N(0, std^2) on every action of the chunk, clipped to the
    [-1, 1] action bounds (TD3-style; the deterministic-actor baseline in
    JaxGCRL, TD3, explores the same way).
    "latent" (latent actor only): one perturbation of z_hat per chunk on the
    latent support, normalize(z_hat + std * eps), the same form as the
    training latent noise; the decoded chunk is temporally coherent.
    "none": the deterministic inference chunk.
    """
    output = generate(representation, actor, states, goals, inputs)
    if kind == "latent":
        output = normalize_latent(
            output + std * jax.random.normal(key, output.shape, output.dtype)
        )
    chunk = executed_chunk(representation, actor, states, output)
    if kind == "action":
        noise = std * jax.random.normal(key, chunk.shape, chunk.dtype)
        chunk = jnp.clip(chunk + noise, -1.0, 1.0)
    elif kind not in ("latent", "none"):
        raise ValueError(f"Unknown exploration: {kind}")
    return chunk


def execute_chunks(plan, chunk, position, execution_length):
    """One vectorized step of receding-horizon chunk execution.

    `chunk` [E, H, A] holds each env's current plan and `position` [E] how many
    of its actions were executed. Envs that executed `execution_length`
    actions get a new plan from `plan()` (called only if any env needs one).
    Returns (action [E, A], chunk, position). After the env step, set
    `position = execution_length` where an episode ended, so the reset
    observation is planned from, never the previous episode's chunk.
    """
    replan = position >= execution_length
    new = jax.lax.cond(jnp.any(replan), plan, lambda: chunk)
    chunk = jnp.where(replan[:, None, None], new, chunk)
    position = jnp.where(replan, 0, position)
    action = jnp.take_along_axis(chunk, position[:, None, None], axis=1)[:, 0]
    return action, chunk, position + 1


@dataclass(frozen=True)
class CRAFTPlan:
    """Hashable deterministic planner `(params, observations) -> chunk`.

    `params` is `(representation_state, actor_state)` from `nnx.split`;
    observations follow the JaxGCRL `[state, goal]` layout.
    """

    representation: nnx.GraphDef
    actor: nnx.GraphDef
    state_dim: int
    inputs: tuple

    @classmethod
    def split(cls, representation, actor, state_dim, inputs):
        """(plan, params) snapshot of the current weights."""
        rep_graph, rep_state = nnx.split(representation)
        actor_graph, actor_state = nnx.split(actor)
        return cls(rep_graph, actor_graph, state_dim, tuple(inputs)), (
            rep_state,
            actor_state,
        )

    def __call__(self, params, observations):
        representation = nnx.merge(self.representation, params[0])
        actor = nnx.merge(self.actor, params[1])
        states = observations[:, : self.state_dim]
        goals = observations[:, self.state_dim :]
        return act(representation, actor, states, goals, self.inputs)
