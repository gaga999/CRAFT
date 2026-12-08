"""Inference composition: noise -> flow or actor output -> executed chunk.

No dataset actions. Outputs are chunk-shaped [B, H, D]; `project` maps them to
the executable set and latents are decoded.
"""

import jax
import jax.numpy as jnp

from craft.models.flow import project

POLICIES = ("actor", "flow")


def actor_condition(representation, states, goals, inputs):
    """Detached representation features the networks read (`agent.actor_inputs`)."""
    parts = []
    if "goal_embedding" in inputs:
        parts.append(representation.goal(goals))
    if "state_embedding" in inputs:
        parts.append(representation.state_features(states))
    return jax.lax.stop_gradient(jnp.concatenate(parts, -1)) if parts else None


def actor_output(representation, actor, states, goals, noise, inputs):
    """Unprojected one-step actor output mu(s, g, eps)."""
    condition = actor_condition(representation, states, goals, inputs)
    return actor(states, goals, noise, condition=condition)


def flow_output(representation, flow, states, goals, noise, inputs, steps):
    """Projected Euler solution of the BC flow from x_0 = noise (FQL)."""
    condition = actor_condition(representation, states, goals, inputs)
    x = noise
    for i in range(steps):
        t = jnp.full((x.shape[0], 1), i / steps, x.dtype)
        x = x + flow(states, goals, x, t, condition=condition) / steps
    return project(flow.output_space, x)


def executed_chunk(representation, output_space, states, output):
    """The action chunk a projected output executes: decoded latent or itself."""
    if output_space == "latent":
        return representation.decode(states, output)
    return output


def act(representation, network, kind, observations, goals, key, inputs, steps):
    """Chunk from the one-step actor (`kind` actor) or the BC flow (`flow`)."""
    single = observations.ndim == 1
    if single:
        observations, goals = observations[None], goals[None]
    noise = jax.random.normal(key, (observations.shape[0], *network.shape))
    if kind == "actor":
        raw = actor_output(representation, network, observations, goals, noise, inputs)
        output = project(network.output_space, raw)
    else:
        output = flow_output(
            representation, network, observations, goals, noise, inputs, steps
        )
    actions = executed_chunk(representation, network.output_space, observations, output)
    return actions[0] if single else actions
