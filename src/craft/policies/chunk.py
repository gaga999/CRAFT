"""Inference composition: actor output -> executed chunk. No dataset actions."""

import jax
import jax.numpy as jnp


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
    """The action chunk an actor output executes: decoded latent, the action
    chunk itself, or its reconstruction D(s, E(s, A_hat))."""
    if actor.output_space == "latent":
        return representation.decode(states, output)
    if actor.execution == "reconstructed":
        return representation.decode(states, representation.latent(states, output))
    return output


def act(representation, actor, observations, goals, inputs):
    single = observations.ndim == 1
    if single:
        observations, goals = observations[None], goals[None]
    output = generate(representation, actor, observations, goals, inputs)
    actions = executed_chunk(representation, actor, observations, output)
    return actions[0] if single else actions
