"""Compose direct and decoded action policies from actor outputs."""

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
    return actor(states, goals, actor_condition(representation, states, goals, inputs))


def actions_from_output(representation, actor, states, output):
    if actor.output_space == "action":
        return output
    return representation.decode(states, output)


def act(representation, actor, observations, goals, inputs):
    single = observations.ndim == 1
    if single:
        observations, goals = observations[None], goals[None]
    output = generate(representation, actor, observations, goals, inputs)
    actions = actions_from_output(representation, actor, observations, output)
    return actions[0] if single else actions
