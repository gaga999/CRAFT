"""CRAFT agents components."""

from craft.agents.craft import CRAFTAgent
from craft.agents.cvae import CVAEAgent

AGENTS = {"craft": CRAFTAgent, "cvae": CVAEAgent}


def create_agent(observation_dim, action_dim, config, *, rngs, batch_size):
    """The agent class named by `config["method"]`."""
    return AGENTS[config["method"]].create(
        observation_dim, action_dim, config, rngs=rngs, batch_size=batch_size
    )
