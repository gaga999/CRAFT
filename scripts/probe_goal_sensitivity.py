"""Probe deterministic goal sensitivity in a Cube Double CRAFT checkpoint."""

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from gymnasium.spaces import Box
from ogbench.manipspace.envs.cube_env import CubeEnv

from craft.agents.craft import CRAFTAgent
from craft.policies.chunk import generate
from craft.utils.checkpoint import load_modules, read_checkpoint
from craft.utils.random import make_random_engines


class FixedResetBox(Box):
    """Supply zero actions for the simulator's reset stabilization steps."""

    def sample(self, mask=None, probability=None):
        return np.zeros(self.shape, dtype=self.dtype)


class ProbeCube(CubeEnv):
    @property
    def action_space(self):
        return FixedResetBox(-1.0, 1.0, shape=(5,), dtype=np.float32)


def branch(env, seed, chunk_length, direction):
    start, info = env.reset(seed=seed, options={"task_id": 2})
    start = start.copy()
    start_y = info["proprio/effector_pos"][1]
    chunk = np.zeros((chunk_length, 5), dtype=np.float32)
    chunk[:, 1] = direction * 0.4
    for action in chunk:
        goal, _, done, truncated, info = env.step(action)
        if done or truncated:
            raise RuntimeError("Probe rollout ended before the full chunk.")
    dy = info["proprio/effector_pos"][1] - start_y
    if not all(np.all(np.isfinite(x)) for x in (start, goal, dy)):
        raise FloatingPointError("Probe rollout produced nonfinite observations.")
    return start, chunk, goal.copy(), dy


def probe(checkpoint):
    payload = read_checkpoint(checkpoint)
    saved = json.loads(payload["run_state"])
    config = saved["config"]
    observation_dim, action_dim = saved["dimensions"]
    if config["data"]["name"] != "cube-double-play-v0" or action_dim != 5:
        raise ValueError("This probe requires a cube-double-play-v0 checkpoint.")

    agent_config = config["agent"]
    if (
        agent_config.get(
            "actor_output_space", agent_config.get("actor_output", "latent")
        )
        != "latent"
    ):
        raise ValueError(
            "Goal sensitivity requires a latent actor because it decodes actor outputs."
        )
    if agent_config["guidance"] == "none":
        if agent_config["bc_weighting"] != "none" or agent_config["bc_weight"] <= 0:
            raise ValueError("Invalid Kaggle BC-only checkpoint configuration.")
        # The Kaggle patch only changes actor training. Use the local schema
        # for model creation and keep the checkpoint's configuration intact.
        agent_config = {**agent_config, "guidance": "reencoded"}
    engine, _ = make_random_engines(config["seed"])
    agent = CRAFTAgent.create(
        observation_dim,
        action_dim,
        agent_config,
        rngs=engine.jax,
        batch_size=config["data"]["batch_size"],
    )
    load_modules(payload, agent=agent, modules=("representation", "actor"))
    representation = agent.representation
    chunk_length = agent_config["chunk_length"]
    execution_length = config["evaluation"]["execution_length"]
    if not 1 <= execution_length <= chunk_length:
        raise ValueError("Checkpoint execution length must fit its action chunk.")

    print(f"Checkpoint: {checkpoint.resolve()}")
    print(f"Step: {saved['step']} | training guidance: {config['agent']['guidance']}")
    print("Score matrix rows: left/right actions; columns: left/right goals")
    env = ProbeCube(env_type="double", terminate_at_goal=False)
    both_correct = checked = 0
    try:
        for seed in range(10):
            s, left, g_left, dy_left = branch(env, seed, chunk_length, -1)
            s_again, right, g_right, dy_right = branch(env, seed, chunk_length, +1)
            np.testing.assert_allclose(s, s_again, rtol=0, atol=1e-6)
            if s.shape != (observation_dim,):
                raise ValueError(
                    "Checkpoint observation dimensions differ from Cube Double."
                )

            if dy_left >= -0.01 or dy_right <= 0.01:
                print(f"seed={seed}: skipped because arm movement was too small")
                continue

            states = jnp.broadcast_to(
                jnp.asarray(s, dtype=jnp.float32), (4, observation_dim)
            )
            chunks = jnp.repeat(jnp.asarray([left, right]), 2, axis=0)
            goals = jnp.asarray([g_left, g_right], dtype=jnp.float32)
            scores = np.asarray(
                representation.score(
                    states,
                    representation.latent(states, chunks),
                    jnp.tile(goals, (2, 1)),
                )
            ).reshape(2, 2)

            z = generate(
                representation, agent.actor, states[:2], goals, agent.actor_inputs
            )
            actions = np.asarray(representation.decode(states[:2], z))
            if not all(
                np.all(np.isfinite(x)) for x in (scores, np.asarray(z), actions)
            ):
                raise FloatingPointError(
                    "The checkpoint produced nonfinite probe results."
                )

            m_left = scores[0, 0] - scores[1, 0]
            m_right = scores[1, 1] - scores[0, 1]
            checked += 1
            both_correct += int(min(m_left, m_right) > 1e-6)
            latent_rms = np.sqrt(np.mean(np.asarray(z[0] - z[1]) ** 2))
            prefix = actions[:, :execution_length]
            action_rms = np.sqrt(np.mean((prefix[0] - prefix[1]) ** 2))
            print(
                f"seed={seed} margins=({m_left:+.3f}, {m_right:+.3f}) "
                f"latent RMS={latent_rms:.4f} "
                f"first-{execution_length} action RMS={action_rms:.4f}"
            )
            print(np.round(scores, 3))
    finally:
        env.close()
    if not checked:
        raise RuntimeError("No seed produced enough arm movement in both directions.")
    print(f"Both goals ranked correctly: {both_correct}/{checked}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Cube Double run checkpoint.msgpack"
    )
    args = parser.parse_args()
    probe(args.checkpoint)


if __name__ == "__main__":
    main()
