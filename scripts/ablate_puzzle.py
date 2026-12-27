"""Change how one trained CVAE policy is executed on a puzzle task, without retraining.

    python scripts/ablate_puzzle.py RUN/snapshot-200000.msgpack --candidates 8 --decode

Every candidate chunk is scored by the policy's own critic and the best one is
executed. The first candidate is the policy mean, so `--candidates 1` executes the
mean chunk. Works for both `actor_output` settings. Prints the success rate and
button statistics; `--out` also stores one JSON line per episode.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from diagnose import ARM, Puzzle, run
from flax import nnx

from craft.agents import create_agent
from craft.config import upgrade_saved_config
from craft.data.loading import load_ogbench_datasets
from craft.envs.factory import make_env
from craft.models.cvae import sample
from craft.utils.checkpoint import load_modules, read_checkpoint
from craft.utils.random import make_random_engines


def load(path):
    payload = read_checkpoint(path)
    meta = json.loads(payload["run_state"])
    # The small action runs saved an unreleased option at its neutral value.
    if meta["config"]["agent"].get("policy_min_std") == 0:
        del meta["config"]["agent"]["policy_min_std"]
    config = upgrade_saved_config(meta["config"])
    agent = create_agent(
        *meta["dimensions"],
        config["agent"],
        rngs=make_random_engines(0)[0].jax,
        batch_size=config["data"]["batch_size"],
    )
    load_modules(payload, agent=agent, modules=["representation", "prior", "actor"])
    if agent.policy_inputs:
        raise ValueError("Policies with extra inputs are not supported")
    return agent, config


def fit_latent_map(source, target, config, batches=64):
    """Affine map between two latent spaces, fitted on the same data actions."""
    data, _ = load_ogbench_datasets(
        config["data"]["name"],
        directory=config["data"]["directory"],
        path=None,
        chunk_length=config["agent"]["chunk_length"],
        discount=config["data"]["discount"],
        rng=np.random.default_rng(5),
        validation_rng=np.random.default_rng(6),
    )
    graph, state = nnx.split((source, target))

    @jax.jit
    def encode(state, states, actions):
        return [
            rep.latent(states, actions).reshape(len(states), -1)
            for rep in nnx.merge(graph, state)
        ]

    pairs = []
    for _ in range(batches):
        batch = data.sample(1024)
        pairs.append(
            jax.device_get(encode(state, batch["observations"], batch["action_chunks"]))
        )
    x, y = (np.concatenate(z).astype(np.float64) for z in zip(*pairs, strict=True))
    x = np.c_[x, np.ones(len(x))]
    ridge = 1e-5 * len(x) * np.eye(x.shape[1])
    return jnp.asarray(np.linalg.solve(x.T @ x + ridge, x.T @ y), jnp.float32)


def make_policy(agent, args, domain, other=None, latent_map=None):
    """Return policy(states, goals, key) -> chunks for `diagnose.run`."""
    modules = (agent.representation, getattr(agent, args.policy), other)
    graph, state = nnx.split(modules)

    def execute(rep, module, other, states, output):
        if other is not None and not args.decode:
            if latent_map is not None:
                flat = output.reshape(len(output), -1)
                output = (flat @ latent_map[:-1] + latent_map[-1]).reshape(output.shape)
            return other.decode(states, output)
        actions = module.execute(rep, states, output)
        if args.decode:
            codec = rep if other is None else other
            actions = codec.decode(states, codec.latent(states, actions))
        return actions

    @jax.jit
    def best_of_n(state, states, goals, key):
        rep, module, other = nnx.merge(graph, state)
        n, distribution = args.candidates, module(states, goals)
        output = sample(jax.tree.map(lambda x: jnp.repeat(x, n, 0), distribution), key)
        output = output.at[::n].set(distribution[0])
        states, goals = jnp.repeat(states, n, 0), jnp.repeat(goals, n, 0)
        actions = execute(rep, module, other, states, output)
        if n == 1:
            return actions
        scores = rep.score(states, rep.latent(states, actions), goals).reshape(-1, n)
        actions = actions.reshape(-1, n, *actions.shape[1:])
        return actions[jnp.arange(len(actions)), scores.argmax(1)]

    @jax.jit
    def button_chunks(state, states, goals, subgoals):
        """Mean chunk per one-press subgoal and its score for the final goal."""
        rep, module, other = nnx.merge(graph, state)
        n = domain.n
        states, goals = jnp.repeat(states, n, 0), jnp.repeat(goals, n, 0)
        mean = module(states, subgoals.reshape(goals.shape))[0]
        actions = execute(rep, module, other, states, mean)
        scores = rep.score(states, rep.latent(states, actions), goals).reshape(-1, n)
        return actions.reshape(-1, n, *actions.shape[1:]), scores

    def policy(states, goals, key):
        states, goals = np.array(states, np.float32), np.array(goals, np.float32)
        chunks = best_of_n(state, states, goals, key)
        if args.guide not in ("critic", "critic-solver"):
            return chunks
        now = np.stack([domain.buttons(s) for s in states])
        subgoals = np.repeat(goals[:, None], domain.n, 1)
        for button in range(domain.n):
            pressed = (now + domain.effect[:, button]) % 2
            lights = subgoals[:, button, ARM:].reshape(len(states), domain.n, 4)
            lights[..., :2] = np.eye(2)[pressed]
        actions, scores = map(np.asarray, button_chunks(state, states, goals, subgoals))
        if args.guide == "critic-solver":
            left = [
                domain.solve(a ^ domain.buttons(g))
                for a, g in zip(now, goals, strict=True)
            ]
            allowed = np.stack(left).astype(bool)
            scores = np.where(allowed, scores, -np.inf)
            # Buttons already match the goal: keep the policy's own chunk.
            done = ~allowed.any(1)
        else:
            done = np.zeros(len(states), bool)
        guided = actions[np.arange(len(states)), scores.argmax(1)]
        return np.where(done[:, None, None], chunks, guided)

    return policy


def summarize(rows):
    """Success and button statistics (percent) from `diagnose.run` episodes."""
    presses = correct = later = repeats = 0
    for row in rows:
        previous = None
        for _, event in row["events"]:
            presses += 1
            if previous is not None:
                later += 1
                # A press on a shortest solution leaves fewer presses.
                correct += event["left"] < previous["left"]
                repeats += event["pressed"] == previous["pressed"]
            previous = event
    return {
        "success": round(100 * np.mean([row["success"] for row in rows]), 1),
        "correct_presses": round(100 * correct / max(later, 1), 1),
        "repeats": round(100 * repeats / max(presses, 1), 1),
        "presses_per_episode": round(presses / len(rows), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--policy", choices=("actor", "prior"), default="actor")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument(
        "--decode",
        action="store_true",
        help="pass every candidate through the encoder mean and decoder first",
    )
    parser.add_argument(
        "--guide",
        choices=("none", "solver", "critic", "critic-solver"),
        default="none",
        help="who picks the next button: the policy, the first button of a shortest "
        "solution, the critic among all buttons, or among a shortest solution's",
    )
    parser.add_argument(
        "--other",
        type=Path,
        help="snapshot whose decoder replaces the policy's; with --decode, whose "
        "encoder and decoder are used for that pass",
    )
    parser.add_argument(
        "--align",
        action="store_true",
        help="map the latent to --other's latent space with a fitted affine map",
    )
    parser.add_argument("--episodes", type=int, default=50, help="per task")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--envs", type=int, default=25)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.guide.startswith("critic") and args.candidates != 1:
        parser.error("critic guides compare mean chunks; use --candidates 1")
    if args.align and (args.other is None or args.decode):
        parser.error("--align needs --other without --decode")
    if args.out and args.out.exists():
        parser.error(f"{args.out} exists")

    agent, config = load(args.snapshot)
    name = config["data"]["name"]
    if "puzzle" not in name:
        parser.error(f"{name} is not a puzzle task")
    if args.other and not args.decode and config["agent"]["actor_output"] != "latent":
        parser.error("a direct-action policy has no latent; add --decode")
    other = load(args.other)[0].representation if args.other else None
    latent_map = (
        fit_latent_map(agent.representation, other, config) if args.align else None
    )
    env = make_env(name)
    policy = make_policy(agent, args, Puzzle(env), other, latent_map)
    env.close()
    rows = []
    run(
        policy,
        name,
        make_random_engines(args.seed)[1],
        args.episodes,
        config["evaluation"]["execution_length"],
        "oracle" if args.guide == "solver" else "goal",
        args.envs,
        rows.append,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    print(json.dumps({**summarize(rows), **settings}))


if __name__ == "__main__":
    main()
