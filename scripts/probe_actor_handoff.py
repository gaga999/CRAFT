"""Measure recovery after another actor briefly takes over on Cube Double Play."""

import argparse
import json
from pathlib import Path

import numpy as np

from craft.agents.craft import CRAFTAgent
from craft.envs.factory import make_env
from craft.evaluators.rollout import _reset_deterministic
from craft.utils.checkpoint import read_checkpoint, restore_checkpoint
from craft.utils.random import make_random_engines

DATASET = "cube-double-play-v0"
TASK = 1
REPLAN = 2
PHASES = ("approach", "close", "lift")
DEFAULT_CHECKPOINTS = {
    "baseline": "groupAB/*/a-*/checkpoint.msgpack",
    "latent": "latent-or-action/latent-*/checkpoint.msgpack",
    "direct": "latent-or-action/action-*/checkpoint.msgpack",
}


def make_policy(path, env):
    payload = read_checkpoint(path)
    saved = json.loads(payload["run_state"])
    config = saved["config"]
    dimensions = [env.observation_space.shape[0], env.action_space.shape[0]]
    if (
        saved["dimensions"] != dimensions
        or config["data"]["name"] != DATASET
        or config["agent"]["chunk_length"] < REPLAN
    ):
        raise ValueError(f"Incompatible Cube Double Play checkpoint: {path}")
    agent = CRAFTAgent.create(
        *dimensions,
        config["agent"],
        rngs=make_random_engines(config["seed"])[0].jax,
        batch_size=config["data"]["batch_size"],
    )
    restore_checkpoint(path, agent=agent, payload=payload)
    return agent.policy(), payload["checkpoint_sha256"]


def next_chunk(policy, observation, goal, action_shape):
    chunk = np.asarray(policy(observation, goal))
    if (
        chunk.ndim != 2
        or chunk.shape[1:] != action_shape
        or len(chunk) < REPLAN
        or not np.isfinite(chunk).all()
        or np.any(np.abs(chunk) > 1.0001)
    ):
        raise ValueError("Invalid policy chunk")
    return chunk


def baseline_trace(env, policy, seed):
    observation, info = _reset_deterministic(env, seed=seed, options={"task_id": TASK})
    goal = info["goal"].copy()
    task = env.unwrapped.task_infos[TASK - 1]
    moving_block = np.argmax(
        np.linalg.norm(task["init_xyzs"] - task["goal_xyzs"], axis=1)
    )
    cube_key = f"privileged/block_{moving_block}_pos"
    starting_height = info[cube_key][2]
    states, actions, events = [], [], {}
    chunk = None
    for t in range(env.spec.max_episode_steps):
        position = t % REPLAN
        if position == 0:
            chunk = next_chunk(policy, observation, goal, env.action_space.shape)
        action = chunk[position]
        # Event anchors use the replanning boundary of the block containing the event.
        anchor = t - position
        distance = np.linalg.norm(info["proprio/effector_pos"] - info[cube_key])
        if distance <= 0.07:
            events.setdefault("approach", anchor)
            if action[-1] > 0.1:
                events.setdefault("close", anchor)
        if info[cube_key][2] >= starting_height + 0.03:
            events.setdefault("lift", anchor)
        if t == 40:
            events["step40"] = t
        states.append(observation.copy())
        actions.append(action.copy())
        observation, _, terminated, truncated, info = env.step(action)
        if info["success"] or terminated or truncated:
            return goal, states, actions, events, bool(info["success"])
    raise RuntimeError("Environment failed to finish within its time limit")


def intervene(env, baseline, other, seed, goal, states, actions, start, duration):
    observation, info = _reset_deterministic(env, seed=seed, options={"task_id": TASK})
    np.testing.assert_array_equal(info["goal"], goal)
    for action in actions[:start]:
        observation, _, terminated, truncated, info = env.step(action)
        if info["success"] or terminated or truncated:
            raise RuntimeError("Replay ended before the handoff")
    np.testing.assert_array_equal(observation, states[start])
    chunk = None
    for t in range(start, env.spec.max_episode_steps):
        elapsed = t - start
        policy = other if elapsed < duration else baseline
        since_switch = elapsed if elapsed < duration else elapsed - duration
        position = since_switch % REPLAN
        if position == 0:
            chunk = next_chunk(policy, observation, goal, env.action_space.shape)
        observation, _, terminated, truncated, info = env.step(chunk[position])
        if info["success"] or terminated or truncated:
            return bool(info["success"])
    raise RuntimeError("Environment failed to finish within its time limit")


def run_probe(env, policies, engine, episodes, phases, durations):
    baseline = policies["baseline"]
    others = {name: policies[name] for name in ("latent", "direct")}
    rows = []
    for episode in range(episodes):
        seed = engine.episode_seed(TASK, episode)
        goal, states, actions, events, baseline_success = baseline_trace(
            env, baseline, seed
        )
        results = {}
        for phase in phases:
            if phase not in events:
                continue
            start = events[phase]
            results[phase] = {
                "start_step": start,
                "takeovers": {
                    name: {
                        duration: intervene(
                            env,
                            baseline,
                            other,
                            seed,
                            goal,
                            states,
                            actions,
                            start,
                            duration,
                        )
                        for duration in durations
                    }
                    for name, other in others.items()
                },
            }
        rows.append(
            {
                "episode": episode,
                "seed": seed,
                "baseline_success": baseline_success,
                "phases": results,
            }
        )
        print(f"Episode {episode + 1}/{episodes}, handoff steps: {events}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in DEFAULT_CHECKPOINTS:
        parser.add_argument(f"--{name}", type=Path, help="Override the checkpoint path")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--durations", type=int, nargs="+", default=[2, 10, 30])
    parser.add_argument(
        "--phases", nargs="+", choices=(*PHASES, "step40"), default=PHASES
    )
    parser.add_argument(
        "--output", type=Path, help="Save episode outcomes to a new JSON file"
    )
    args = parser.parse_args()
    if (
        args.episodes < 1
        or not 0 <= args.seed < 2**32
        or any(not 1 <= n <= 500 for n in args.durations)
        or len(set(args.durations)) != len(args.durations)
        or len(set(args.phases)) != len(args.phases)
    ):
        parser.error(
            "Use positive episodes, a uint32 seed, and unique phases and durations (1–500)"
        )
    paths = {}
    root = Path(__file__).resolve().parents[1] / "runs"
    for name, pattern in DEFAULT_CHECKPOINTS.items():
        explicit = getattr(args, name)
        if explicit is None:
            matches = list(root.glob(pattern))
            if len(matches) != 1:
                parser.error(
                    f"Expected one match for {root / pattern}. Specify --{name}."
                )
            explicit = matches[0]
        if not explicit.is_file():
            parser.error(f"Checkpoint is missing: {explicit}")
        paths[name] = explicit.resolve()
    if args.output is not None and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    env = make_env(DATASET)
    try:
        policies, checksums = {}, {}
        for name, path in paths.items():
            policies[name], checksums[name] = make_policy(path, env)
        _, engine = make_random_engines(args.seed)
        rows = run_probe(
            env, policies, engine, args.episodes, args.phases, args.durations
        )
    finally:
        env.close()

    print(
        "Phase       Actor    Steps    A only    Handoff+return    Paired gains/losses"
    )
    for phase in args.phases:
        paired = [r for r in rows if phase in r["phases"]]
        if not paired:
            print(f"{phase:<11} No baseline episode reached the event.")
            continue
        count = len(paired)
        baseline = [r["baseline_success"] for r in paired]
        for name in ("latent", "direct"):
            for duration in args.durations:
                trial = [
                    r["phases"][phase]["takeovers"][name][duration] for r in paired
                ]
                gains = sum(
                    new and not old for new, old in zip(trial, baseline, strict=True)
                )
                losses = sum(
                    old and not new for new, old in zip(trial, baseline, strict=True)
                )
                print(
                    f"{phase:<11} {name:<8} {duration:>5}    {sum(baseline):>2}/{count:<2}"
                    f"          {sum(trial):>2}/{count:<2}             +{gains}/−{losses}"
                )
    if args.output is not None:
        with args.output.open("x") as stream:
            json.dump(
                {
                    "dataset": DATASET,
                    "task_id": TASK,
                    "seed": args.seed,
                    "replan_interval": REPLAN,
                    "phases": args.phases,
                    "durations": args.durations,
                    "checkpoints": {
                        name: {"path": str(path), "sha256": checksums[name]}
                        for name, path in paths.items()
                    },
                    "episodes": rows,
                },
                stream,
                indent=2,
            )
            stream.write("\n")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
