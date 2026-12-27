"""Record Action and Latent rollouts from the same start and goal, side by side.

Run from the CRAFT repository root with its environment:
  python render_pairs.py OUT_DIR [--only puzzle_3x3_play ...] [--hero]

Both actors are the checkpoints of the main results table, with its evaluation
settings. rates.json holds the per-task success rates behind that table. Each
clip shows the first episode (seed 12345) that does not contradict them: an actor
must solve tasks it solves at least 80% of the time and fail tasks it solves at
most 20% of the time. Any other outcome is accepted.
"""

import argparse
import json
import subprocess
from pathlib import Path

import imageio.v3 as iio
import jax
import numpy as np
import ogbench

from craft.agents import create_agent
from craft.config import upgrade_saved_config
from craft.evaluators.rollout import _reset_deterministic
from craft.utils.checkpoint import read_checkpoint, restore_checkpoint
from craft.utils.random import make_random_engines

SEED, EPISODES = 12345, 50
RATES = json.loads(Path(__file__).with_name("rates.json").read_text())
# file, weights[+sample]:candidates:execution_length
T7, T11 = "/tmp2/hehe/CRAFT/runs/cvae_action_tuning/", "/tmp2/hehe/CRAFT/runs/cvae_action_tuning_11/"
ACTION = {
    "cube_single_play": (T7 + "cube_single_play/snapshot-300000.msgpack", "raw:1:5"),
    "cube_single_noisy": (T11 + "cube_single_noisy/baseline-20261222T150221Z-ee09e6cd/snapshot-50000.msgpack", "raw:1:5"),
    "cube_double_play": (T7 + "cube_double_play/snapshot-450000.msgpack", "raw+sample:1:5"),
    "cube_double_noisy": (T11 + "cube_double_noisy/oct-20261222T161342Z-913680dc/snapshot-250000.msgpack", "raw:1:5"),
    "scene_play": (T11 + "scene_play/double-20261222T161808Z-afeec583/snapshot-100000.msgpack", "raw+sample:1:5"),
    "scene_noisy": (T11 + "scene_noisy/oct-20261222T181657Z-a479fc55/sessions/resume-20261223T013101Z-a86fd5d5/snapshot-350000.msgpack", "raw+sample:1:5"),
    "puzzle_3x3_play": (T11 + "puzzle_3x3_play/baseline-20261222T151710Z-2aef2b3b/sessions/resume-20261222T161527Z-6ccff1c0/snapshot-200000.msgpack", "raw:8:5"),
    "puzzle_3x3_noisy": (T7 + "puzzle_3x3_noisy/snapshot-850000.msgpack", "raw+sample:1:5"),
    "puzzle_4x4_play": (T7 + "puzzle_4x4_play/snapshot-300000.msgpack", "raw:8:5"),
    "puzzle_4x4_noisy": (T7 + "puzzle_4x4_noisy/snapshot-150000.msgpack", "raw:8:5"),
    "cube_triple_play": (T7 + "cube_triple_play/snapshot-400000.msgpack", "raw+sample:1:5"),
    "puzzle_4x6_play": (T7 + "puzzle_4x6_play/snapshot-500000.msgpack", "raw:8:5"),
}
LATENT = {name: (f"runs/best/{name}/checkpoint.msgpack", json.loads(Path(f"runs/best/{name}/result.json").read_text())["variant"])
          for name in ACTION}
# The 84.8% model of docs/ablation_puzzle.md.
LATENT["puzzle_3x3_play"] = ("/tmp2/hehe/CRAFT/runs/latent_reference/puzzle_3x3_play-20261225T144619Z-ab3c60b5/snapshot-300000.msgpack", "raw:8:5")
ACTORS = {"action": ACTION, "latent": LATENT}
HERO = {"cube_single": 2, "cube_double": 2, "scene": 1, "puzzle_4x4": 4}


def load(path):
    payload = read_checkpoint(path)
    saved = json.loads(payload["run_state"])
    config = upgrade_saved_config(saved["config"])
    training, _ = make_random_engines(config["seed"])
    agent = create_agent(*saved["dimensions"], config["agent"], rngs=training.jax,
                         batch_size=config["data"]["batch_size"])
    restore_checkpoint(path, agent=agent, payload=payload)
    return agent, config, saved["step"]


def make_env(config, size):
    return ogbench.make_env_and_datasets(
        config["data"]["name"], env_only=True, render_mode="rgb_array", width=size, height=size)


def progress(env):
    """Number of subgoals (cubes, buttons, drawer, window) now at their target."""
    return int(sum(np.sum(part) for part in env.unwrapped._compute_successes()))


def rollout(act, env, task, episode, render=True, seed=SEED, execute=5):
    _, engine = make_random_engines(seed)
    key = jax.random.fold_in(engine.task_key(task), episode)
    observation, info = _reset_deterministic(
        env, seed=engine.episode_seed(task, episode),
        options={"task_id": task, "render_goal": render})
    start, goal, image = observation.copy(), info["goal"], info.get("goal_rendered")
    frames, success = [env.render()] if render else [], False
    parts = [progress(env)]
    for step in range(env.spec.max_episode_steps):
        if step % execute == 0:
            key, subkey = jax.random.split(key)
            chunk = np.asarray(act(observation, goal, subkey))
        observation, _, terminated, truncated, info = env.step(chunk[step % execute])
        if render and step % 2:
            frames.append(env.render())
        success = bool(info["success"])
        if success or terminated or truncated:
            break
    if render:
        frames.append(env.render())
    parts.append(progress(env))
    return dict(parts=parts, frames=frames, success=success, steps=step + 1, start=start, goal=goal, image=image)


def write_video(path, frames, fps):
    height, width, _ = frames[0].shape
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "27",
         "-preset", "slow", "-g", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2",
         "-an", str(path)], input=np.stack(frames).tobytes(), check=True)


def policy(name, actor):
    path, variant = ACTORS[actor][name]
    weights, candidates, execute = variant.split(":")
    weights, _, latent = weights.partition("+")
    assert int(execute) == 5
    agent, config, step = load(path)
    assert config["data"]["name"] == name.replace("_", "-") + "-v0"
    assert config["agent"].get("actor_output", "latent") == actor
    rates = RATES[name][actor]
    info = dict(checkpoint=path, step=step, chunk=config["agent"]["chunk_length"], variant=variant,
                success=sum(rates["tasks"]) / len(rates["tasks"]), tasks=rates["tasks"], rate_seed=rates["seed"])
    return agent.policy("actor", latent or "mean", int(candidates), weights), info, config


def consistent(success, rate):
    return success if rate >= 0.8 else not success if rate <= 0.2 else True


def first_consistent(acts, env, task, rates):
    for episode in range(EPISODES):
        if all(consistent(rollout(act, env, task, episode, render=False)["success"], rate)
               for act, rate in zip(acts, rates)):
            return episode
    raise RuntimeError(f"No consistent episode for task {task}")


def pairs(name, out):
    loaded = {actor: policy(name, actor) for actor in ACTORS}
    acts = [item[0] for item in loaded.values()]
    env, tasks = make_env(loaded["latent"][2], 360), []
    for task, spec in enumerate(env.unwrapped.task_infos, 1):
        rates = [item[1]["tasks"][task - 1] for item in loaded.values()]
        episode = first_consistent(acts, env, task, rates)
        runs = [rollout(act, env, task, episode) for act in acts]
        assert all(consistent(r["success"], rate) for r, rate in zip(runs, rates))
        assert all(np.array_equal(runs[0][k], runs[1][k]) for k in ("start", "goal"))
        length = max(len(r["frames"]) for r in runs) + 20
        # The shorter rollout holds its last frame until the longer one ends.
        padded = [r["frames"] + r["frames"][-1:] * (length - len(r["frames"])) for r in runs]
        write_video(out / f"{name}_{task}.mp4", [np.hstack(f) for f in zip(*padded)], 30)
        iio.imwrite(out / f"{name}_{task}.jpg", np.hstack([p[0] for p in padded]), quality=80)
        iio.imwrite(out / f"{name}_{task}_goal.jpg", runs[0]["image"][::2, ::2], quality=85)
        tasks.append(dict(name=spec["task_name"], episode=episode, parts=[r["parts"] for r in runs],
                          total=len(np.hstack(env.unwrapped._compute_successes())),
                          success=[r["success"] for r in runs], steps=[r["steps"] for r in runs]))
        print(name, rates, tasks[-1], flush=True)
    log = {actor: item[1] for actor, item in loaded.items()}
    (out / f"{name}.json").write_text(json.dumps(dict(**log, tasks=tasks), indent=1))
    env.close()


def hero(name, out):
    act, info, config = policy(f"{name}_play", "latent")
    env, task = make_env(config, 480), HERO[name]
    episode = next(e for e in range(EPISODES) if rollout(act, env, task, e, render=False)["success"])
    run = rollout(act, env, task, episode)
    write_video(out / f"{name}.mp4", run["frames"] + run["frames"][-1:] * 20, 20)
    iio.imwrite(out / f"{name}_start.jpg", run["frames"][0], quality=85)
    iio.imwrite(out / f"{name}_goal.jpg", run["image"], quality=88)
    log = dict(checkpoint=info["checkpoint"], task=task, episode=episode, success=run["success"], steps=run["steps"])
    (out / f"hero_{name}.json").write_text(json.dumps(log))
    print(name, log, flush=True)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--hero", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.only or (HERO if args.hero else ACTION):
        (hero if args.hero else pairs)(name, args.out)
