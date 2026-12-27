"""Record rollouts of a stored latent-actor checkpoint as MP4 clips.

Run with the CRAFT environment and matching source on PYTHONPATH:
  python render_rollouts.py CHECKPOINT OUT_DIR --name NAME [--tasks 1 2 3]

Every attempt is logged to NAME.json, so a clip can be reported together with
the number of attempts behind it. Clips are illustrations, not evaluations.
"""

import argparse
import json
import subprocess
import time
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


def write_video(path, frames, fps):
    height, width, _ = frames[0].shape
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
        "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(path),
    ]
    subprocess.run(command, input=np.stack(frames).tobytes(), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--budget", type=float, default=50, help="seconds of rollouts")
    parser.add_argument("--size", type=int, default=480)
    args = parser.parse_args()

    payload = read_checkpoint(args.checkpoint)
    saved = json.loads(payload["run_state"])
    config = upgrade_saved_config(saved["config"])
    training, evaluation = make_random_engines(config["seed"])
    agent = create_agent(
        *saved["dimensions"], config["agent"], rngs=training.jax,
        batch_size=config["data"]["batch_size"],
    )
    restore_checkpoint(args.checkpoint, agent=agent, payload=payload)
    options = config["evaluation"]
    act = agent.policy(options["policy"], options["latent"])
    env = ogbench.make_env_and_datasets(
        config["data"]["name"], env_only=True, render_mode="rgb_array",
        width=args.size, height=args.size,
    )
    limit = env.spec.max_episode_steps
    log, start = [], time.time()
    for episode in range(args.episodes):
        for task in args.tasks:
            done = {(r["task"], r["success"]) for r in log}
            if (task, True) in done or time.time() - start > args.budget:
                continue
            key = jax.random.fold_in(evaluation.task_key(task), episode)
            observation, info = _reset_deterministic(
                env, seed=evaluation.episode_seed(task, episode),
                options={"task_id": task, "render_goal": True},
            )
            goal, goal_image = info["goal"], info["goal_rendered"]
            frames, success = [env.render()], False
            for step in range(limit):
                position = step % options["execution_length"]
                if position == 0:
                    key, subkey = jax.random.split(key)
                    chunk = np.asarray(act(observation, goal, subkey))
                observation, _, terminated, truncated, info = env.step(chunk[position])
                if step % 2 == 1:
                    frames.append(env.render())
                success = success or bool(info["success"])
                if success or terminated or truncated:
                    break
            stem = f"{args.name}_task{task}_{'success' if success else 'failure'}"
            log.append(dict(
                task=task, name=env.unwrapped.task_infos[task - 1]["task_name"],
                episode=episode, success=success, steps=step + 1, clip=stem,
            ))
            print(log[-1], flush=True)
            # Every second step at 20 fps: twice real time for 20 Hz control.
            write_video(args.out / f"{stem}.mp4", frames + [frames[-1]] * 20, 20)
            iio.imwrite(args.out / f"{stem}_goal.jpg", goal_image, quality=88)
            iio.imwrite(args.out / f"{stem}_poster.jpg", frames[0], quality=85)
    (args.out / f"{args.name}.json").write_text(json.dumps(dict(
        environment=config["data"]["name"], step=saved["step"], seed=config["seed"],
        evaluation={k: options[k] for k in ("policy", "latent", "execution_length")},
        attempts=log), indent=1))
    env.close()


if __name__ == "__main__":
    main()
