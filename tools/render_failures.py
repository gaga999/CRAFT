"""Record the two failure cases of the page and measure what happens in them.

Run from the CRAFT repository root with its environment:
  python render_failures.py measure cube_triple_noisy 1 OUT.json --episodes 50
  python render_failures.py clip puzzle_4x6_noisy 3 OUT_DIR --episode 0

Both use the Latent checkpoint and evaluation settings of the main results table
(runs/best) and evaluation seed 12345.
"""

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import jax
import numpy as np

import render_pairs as rp
from craft.evaluators.rollout import _reset_deterministic
from craft.utils.random import make_random_engines

EXECUTE = 5


def inverse_press_matrix(rows, cols):
    """Each press flips a button and its neighbours; invert that map modulo 2."""
    n = rows * cols
    flips = np.zeros((n, n), int)
    for r in range(rows):
        for c in range(cols):
            for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= r + dr < rows and 0 <= c + dc < cols:
                    flips[(r + dr) * cols + c + dc, r * cols + c] = 1
    work = np.hstack([flips, np.eye(n, dtype=int)])
    for i in range(n):
        pivot = i + int(np.argmax(work[i:, i]))
        assert work[pivot, i], "The press map is not invertible"
        work[[i, pivot]] = work[[pivot, i]]
        for j in range(n):
            if j != i and work[j, i]:
                work[j] ^= work[i]
    assert np.array_equal(flips @ work[:, n:] % 2, np.eye(n, dtype=int))
    return work[:, n:]


def reader(env):
    """A function returning the quantities to track at the current state."""
    raw = env.unwrapped
    if hasattr(raw, "_cur_button_states"):
        inverse = inverse_press_matrix(raw._num_rows, raw._num_cols)

        def read():
            wrong = (raw._cur_button_states != raw._target_button_states).astype(int)
            return dict(presses=int((inverse @ wrong % 2).sum()), correct=int((wrong == 0).sum()))
    else:
        def read():
            cubes = np.array([raw._data.joint(f"object_joint_{i}").qpos[:3] for i in range(raw._num_cubes)])
            goals = np.array([raw._data.mocap_pos[i] for i in raw._cube_target_mocap_ids]).reshape(-1, 3)
            hand = raw._data.site_xpos[raw._pinch_site_id]
            return dict(goal=np.linalg.norm(cubes - goals, axis=1).round(4).tolist(),
                        hand=np.linalg.norm(cubes - hand, axis=1).round(4).tolist(),
                        height=cubes[:, 2].round(4).tolist())
    return read


def rollout(act, env, task, episode, render):
    _, engine = make_random_engines(rp.SEED)
    key = jax.random.fold_in(engine.task_key(task), episode)
    observation, info = _reset_deterministic(
        env, seed=engine.episode_seed(task, episode), options={"task_id": task, "render_goal": render})
    goal, image, read = info["goal"], info.get("goal_rendered"), reader(env)
    trace, frames = [read()], [env.render()] if render else []
    for step in range(env.spec.max_episode_steps):
        if step % EXECUTE == 0:
            key, subkey = jax.random.split(key)
            chunk = np.asarray(act(observation, goal, subkey))
        observation, _, terminated, truncated, info = env.step(chunk[step % EXECUTE])
        trace.append(read())
        if render and step % 2:
            frames.append(env.render())
        if info["success"] or terminated or truncated:
            break
    return dict(success=bool(info["success"]), steps=step + 1, trace=trace), frames, image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["measure", "clip"])
    parser.add_argument("name")
    parser.add_argument("task", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    path = f"runs/best/{args.name}/checkpoint.msgpack"
    variant = json.loads(Path(path).with_name("result.json").read_text())["variant"]
    weights, candidates, execute = variant.split(":")
    weights, _, latent = weights.partition("+")
    assert int(execute) == EXECUTE
    agent, config, _ = rp.load(path)
    act = agent.policy("actor", latent or "mean", int(candidates), weights)
    env = rp.make_env(config, 480)
    if args.mode == "measure":
        runs = [dict(episode=e, **rollout(act, env, args.task, e, False)[0])
                for e in range(args.start, args.start + args.episodes)]
        args.out.write_text(json.dumps(runs))
        print(args.name, args.task, np.mean([r["success"] for r in runs]))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        run, frames, image = rollout(act, env, args.task, args.episode, True)
        stem = f"{args.name}_{args.task}"
        rp.write_video(args.out / f"{stem}.mp4", frames + frames[-1:] * 20, 30)
        iio.imwrite(args.out / f"{stem}.jpg", frames[0], quality=80)
        iio.imwrite(args.out / f"{stem}_goal.jpg", image, quality=85)
        first, last = run["trace"][0], run["trace"][-1]
        log = dict(checkpoint=path, variant=variant, seed=rp.SEED, task=args.task, episode=args.episode,
                   success=run["success"], steps=run["steps"], start=first, end=last)
        (args.out / f"{stem}.json").write_text(json.dumps(log, indent=1))
        print(log)
