"""Separate execution failures from planning failures of manipulation policies.

    python scripts/diagnose.py runs/best/puzzle_4x6_noisy --mode oracle --out runs/diagnosis

`--mode goal` gives the policy the task goal. `--mode oracle` replaces it by the
next single step of a scripted solution (press one button, move one cube, ...),
so the policy only has to execute. High oracle success with low goal success
means that the policy can act but does not know what to do next; low oracle
success means that the skill itself fails. Oracle mode uses privileged task
structure and is a diagnostic, never a result.

Every episode appends one JSON line with success, length and symbolic events.
The execution variant comes from the checkpoint's config.yaml.
"""

import argparse
import itertools
import json
import time
from functools import partial
from pathlib import Path

import jax
import numpy as np
from evaluate_snapshots import act
from flax import nnx
from omegaconf import OmegaConf

from craft.agents import create_agent
from craft.config import upgrade_saved_config
from craft.envs.factory import make_env
from craft.evaluators.rollout import _reset_deterministic
from craft.utils.checkpoint import read_checkpoint, restore_checkpoint
from craft.utils.random import make_random_engines

ARM = 19  # Leading proprioceptive entries of every manipspace observation.
CUBE = 9  # Position (scaled by 10), quaternion, cos/sin yaw.


class Puzzle:
    def __init__(self, env):
        base = env.unwrapped
        self.rows, self.cols = base._num_rows, base._num_cols
        self.n = self.rows * self.cols
        self.effect = np.zeros((self.n, self.n), int)
        for i in range(self.n):
            y, x = divmod(i, self.cols)
            for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 <= y + dy < self.rows and 0 <= x + dx < self.cols:
                    self.effect[(y + dy) * self.cols + x + dx, i] = 1
        self.cache = {}

    def buttons(self, ob):
        return ob[ARM:].reshape(self.n, 4)[:, :2].argmax(1)

    def solve(self, change):
        """Fewest presses producing a button change (Gaussian elimination, GF(2))."""
        key = change.tobytes()
        if key not in self.cache:
            a = np.concatenate([self.effect, change[:, None]], 1) % 2
            pivots, row = [], 0
            for col in range(self.n):
                hit = np.flatnonzero(a[row:, col])
                if len(hit):
                    a[[row, row + hit[0]]] = a[[row + hit[0], row]]
                    others = [j for j in range(self.n) if j != row and a[j, col]]
                    a[others] ^= a[row]
                    pivots.append(col)
                    row += 1
                    if row == self.n:
                        break
            if a[row:, self.n].any():
                raise ValueError("Unreachable button state")
            base = np.zeros(self.n, int)
            base[pivots] = a[: len(pivots), self.n]
            null = []
            for col in set(range(self.n)) - set(pivots):
                z = np.zeros(self.n, int)
                z[col] = 1
                z[pivots] = a[: len(pivots), col]
                null.append(z)
            options = [
                sum((k * z for k, z in zip(w, null, strict=True)), base) % 2
                for w in itertools.product((0, 1), repeat=len(null))
            ]
            self.cache[key] = min(options, key=lambda x: x.sum())
        return self.cache[key]

    def symbols(self, ob, goal):
        return tuple(int(b) for b in self.buttons(ob))

    def describe(self, old, new, goal, ob):
        pressed = np.flatnonzero(self.solve(np.array(old) ^ np.array(new)))
        left = self.solve(np.array(new) ^ self.buttons(goal))
        return {
            "pressed": pressed.tolist(),
            "left": int(left.sum()),
            "wrong_lights": int((np.array(new) != self.buttons(goal)).sum()),
        }

    def subgoal(self, ob, goal):
        now = self.buttons(ob)
        left = np.flatnonzero(self.solve(now ^ self.buttons(goal)))
        if not len(left):
            return goal, "done"
        sub = goal.copy()
        target = (now + self.effect[:, left[0]]) % 2
        sub[ARM:].reshape(self.n, 4)[:, :2] = np.eye(2)[target]
        return sub, f"press{left[0]}"


class Cubes:
    def __init__(self, env):
        self.n = env.unwrapped._num_cubes

    def cubes(self, ob):
        return ob[ARM : ARM + CUBE * self.n].reshape(self.n, CUBE)

    def placed(self, ob, goal):
        gap = self.cubes(ob)[:, :3] - self.cubes(goal)[:, :3]
        return np.linalg.norm(gap, axis=1) <= 0.4

    def symbols(self, ob, goal):
        cubes, hand = self.cubes(ob), ob[12:15]
        near = np.linalg.norm(cubes[:, :3] - hand, axis=1) < 0.35
        held = near & (cubes[:, 2] > 0.45)
        return (
            tuple(bool(x) for x in self.placed(ob, goal)),
            int(np.flatnonzero(held)[0]) if held.any() else -1,
        )

    def describe(self, old, new, goal, ob):
        gap = (self.cubes(ob)[:, :3] - self.cubes(goal)[:, :3]) / 10
        return {
            "placed": list(new[0]),
            "held": new[1],
            "gap": np.linalg.norm(gap, axis=1).round(3).tolist(),
        }

    def subgoal(self, ob, goal):
        todo = np.flatnonzero(~self.placed(ob, goal))
        if not len(todo):
            return goal, "done"
        # Lower targets first, so that stacks are built from the bottom.
        target = min(todo, key=lambda i: (round(self.cubes(goal)[i, 2], 1), i))
        sub = goal.copy()
        others = [i for i in range(self.n) if i != target]
        self.cubes(sub)[others] = self.cubes(ob)[others]
        return sub, f"cube{target}"


class Scene:
    """One cube, two lock buttons (0: drawer, 1: window), a drawer and a window."""

    B, D, W = ARM + CUBE, ARM + CUBE + 8, ARM + CUBE + 10

    def __init__(self, env):
        pass

    def read(self, ob):
        buttons = ob[self.B : self.D].reshape(2, 4)[:, :2].argmax(1)
        return ob[ARM : ARM + 3], buttons, ob[self.D] / 18, ob[self.W] / 15

    def symbols(self, ob, goal):
        (c, b, d, w), (gc, gb, gd, gw) = self.read(ob), self.read(goal)
        return (
            bool(np.linalg.norm(c - gc) <= 0.4),
            bool(b[0] == gb[0]),
            bool(b[1] == gb[1]),
            bool(abs(d - gd) <= 0.04),
            bool(abs(w - gw) <= 0.04),
        )

    def describe(self, old, new, goal, ob):
        names = ("cube", "button0", "button1", "drawer", "window")
        return dict(zip(names, new, strict=True))

    def subgoal(self, ob, goal):
        (c, b, d, _), (gc, _, gd, _) = self.read(ob), self.read(goal)
        cube, button0, button1, drawer, window = self.symbols(ob, goal)
        in_drawer = gc[2] > 0.5 and gc[1] < -3
        sub = ob.copy()
        sub[:ARM] = goal[:ARM]

        def press(i):
            sub[self.B + 4 * i : self.B + 4 * i + 2] = np.eye(2)[1 - b[i]]
            return sub, f"button{i}"

        # A cube inside the drawer moves with it (opening is negative d, positive y).
        inside = gc - np.array([0.0, (d - gd) * 10, 0.0])
        if in_drawer and np.linalg.norm(c - inside) > 0.4:
            if abs(d + 0.16) > 0.04:
                if b[0] == 0:
                    return press(0)
                sub[self.D] = -0.16 * 18
                return sub, "open_drawer"
            sub[ARM : ARM + CUBE] = goal[ARM : ARM + CUBE]
            sub[ARM : ARM + 3] = inside
            return sub, "cube_in_drawer"
        if not drawer:
            if b[0] == 0:
                return press(0)
            sub[self.D] = goal[self.D]
            if in_drawer:
                sub[ARM : ARM + 3] = gc
            return sub, "drawer"
        if not window:
            if b[1] == 0:
                return press(1)
            sub[self.W] = goal[self.W]
            return sub, "window"
        if not cube:
            sub[ARM : ARM + CUBE] = goal[ARM : ARM + CUBE]
            return sub, "cube"
        if not button0:
            return press(0)
        if not button1:
            return press(1)
        return goal, "done"


def kind(name):
    return Puzzle if "puzzle" in name else Scene if "scene" in name else Cubes


def run(policy, name, engine, episodes, length, mode, size, emit, tasks=None):
    envs = [make_env(name) for _ in range(size)]
    domain = kind(name)(envs[0])
    ids = tasks or range(1, len(envs[0].unwrapped.task_infos) + 1)
    queue = [(t, e) for t in ids for e in range(episodes)]
    slots, key, clock = [None] * size, jax.random.key(engine.seed), 0
    observations = np.zeros((size, envs[0].observation_space.shape[0]), np.float32)
    goals = np.zeros_like(observations)

    def start(i):
        slots[i] = None
        if queue:
            task, episode = queue.pop(0)
            seed = engine.episode_seed(task, episode)
            ob, info = _reset_deterministic(
                envs[i], seed=seed, options={"task_id": task}
            )
            ob, goal = np.asarray(ob, float), np.asarray(info["goal"], float)
            slots[i] = {
                "row": {"task": task, "episode": episode, "mode": mode},
                "ob": ob,
                "goal": goal,
                "symbols": domain.symbols(ob, goal),
                "events": [],
                "subgoals": [],
                "step": 0,
            }

    for i in range(size):
        start(i)
    while any(slot is not None for slot in slots):
        for i, slot in enumerate(slots):
            if slot is None:
                continue
            observations[i], goals[i] = slot["ob"], slot["goal"]
            if mode == "oracle":
                goals[i], label = domain.subgoal(slot["ob"], slot["goal"])
                if not slot["subgoals"] or slot["subgoals"][-1][1] != label:
                    slot["subgoals"].append([slot["step"], label])
        chunk = np.asarray(policy(observations, goals, jax.random.fold_in(key, clock)))
        clock += 1
        for i, env in enumerate(envs):
            slot = slots[i]
            if slot is None:
                continue
            for action in chunk[i, :length]:
                ob, _, terminated, truncated, info = env.step(action)
                slot["ob"], slot["step"] = np.asarray(ob, float), slot["step"] + 1
                new = domain.symbols(slot["ob"], slot["goal"])
                if new != slot["symbols"]:
                    change = domain.describe(
                        slot["symbols"], new, slot["goal"], slot["ob"]
                    )
                    slot["events"].append([slot["step"], change])
                    slot["symbols"] = new
                if terminated or truncated or info["success"]:
                    emit(
                        {
                            **slot["row"],
                            "success": bool(info["success"]),
                            "steps": slot["step"],
                            "events": slot["events"],
                            "subgoals": slot["subgoals"],
                            "final": domain.describe(
                                slot["symbols"],
                                slot["symbols"],
                                slot["goal"],
                                slot["ob"],
                            ),
                        }
                    )
                    start(i)
                    break
    for env in envs:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="holds checkpoint and config.yaml")
    parser.add_argument("--mode", choices=("goal", "oracle"), default="goal")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--tasks", type=int, nargs="*")
    args = parser.parse_args()
    target = args.out / f"{args.directory.name}-{args.mode}.jsonl"
    if target.exists():
        raise FileExistsError(target)
    config = upgrade_saved_config(
        OmegaConf.to_container(OmegaConf.load(args.directory / "config.yaml"))
    )
    payload = read_checkpoint(args.directory / "checkpoint.msgpack")
    meta = json.loads(payload["run_state"])
    agent = create_agent(
        *meta["dimensions"],
        config["agent"],
        rngs=make_random_engines(config["seed"])[0].jax,
        batch_size=config["data"]["batch_size"],
    )
    restore_checkpoint("", agent=agent, payload=payload)
    (rep, rep_state), (actor, actor_state) = (
        nnx.split(getattr(agent, k)) for k in ("representation", "actor")
    )
    evaluation = config["evaluation"]
    policy = partial(
        act,
        (rep, actor),
        (rep_state, actor_state),
        agent.policy_inputs,
        evaluation["candidates"],
        latent=evaluation["latent"],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    started, partial_file = time.time(), target.with_suffix(".partial")
    rows = []
    with partial_file.open("w") as stream:

        def emit(row):
            rows.append(row["success"])
            stream.write(json.dumps(row) + "\n")
            stream.flush()

        run(
            policy,
            config["data"]["name"],
            make_random_engines(args.seed)[1],
            args.episodes,
            evaluation["execution_length"],
            args.mode,
            args.envs,
            emit,
            args.tasks,
        )
    partial_file.rename(target)
    print(f"{target.stem} {np.mean(rows):.3f} {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
