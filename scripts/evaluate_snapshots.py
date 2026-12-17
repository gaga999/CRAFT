"""Evaluate sweep snapshots as they appear (CPU; run several workers if needed).

    python scripts/evaluate_snapshots.py runs/sweep/r1 --variants raw:1:5,ema:32:5

Variant = weights(raw|ema):candidates:execution_length, `raw+sample` draws the
latent instead of using the policy mean. A suffix `@word` limits a variant to
datasets whose name contains the word; executions longer than the run's chunk
are skipped. Episode seeds equal those
of `scripts/evaluate.py`; episodes run in lockstep so one policy call serves
many environments. Appends one JSON line per variant to `<run>/evaluations.jsonl`.
"""

import argparse
import fcntl
import json
import time
from functools import partial
from pathlib import Path

import jax
import numpy as np
from flax import nnx

from craft.agents import create_agent
from craft.agents.cvae import _act
from craft.config import upgrade_saved_config
from craft.envs.factory import make_env
from craft.evaluators.rollout import _reset_deterministic
from craft.utils.checkpoint import read_checkpoint, restore_checkpoint
from craft.utils.random import make_random_engines


@partial(jax.jit, static_argnames=("graphs", "inputs", "candidates", "latent"))
def act(graphs, states, inputs, candidates, observations, goals, key, *, latent="mean"):
    return _act(*graphs, inputs, latent, candidates, *states, observations, goals, key)


class Evaluator:
    def __init__(self, size):
        self.size, self.envs, self.name = size, [], None

    def environments(self, name):
        if name != self.name:
            for env in self.envs:
                env.close()
            self.envs, self.name = [make_env(name) for _ in range(self.size)], name
        return self.envs

    def rollouts(self, policy, name, engine, episodes, execution_length):
        envs = self.environments(name)
        tasks = envs[0].unwrapped.task_infos
        queue = [(t, e) for t in range(1, len(tasks) + 1) for e in range(episodes)]
        success = {t: [] for t in range(1, len(tasks) + 1)}
        dims = envs[0].observation_space.shape[0]
        observations, goals = np.zeros((2, self.size, dims), np.float32)
        active, key, clock = [None] * self.size, jax.random.key(engine.seed), 0

        def start(i):
            active[i] = None
            if queue:
                task, episode = queue.pop(0)
                observations[i], info = _reset_deterministic(
                    envs[i],
                    seed=engine.episode_seed(task, episode),
                    options={"task_id": task},
                )
                goals[i] = info["goal"]
                active[i] = task

        for i in range(self.size):
            start(i)
        while any(task is not None for task in active):
            # A finished episode's slot restarts at the next shared decision.
            chunk = np.asarray(
                policy(observations, goals, jax.random.fold_in(key, clock))
            )
            if not np.isfinite(chunk).all():
                raise ValueError("Nonfinite action")
            clock += 1
            for i, env in enumerate(envs):
                if active[i] is None:
                    continue
                for action in chunk[i, :execution_length]:
                    observations[i], _, terminated, truncated, info = env.step(action)
                    if terminated or truncated or info["success"]:
                        success[active[i]].append(float(info["success"]))
                        start(i)
                        break
        return [float(np.mean(success[t])) for t in sorted(success)]


def evaluate(path, variants, episodes, evaluator, seed=None):
    payload = read_checkpoint(path)
    meta = json.loads(payload["run_state"])
    config = upgrade_saved_config(meta["config"])
    training, engine = make_random_engines(config["seed"])
    agent = create_agent(
        *meta["dimensions"],
        config["agent"],
        rngs=training.jax,
        batch_size=config["data"]["batch_size"],
    )
    restore_checkpoint(path, agent=agent, payload=payload)
    if seed is not None:
        _, engine = make_random_engines(seed)
    for name, candidates, execution, word in variants:
        if (
            word not in config["data"]["name"]
            or execution > config["agent"]["chunk_length"]
        ):
            continue
        weights, _, latent = name.partition("+")
        if weights == "ema" and not agent.policy_ema:
            continue
        source = agent.ema if weights == "ema" else agent
        rep, actor = (
            nnx.split(getattr(source, k)) for k in ("representation", "actor")
        )
        policy = partial(
            act,
            (rep[0], actor[0]),
            (rep[1], actor[1]),
            agent.policy_inputs,
            candidates,
            latent=latent or "mean",
        )
        started = time.time()
        tasks = evaluator.rollouts(
            policy, config["data"]["name"], engine, episodes, execution
        )
        row = {
            "step": meta["step"],
            "variant": f"{name}:{candidates}:{execution}",
            "episodes": episodes,
            "evaluation_seed": engine.seed,
            "success": float(np.mean(tasks)),
            "tasks": tasks,
            "seconds": round(time.time() - started),
        }
        with (path.parent / "evaluations.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(path.parent.name, row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--variants", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument(
        "--seed",
        type=int,
        help="episode seeds; use one unseen during selection to confirm a result",
    )
    parser.add_argument(
        "--envs", type=int, default=8, help="about 0.2 GB of host memory each"
    )
    parser.add_argument(
        "--limit", type=int, help="exit after this many snapshots (frees memory)"
    )
    parser.add_argument("--keep", action="store_true", help="keep evaluated snapshots")
    parser.add_argument("--once", action="store_true", help="exit when none is left")
    args = parser.parse_args()
    variants = []
    for item in args.variants.split(","):
        spec, _, word = item.partition("@")
        name, candidates, execution = spec.split(":")
        variants.append((name, int(candidates), int(execution), word))
    evaluator, evaluated = Evaluator(args.envs), 0
    while args.limit is None or evaluated < args.limit:
        ready = sorted(
            args.root.glob("**/snapshot-*.msgpack"), key=lambda p: p.stat().st_mtime
        )
        for path in ready:
            claim = path.with_suffix(".claim")
            with claim.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.with_suffix(".done").exists() or not path.exists():
                    continue
                evaluate(path, variants, args.episodes, evaluator, args.seed)
                path.with_suffix(".done").touch()
                evaluated += 1
                if not args.keep:
                    path.unlink()
            break
        else:
            if args.once:
                return
            time.sleep(15)


if __name__ == "__main__":
    main()
