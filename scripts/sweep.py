"""Train several CVAE runs at once in one process (one GPU context, one JIT).

    python scripts/sweep.py JOBS --out runs/sweep/r1 --steps 300000

JOBS lines: `<name> <config> [key=value ...]`, where config is a YAML path or a
name in configs/experiment or configs/locomotion. Members are vmapped, so they must
share every array shape and static setting; the dataset, goal sampling, `seed` and
`agent.{kl_weight,target_kl,reconstruction_weight,shift_weight,
goal_corruption,weight_decay}` may differ.
Each member uses the sampler, initialization and update of `craft --config`, and
writes an ordinary run directory whose checkpoints `scripts/evaluate.py`
accepts. Evaluation is external: every `train.eval_interval` steps a
`snapshot-<step>.msgpack` is written for `scripts/evaluate_snapshots.py`.
An interrupted sweep continues from its latest checkpoints when the same command
is repeated with `--resume`; each member then logs to a new session directory.
"""

import argparse
import functools
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from craft.agents import create_agent
from craft.agents.common import transform
from craft.agents.cvae import CVAEAgent
from craft.config import load_config, upgrade_saved_config
from craft.data.loading import load_ogbench_datasets
from craft.experiments import SAMPLING, checkpoint_metadata, horizon_batches
from craft.utils.checkpoint import (
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from craft.utils.logging import Logger
from craft.utils.random import make_random_engines
from craft.utils.runs import allocate_session, provenance, write_json

SHORTCUT = ("negative_hardness", "logit_margin", "logit_decay")
SCALARS = (
    "kl_weight",
    "target_kl",
    "reconstruction_weight",
    "shift_weight",
    "goal_corruption",
    "goal_consistency",
    "critic_goal_noise",
    "policy_goal_noise",
    *SHORTCUT,
)
TRACED = (*SCALARS, "weight_decay")  # per member; everything else is static


def with_scalars(agent, values):
    """Replace static per-run coefficients of a merged agent by traced values."""
    for name in SCALARS:
        vars(agent)[name] = values[name]
    return agent


def config_path(name):
    """A YAML path, or the name of a config in configs/{experiment,locomotion}."""
    if name.endswith(".yaml"):
        return Path(name)
    path = Path("configs/locomotion") / f"{name}.yaml"
    return path if path.exists() else Path("configs/experiment") / path.name


def extended_schedule(saved, requested):
    """The saved training settings with a larger step count, if that is all that grew.

    No optimizer setting depends on the total, so this equals a longer first run.
    """
    old, new = saved["stages"], requested["stages"]
    if len(old) != 1 or len(new) != 1 or new[0]["steps"] < old[0]["steps"]:
        raise ValueError("--extend can only raise the steps of a single stage")
    return {**saved, "stages": [{**old[0], "steps": new[0]["steps"]}]}


class Member:
    def __init__(self, name, config, out, arrays, resume, extend=False):
        self.name, self.config = name, config
        self.engine, self.evaluation = make_random_engines(config["seed"])
        data = config["data"]
        self.data, self.val = load_ogbench_datasets(
            data["name"],
            directory=data["directory"],
            path=data["path"],
            chunk_length=config["agent"]["chunk_length"],
            discount=data["discount"],
            rng=self.engine.numpy("data"),
            validation_rng=self.engine.numpy("validation"),
            **{k: data[k] for k in SAMPLING},
        )
        # Members of one dataset share its host and device arrays.
        key = (data["name"], data["path"])
        if key not in arrays:
            host = {k: self.data.data[k] for k in ("observations", "actions")}
            identity = {
                "train": self.data.fingerprint(),
                "validation": self.val.fingerprint(),
            }
            arrays[key] = (self.data.data, jax.device_put(host), identity)
        self.data.data, self.arrays, self.identity = arrays[key]
        dims = [self.data.data[k].shape[-1] for k in ("observations", "actions")]
        self.agent = create_agent(
            *dims,
            config["agent"],
            rngs=self.engine.jax,
            batch_size=data["batch_size"],
        )
        self.config = {**config, "output_dir": str(out / name)}
        if resume:
            self._resume(out, extend)
        else:
            self.session = allocate_session(self.config, mode="train")
            self.config["output_dir"] = str(self.session)
        write_json(self.session / "dataset.json", self.identity)
        self.logger = Logger(self.session, self.config)

    def _resume(self, out, extend):
        runs = sorted(p for p in out.glob(f"{self.name}-*") if p.is_dir())
        if len(runs) != 1:
            raise ValueError(f"Expected one run of {self.name} in {out}, got {runs}")
        paths = list(runs[0].glob("**/checkpoint.msgpack"))
        if not paths:
            raise ValueError(f"{runs[0]} has no checkpoint to resume")
        payloads = {p: read_checkpoint(p) for p in paths}
        states = {p: json.loads(v["run_state"]) for p, v in payloads.items()}
        path = max(paths, key=lambda p: states[p]["step"])
        saved = states[path]
        self.config["output_dir"] = saved["config"]["output_dir"]
        # Evaluation is external to a sweep, so its settings may change.
        before = upgrade_saved_config(saved["config"])
        if extend:
            before["train"] = extended_schedule(before["train"], self.config["train"])
        changed = [
            key
            for key in ("seed", "agent", "data", "train", "init")
            if before[key] != self.config[key]
        ]
        if changed or saved["dataset_identity"] != self.identity:
            raise ValueError(f"{path}: {changed or 'dataset'} changed since saving")
        restore_checkpoint(path, agent=self.agent, payload=payloads[path])
        self.engine.restore_numpy(saved["training_engine"])
        self.session = allocate_session(
            self.config,
            mode="resume",
            checkpoint=path,
            checkpoint_sha256=payloads[path]["checkpoint_sha256"],
            allow_code_change=True,
        )

    def indices(self, count):
        """[count, 3+, B] (state, value goal, actor goal, *extra_goals) rows, in sampler order."""
        n = self.config["data"]["batch_size"]
        plan = np.stack(
            [np.stack(self.data.sample_indices(n)) for _ in range(count)]
        ).astype(np.int32)
        plan[:, 1:] += 1  # compact layout: the next observation is one row on
        return plan

    def save(self, name, environment):
        save_checkpoint(
            self.session / name,
            agent=self.agent,
            run_state=checkpoint_metadata(
                self.agent, self.config, self.engine, self.identity, environment
            ),
        )


def gather(arrays, plan, chunk_length, extra_goals):
    s, g, w, *extra = plan
    offsets = jnp.arange(chunk_length)
    batch = {
        "observations": arrays["observations"][s],
        "action_chunks": arrays["actions"][s[:, None] + offsets],
        "value_goals": arrays["observations"][g],
        "actor_goals": arrays["observations"][w],
    }
    for name, rows in zip(extra_goals, extra):
        batch[name] = arrays["observations"][rows]
    return batch


@functools.partial(
    jax.jit,
    static_argnames=("graph", "chunk_length", "adamw", "extra"),
    donate_argnums=1,
)
def train_chunk(graph, states, scalars, arrays, plans, *, chunk_length, adamw, extra):
    learning_rate, max_grad_norm = adamw

    def one(state, values, batch):
        agent = nnx.merge(graph, state)
        agent.representation_optimizer.tx = transform(
            learning_rate, values["weight_decay"], max_grad_norm
        )
        metrics, finite = with_scalars(agent, values).train_step(batch, "joint")
        with_scalars(agent, dict.fromkeys(SCALARS, 0.0))
        return nnx.state(agent), (metrics, finite)

    def body(states, plan):
        batches = [gather(a, p, chunk_length, extra) for a, p in zip(arrays, plan)]
        batch = jax.tree.map(lambda *x: jnp.stack(x), *batches)
        return jax.vmap(one)(states, scalars, batch)

    states, (metrics, finite) = jax.lax.scan(body, states, plans)
    return states, jax.tree.map(lambda x: x[-1], metrics), finite.all(0)


@functools.partial(jax.jit, static_argnames="graph")
def validate(graph, state, values, batch, key, horizons):
    agent = with_scalars(nnx.merge(graph, state), values)
    return CVAEAgent.validation_metrics.__wrapped__(agent, batch, key, horizons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--log-interval", type=int, default=10000)
    parser.add_argument("--eval-interval", type=int, default=100000)
    parser.add_argument("--save-interval", type=int, default=50000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--extend", action="store_true", help="let --resume raise the total step count"
    )
    args = parser.parse_args()
    if args.extend and not args.resume:
        raise ValueError("--extend requires --resume")
    intervals = (args.log_interval, args.eval_interval, args.save_interval)
    if any(n < 100 or n % 100 for n in (args.steps, *intervals)):
        raise ValueError("Steps and intervals must be multiples of 100")

    members, arrays = [], {}
    for line in args.jobs.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, config, *overrides = line.split()
        overrides += [
            "logging.backend=console",
            f"train.stages=[{{name: joint, steps: {args.steps}}}]",
            f"train.log_interval={args.log_interval}",
            f"train.eval_interval={args.eval_interval}",
            f"train.save_interval={args.save_interval}",
        ]
        config = load_config(config_path(config), overrides)
        members.append(Member(name, config, args.out, arrays, args.resume, args.extend))
        print("loaded", members[-1].session, flush=True)
    environment = provenance()
    scalars = {
        k: jnp.array([m.config["agent"][k] for m in members], jnp.float32)
        for k in TRACED
    }
    shared = members[0].config["agent"]
    adamw = (shared["learning_rate"], shared["max_grad_norm"])
    chunk_length = members[0].config["agent"]["chunk_length"]
    # Graph definitions hold optimizer closures, which never compare equal; the
    # agent settings and array shapes determine everything else.
    static = [
        {k: v for k, v in m.config["agent"].items() if k not in TRACED} for m in members
    ]
    # These terms are compiled in or out for all members together.
    switches = {
        (
            m.config["agent"]["goal_corruption"] > 0,
            m.config["agent"]["goal_consistency"] > 0,
            any(m.config["agent"][f"{k}_goal_noise"] for k in ("critic", "policy")),
            any(m.config["agent"][k] for k in SHORTCUT),
        )
        for m in members
    }
    if len({m.data.extra_goals for m in members}) > 1:
        raise ValueError("Members differ in their optional goal rows")
    batch_sizes = {m.config["data"]["batch_size"] for m in members}
    if any(s != static[0] for s in static) or len(batch_sizes) > 1 or len(switches) > 1:
        raise ValueError("Members differ in architecture or a static setting")
    first = {int(m.agent.step[...]) for m in members}
    if len(first) > 1:
        raise ValueError(f"Members stopped at different steps: {first}")
    first = first.pop()
    states = []
    for m in members:
        m.agent._initialize_actor("joint")
        with_scalars(m.agent, dict.fromkeys(SCALARS, 0.0))
        graph, state = nnx.split(m.agent)
        states.append(state)
    graph = nnx.graphdef(members[0].agent)
    states = jax.tree.map(lambda *x: jnp.stack(x), *states)
    device = [m.arrays for m in members]

    def unstack():
        for i, m in enumerate(members):
            nnx.update(m.agent, jax.tree.map(lambda x, i=i: x[i], states))

    # One plan is prepared ahead on a worker thread while the device trains.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as pool:
        plan = lambda: np.stack([m.indices(100) for m in members], 1)
        pending, started = pool.submit(plan), perf_counter()
        for step in range(first + 100, args.steps + 1, 100):
            plans = pending.result()
            snapshot = step % args.eval_interval == 0 or step == args.steps
            boundary = snapshot or step % args.save_interval == 0
            if not boundary:
                # Checkpoints store sampler state: never sample past a boundary.
                pending = pool.submit(plan)
            states, metrics, finite = train_chunk(
                graph,
                states,
                scalars,
                device,
                plans,
                chunk_length=chunk_length,
                adamw=adamw,
                extra=members[0].data.extra_goals,
            )
            if step % 1000 == 0 and not bool(finite.all()):
                raise FloatingPointError(f"Nonfinite update near {step}: {finite}")
            if step % args.log_interval == 0 or step == first + 100:
                metrics = jax.device_get(metrics)
                elapsed, started = perf_counter() - started, perf_counter()
                for i, m in enumerate(members):
                    size = m.config["data"]["batch_size"]
                    pick = lambda x, i=i: x[i]
                    values = validate(
                        graph,
                        jax.tree.map(pick, states),
                        jax.tree.map(pick, scalars),
                        m.val.sample(size),
                        m.evaluation.task_key(0),
                        horizon_batches(m.val, size),
                    )
                    values |= {k: v[i] for k, v in metrics.items()}
                    values["time/update_seconds"] = elapsed / min(
                        step - first, args.log_interval
                    )
                    m.logger.log(values, step=step)
                if step == first + 100:
                    print("ready", flush=True)  # compiled: another job may start
            if boundary:
                if not bool(finite.all()):
                    raise FloatingPointError(f"Nonfinite update at {step}: {finite}")
                unstack()
                for m in members:
                    with_scalars(m.agent, m.config["agent"])
                    if snapshot:
                        m.save(f"snapshot-{step}.msgpack", environment)
                    m.save("checkpoint.msgpack", environment)
                    done = step == args.steps
                    write_json(
                        m.session / "status.json",
                        {"status": "completed" if done else "running", "step": step},
                    )
                if step < args.steps:
                    pending = pool.submit(plan)
    for m in members:
        m.logger.close()


if __name__ == "__main__":
    main()
