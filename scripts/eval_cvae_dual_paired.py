"""Paired independent re-evaluation for single- or dual-space multi-head CVAE checkpoints.

Dynamically reads `execution_length` from the checkpoint config (`1` for
antmaze, `5` for manipulation), evaluates available priors (`prior_latent`
and/or `prior_action`, including `sample/8`), evaluates all actor heads at
`sample/1` and `mean/1`, and supports tiered `sample/8` / `mean/8` evaluation
on selected snapshots without modifying the source training session.
"""

import argparse
import json
import math
import time
from pathlib import Path

import jax

from craft.agents import create_agent
from craft.config import upgrade_saved_config, validate_config
from craft.envs.factory import make_env
from craft.evaluators.rollout import evaluate_rollouts
from craft.utils.checkpoint import read_checkpoint, restore_checkpoint
from craft.utils.random import make_random_engines
from craft.utils.runs import file_hash, provenance, write_json

DEFAULT_SAMPLE8_HEADS = (
    "actor",
    "head:lat_fix_0p1",
    "head:lat_fix_1p0",
    "head:act_adapt_hi",
    "head:act_fix_0p1",
    "head:act_fix_1p0",
)


class RecordedEnv:
    """Capture episode seeds and the evaluator's max-success criterion."""

    def __init__(self, env):
        self.env = env
        self.episodes = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *, seed, options):
        observation, info = self.env.reset(seed=seed, options=options)
        self.episodes.append(
            {"task_id": options["task_id"], "seed": seed, "success": 0.0}
        )
        return observation, info

    def step(self, action):
        result = self.env.step(action)
        episode = self.episodes[-1]
        episode["success"] = max(episode["success"], float(result[-1]["success"]))
        return result


def prior_sources_for_agent(agent):
    if getattr(agent, "has_dual_prior", False):
        return ("prior_latent", "prior_action")
    return (f"prior_{agent.prior.output_space}",)


def build_modes(
    dataset_name,
    step,
    agent,
    *,
    include_prior=True,
    auto_tier=False,
    sample8_heads=None,
    mean8_heads=None,
    mean8_all=False,
    only_sources=None,
):
    actor_sources = ["actor", *(f"head:{name}" for name in agent.extra_actor_names)]
    available_actors = set(actor_sources)
    prior_sources = list(prior_sources_for_agent(agent)) if include_prior else []
    available_all = available_actors | set(prior_sources)

    if only_sources is not None:
        unknown = [src for src in only_sources if src not in available_all]
        if unknown:
            raise ValueError(
                f"Unknown source(s) {unknown}; available: {sorted(available_all)}"
            )
        allowed = set(only_sources)
        actor_sources = [src for src in actor_sources if src in allowed]
        prior_sources = [src for src in prior_sources if src in allowed]

    modes = []
    seen = set()

    def add(source, latent, candidates):
        item = (source, latent, candidates)
        if item not in seen:
            seen.add(item)
            modes.append(item)

    for source in actor_sources:
        add(source, "sample", 1)
        add(source, "mean", 1)

    for source in prior_sources:
        add(source, "sample", 1)
        add(source, "mean", 1)
        add(source, "sample", 8)

    selected_sample8 = []
    auto_sample8 = (auto_tier and step in (100000, 300000)) or (
        sample8_heads == "auto"
    )
    if auto_sample8:
        selected_auto = [src for src in DEFAULT_SAMPLE8_HEADS if src in actor_sources]
        skipped_auto = [
            src for src in DEFAULT_SAMPLE8_HEADS if src not in available_actors
        ]
        print(
            f"[auto-sample8] selected={selected_auto} skipped_missing={skipped_auto}",
            flush=True,
        )
        selected_sample8.extend(selected_auto)
    if sample8_heads and sample8_heads != "auto":
        for src in sample8_heads:
            if src not in available_actors:
                raise ValueError(
                    f"--sample8-heads source {src!r} not in {sorted(available_actors)}"
                )
            if src in actor_sources:
                selected_sample8.append(src)
    for source in selected_sample8:
        add(source, "sample", 8)

    selected_mean8 = []
    if mean8_all or (
        auto_tier and step == 300000 and dataset_name.startswith("puzzle-4x4-")
    ):
        selected_mean8.extend(actor_sources)
    if mean8_heads:
        for src in mean8_heads:
            if src not in available_actors:
                raise ValueError(
                    f"--mean8-heads source {src!r} not in {sorted(available_actors)}"
                )
            if src in actor_sources:
                selected_mean8.append(src)
    for source in selected_mean8:
        add(source, "mean", 8)

    return modes


def _parse_csv(raw):
    if raw is None:
        return None
    if raw == "auto":
        return "auto"
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


def evaluate(
    checkpoint,
    destination,
    episodes,
    *,
    skip_prior=False,
    auto_tier=False,
    sample8_heads=None,
    mean8_heads=None,
    mean8_all=False,
    only_sources=None,
    execution_length=None,
    eval_seed=None,
):
    checkpoint, destination = checkpoint.resolve(), destination.resolve()
    if destination == checkpoint.parent or checkpoint.parent in destination.parents:
        raise ValueError("Evaluation output must be outside the source training session")
    if destination.exists():
        raise FileExistsError(destination)

    payload = read_checkpoint(checkpoint)
    saved = json.loads(payload["run_state"])
    config = upgrade_saved_config(saved["config"])
    validate_config(config)
    agent_config = config["agent"]
    if agent_config["method"] != "cvae":
        raise ValueError(
            f"Expected a CVAE checkpoint, got method={agent_config['method']!r}"
        )

    chunk_length = int(agent_config["chunk_length"])
    resolved_exec_len = (
        int(config["evaluation"]["execution_length"])
        if execution_length is None
        else int(execution_length)
    )
    if not 1 <= resolved_exec_len <= chunk_length:
        raise ValueError(
            f"execution_length={resolved_exec_len} must be in [1, {chunk_length}]"
        )

    training, _ = make_random_engines(config["seed"])
    agent = create_agent(
        *saved["dimensions"],
        agent_config,
        rngs=training.jax,
        batch_size=config["data"]["batch_size"],
    )
    restore_checkpoint(checkpoint, agent=agent, payload=payload)
    if int(agent.step[...]) != saved["step"]:
        raise ValueError("Checkpoint metadata and agent step disagree")

    name = config["data"]["name"]
    seed_for_eval = config["seed"] if eval_seed is None else int(eval_seed)
    modes = build_modes(
        name,
        saved["step"],
        agent,
        include_prior=not skip_prior,
        auto_tier=auto_tier,
        sample8_heads=sample8_heads,
        mean8_heads=mean8_heads,
        mean8_all=mean8_all,
        only_sources=only_sources,
    )
    if not modes:
        raise ValueError("No evaluation modes selected")

    head_spaces = {
        "actor": agent.actor.output_space,
        **{
            f"head:{head}": agent.extra_actors[head].output_space
            for head in agent.extra_actor_names
        },
    }

    def finite_or_none(value: float):
        return value if math.isfinite(value) else None

    head_log_alphas = {
        "actor": finite_or_none(float(agent.alpha.value[...])),
        **{
            f"head:{head}": finite_or_none(
                float(agent.extra_alphas[head].value[...])
            )
            for head in agent.extra_actor_names
        },
    }
    head_alphas = {
        "actor": finite_or_none(float(agent.alpha())),
        **{
            f"head:{head}": finite_or_none(float(agent.extra_alphas[head]()))
            for head in agent.extra_actor_names
        },
    }
    head_rejected_steps = {
        f"head:{head}": int(agent.extra_rejected_steps[head][...])
        for head in agent.extra_actor_names
    }

    results = {}
    ref_engine = None
    task_ids = None
    total_start = time.monotonic()

    for source, latent, candidates in modes:
        label = f"{source}:{latent}/{candidates}"
        _, engine = make_random_engines(config["seed"], evaluation_seed=seed_for_eval)
        ref_engine = engine
        env = RecordedEnv(make_env(name))
        try:
            dimensions = [env.observation_space.shape[0], env.action_space.shape[0]]
            num_tasks = len(env.unwrapped.task_infos)
            if dimensions != saved["dimensions"]:
                raise ValueError("Checkpoint/environment dimensions differ")
            task_ids = tuple(range(1, num_tasks + 1))
            start = time.monotonic()
            metrics = evaluate_rollouts(
                agent.policy(source, latent, candidates),
                env,
                engine=engine,
                episodes=episodes,
                execution_length=resolved_exec_len,
                task_ids=task_ids,
            )
            elapsed = time.monotonic() - start
            results[label] = {
                "source": source,
                "latent": latent,
                "candidates": candidates,
                "metrics": metrics,
                "episodes": [
                    {**row, "episode": index % episodes}
                    for index, row in enumerate(env.episodes)
                ],
                "seconds": elapsed,
            }
            print(
                f"{name} step={saved['step']} exec={resolved_exec_len} {label} "
                f"({episodes} ep/goal): "
                f"overall={metrics['evaluation/overall_success']:.4f} "
                f"({elapsed:.1f}s)",
                flush=True,
            )
        finally:
            env.close()

    destination.mkdir(parents=True, exist_ok=False)
    write_json(
        destination / "result.json",
        {
            "dataset": name,
            "step": saved["step"],
            "seed": config["seed"],
            "eval_seed": ref_engine.seed,
            "actor_output": agent_config["actor_output"],
            "has_dual_prior": bool(getattr(agent, "has_dual_prior", False)),
            "kl_weight": agent_config["kl_weight"],
            "target_kl": agent_config["target_kl"],
            "initial_alpha": agent_config["initial_alpha"],
            "alpha_learning_rate": agent_config["alpha_learning_rate"],
            "max_alpha": agent_config["max_alpha"],
            "policy_width": agent_config["policy_width"],
            "policy_depth": agent_config["policy_depth"],
            "action_policy_width": agent_config["action_policy_width"],
            "action_policy_depth": agent_config["action_policy_depth"],
            "extra_actors": agent_config["extra_actors"],
            "head_spaces": head_spaces,
            "head_log_alphas": head_log_alphas,
            "head_alphas": head_alphas,
            "head_rejected_steps": head_rejected_steps,
            "decoder_batch_size": agent_config["decoder_batch_size"],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": payload["checkpoint_sha256"],
            "evaluator_sha256": file_hash(__file__),
            "task_keys": {
                task: jax.random.key_data(ref_engine.task_key(task)).tolist()
                for task in task_ids
            },
            "episodes_per_task": episodes,
            "chunk_length": chunk_length,
            "execution_length": resolved_exec_len,
            "total_seconds": time.monotonic() - total_start,
            "modes": results,
            "environment": provenance(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, choices=(1, 10, 50), default=50)
    parser.add_argument("--skip-prior", action="store_true")
    parser.add_argument("--auto-tier", action="store_true")
    parser.add_argument("--sample8-heads", type=str, default=None)
    parser.add_argument("--mean8-heads", type=str, default=None)
    parser.add_argument("--mean8-all", action="store_true")
    parser.add_argument("--only-sources", type=str, default=None)
    parser.add_argument("--execution-length", type=int, default=None)
    parser.add_argument("--eval-seed", type=int, default=None)
    args = parser.parse_args()
    evaluate(
        args.checkpoint,
        args.output_dir,
        args.episodes,
        skip_prior=args.skip_prior,
        auto_tier=args.auto_tier,
        sample8_heads=_parse_csv(args.sample8_heads),
        mean8_heads=_parse_csv(args.mean8_heads),
        mean8_all=args.mean8_all,
        only_sources=_parse_csv(args.only_sources),
        execution_length=args.execution_length,
        eval_seed=args.eval_seed,
    )
