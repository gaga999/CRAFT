"""Experiment assembly; session-local services keep source runs immutable."""

import json
from math import gcd
from pathlib import Path

from flax import nnx

from craft.agents import create_agent
from craft.config import upgrade_saved_config, validate_config
from craft.data.offline import OfflineDataset, synthetic_dataset
from craft.envs.factory import make_env, make_env_and_datasets
from craft.evaluators.rollout import evaluate_rollouts
from craft.models.cvae import GaussianPolicy
from craft.trainers.offline import train_offline
from craft.utils.checkpoint import (
    load_modules,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from craft.utils.logging import Logger
from craft.utils.random import make_random_engines
from craft.utils.runs import allocate_session, provenance, write_json

# `data` keys passed through to `OfflineDataset`.
SAMPLING = (
    "far_fraction",
    "far_discount",
    "anchors_per_episode",
    "actor_near_fraction",
    "actor_near_discount",
    "goal_neighbor_steps",
    "guidance_goal_steps",
)


def action_prior_metadata(payload, config):
    """Check the actor_experiment tanh-Gaussian contract before creating a run."""
    source = json.loads(payload["run_state"])
    model = source["config"]["agent"]
    if (
        model.get("method") != "cvae"
        or model.get("actor_output") != "action"
        or model.get("policy_inputs") != []
        or model.get("goal_start", 0) != 0
        or model["chunk_length"] != config["agent"]["chunk_length"]
        or source["config"]["data"]["name"] != config["data"]["name"]
    ):
        raise ValueError(
            "init.prior_checkpoint requires a matching action CVAE with raw states and goals, no policy_inputs and the same chunk_length"
        )
    if (
        int(payload["agent"].get("prior_optimizer", {}).get("step", 0)) < 1
        or source["step"] != int(payload["agent"]["step"])
        or source["step"] < 1
    ):
        raise ValueError("Expected a trained prior and matching checkpoint step")
    return {
        "path": config["init"]["prior_checkpoint"],
        "sha256": payload["checkpoint_sha256"],
        "source_step": source["step"],
        "policy_width": model["policy_width"],
        "policy_depth": model["policy_depth"],
    }


def checkpoint_metadata(
    agent, config, training_engine, identity, environment, prior=None
):
    return {
        "step": int(agent.step[...]),
        "config": config,
        "action_prior": prior,
        "dimensions": [agent.observation_dim, agent.action_dim],
        "dataset_identity": identity,
        "training_engine": training_engine.numpy_state(),
        "source_sha256": environment["source_sha256"],
    }


# Agent settings that define a representation's forward pass. A copied
# representation must keep them, including those (similarity scale cap, mixer
# layout) that parameter shapes alone do not reveal.
REPRESENTATION_KEYS = (
    "chunk_length",
    "action_encoder_width",
    "action_encoder_depth",
    "exchange_every",
    "latent_dim",
    "state_encoder_width",
    "state_encoder_depth",
    "goal_encoder_width",
    "goal_encoder_depth",
    "head_width",
    "head_depth",
    "embedding_dim",
    "decoder_width",
    "decoder_depth",
    "similarity",
    "max_scale",
)


# Goal distances (steps) for critic/auc_<k>; offsets longer than every episode
# are skipped. 500 and 1000 cover maze navigation goals.
CRITIC_HORIZONS = (5, 20, 50, 100, 200, 500, 1000)


def horizon_batches(dataset, batch_size):
    batches = {k: dataset.sample_at_offset(batch_size, k) for k in CRITIC_HORIZONS}
    return {k: b for k, b in batches.items() if b is not None}


def check_restore(config, saved, *, evaluate):
    saved_config = upgrade_saved_config(saved["config"])
    fields = (
        ("seed", "agent", "data", "train", "output_dir") if evaluate else tuple(config)
    )

    def contract(value, key):
        if key == "data":
            return {
                k: v
                for k, v in value.items()
                if k not in ("workers", "prefetch_batches", "device_prefetch")
            }
        return value

    if any(
        contract(config[key], key) != contract(saved_config[key], key) for key in fields
    ):
        raise ValueError(
            "Checkpoint/config mismatch; resume needs its original configuration except data prefetch settings, evaluation may also change evaluation/logging settings"
        )
    total = sum(s["steps"] for s in saved_config["train"]["stages"])
    if type(saved["step"]) is not int or not 0 <= saved["step"] <= total:
        raise ValueError("Checkpoint step is outside its training schedule")


def run_experiment(
    config,
    *,
    checkpoint=None,
    evaluate=False,
    max_steps=None,
    destination=None,
    allow_code_change=False,
):
    validate_config(config)
    if not evaluate and config["data"]["path"] is not None:
        path = Path(config["data"]["path"])
        if not path.is_file() or not path.with_name(path.stem + "-val.npz").is_file():
            raise ValueError(
                "Custom dataset requires training and matching -val.npz files"
            )
    if evaluate and (checkpoint is None or config["data"]["synthetic"]):
        raise ValueError("Evaluation requires a checkpoint and real environment")
    if max_steps is not None and (
        type(max_steps) is not int or max_steps < 1 or evaluate
    ):
        raise ValueError("--steps must be positive and is training-only")
    environment = provenance()
    saved = None
    if checkpoint is not None:
        payload = read_checkpoint(checkpoint)
        saved = json.loads(payload["run_state"])
        check_restore(config, saved, evaluate=evaluate)
        if (
            not evaluate
            and saved["source_sha256"] != environment["source_sha256"]
            and not allow_code_change
        ):
            raise ValueError(
                "Training code changed since checkpoint; inspect changes and explicitly pass --allow-code-change to resume"
            )
    elif allow_code_change:
        raise ValueError("--allow-code-change requires a resume checkpoint")
    if not evaluate and destination is not None:
        raise ValueError(
            "--output-dir is evaluation-only; use output_dir=... for new training"
        )
    training_engine, evaluation_engine = make_random_engines(config["seed"])
    env = logger = session = agent = data = val = None
    identity = None
    initial = None
    if saved is None and not evaluate and config["init"]["checkpoint"] is not None:
        initial = read_checkpoint(config["init"]["checkpoint"])
    prior = prior_payload = None
    if config["init"]["prior_checkpoint"] is not None:
        if saved is None:
            prior_payload = read_checkpoint(config["init"]["prior_checkpoint"])
            prior = action_prior_metadata(prior_payload, config)
        else:
            prior = saved["action_prior"]
    try:
        if evaluate:
            env = make_env(config["data"]["name"])
            observation_dim, action_dim = saved["dimensions"]
            if env.observation_space.shape != (
                observation_dim,
            ) or env.action_space.shape != (action_dim,):
                raise ValueError("Checkpoint/environment dimensions differ")
        else:
            sampling = {k: config["data"][k] for k in SAMPLING}
            if config["data"]["synthetic"]:
                data = OfflineDataset(
                    synthetic_dataset(rng=training_engine.numpy("synthetic")),
                    config["agent"]["chunk_length"],
                    config["data"]["discount"],
                    rng=training_engine.numpy("data"),
                    **sampling,
                )
            else:
                env, data, val = make_env_and_datasets(
                    config["data"]["name"],
                    chunk_length=config["agent"]["chunk_length"],
                    rng=training_engine.numpy("data"),
                    validation_rng=training_engine.numpy("validation"),
                    discount=config["data"]["discount"],
                    dataset_dir=config["data"]["directory"],
                    dataset_path=config["data"]["path"],
                    **sampling,
                )
            observation_dim = data.data["observations"].shape[-1]
            action_dim = data.data["actions"].shape[-1]
            identity = {
                "train": data.fingerprint(),
                "validation": None if val is None else val.fingerprint(),
            }
            if saved is not None and (
                identity != saved["dataset_identity"]
                or [observation_dim, action_dim] != saved["dimensions"]
            ):
                raise ValueError("Dataset contents/dimensions changed since checkpoint")
        if env is not None:
            available = len(env.unwrapped.task_infos)
            if any(task > available for task in config["evaluation"]["task_ids"]):
                raise ValueError("evaluation.task_ids exceeds environment task count")
        agent = create_agent(
            observation_dim,
            action_dim,
            config["agent"],
            rngs=training_engine.jax,
            batch_size=config["data"]["batch_size"],
        )
        if prior is not None:
            # Independent template RNG. Full restores use the embedded prior
            # even if the original pretraining file has since moved.
            agent.prior = GaussianPolicy(
                observation_dim,
                0,
                {
                    **prior,
                    "goal_start": 0,
                    "chunk_length": config["agent"]["chunk_length"],
                },
                action_dim=action_dim,
                rngs=nnx.clone(training_engine.jax),
            )
            if prior_payload is not None:
                meta = json.loads(prior_payload["run_state"])
                if (
                    meta["dimensions"] != [observation_dim, action_dim]
                    or meta["dataset_identity"] != identity
                ):
                    raise ValueError(
                        "Action prior dataset contents or dimensions differ"
                    )
                load_modules(prior_payload, agent=agent, modules=["prior"])
                del prior_payload
        if initial is not None:
            source = json.loads(initial["run_state"])
            if source.get("dimensions") != [observation_dim, action_dim] or (
                source.get("dataset_identity") != identity
            ):
                raise ValueError(
                    "init.checkpoint was trained on a different dataset or dimensions"
                )
            source_agent = upgrade_saved_config(source["config"])["agent"]
            if source_agent["method"] != config["agent"]["method"]:
                raise ValueError(
                    f"init.checkpoint is a {source_agent['method']!r} run but agent.method is {config['agent']['method']!r}; their modules differ"
                )
            differs = [
                key
                for key in REPRESENTATION_KEYS
                if source_agent.get(key) != config["agent"][key]
            ]
            if "representation" in config["init"]["modules"] and differs:
                raise ValueError(
                    f"init.checkpoint representation was built with different agent settings {differs}; copy them from the source run's config"
                )
            if (
                config["agent"]["method"] == "craft"
                and "actor" in config["init"]["modules"]
                and source_agent["actor_output"] != config["agent"]["actor_output"]
            ):
                raise ValueError(
                    f"init.checkpoint has a {source_agent['actor_output']!r}-output actor but agent.actor_output is {config['agent']['actor_output']!r}; use init.modules=[representation]"
                )
            load_modules(initial, agent=agent, modules=config["init"]["modules"])
            if (
                config["agent"]["method"] == "cvae"
                and "actor" in config["init"]["modules"]
            ):
                # A copied actor must not be overwritten by the prior copy.
                agent.actor_initialized[...] = True
        if saved is None:
            # Fresh sessions are allocated only after data, model and
            # initialization checks pass, so failed setup writes nothing.
            config = dict(config)
            initialization = {}
            if initial is not None:
                initialization = {
                    "path": config["init"]["checkpoint"],
                    "sha256": initial["checkpoint_sha256"],
                    "modules": config["init"]["modules"],
                    "source_step": source["step"],
                }
            if prior is not None:
                initialization["action_prior"] = prior
            session = allocate_session(
                config,
                mode="train",
                initialization=initialization or None,
            )
            config["output_dir"] = str(session)
        else:
            restored = restore_checkpoint(checkpoint, agent=agent, payload=payload)
            if restored != saved or int(agent.step[...]) != saved["step"]:
                raise ValueError("Checkpoint metadata and agent step disagree")
            if not evaluate:
                training_engine.restore_numpy(saved["training_engine"])
            session = allocate_session(
                config,
                mode="evaluate" if evaluate else "resume",
                checkpoint=checkpoint,
                destination=destination,
                allow_code_change=allow_code_change,
                checkpoint_sha256=payload["checkpoint_sha256"],
            )
        write_json(
            session / "dataset.json",
            identity if identity is not None else saved["dataset_identity"],
        )
        logger = Logger(session, config)

        def evaluation_metrics():
            options = dict(config["evaluation"])
            selection = [options.pop(k) for k in ("policy", "latent", "candidates")]
            policy = agent.policy(*selection)
            return evaluate_rollouts(policy, env, engine=evaluation_engine, **options)

        if evaluate:
            logger.log(evaluation_metrics(), step=saved["step"])
            write_json(
                session / "status.json", {"status": "completed", "step": saved["step"]}
            )
            return session

        def save():
            save_checkpoint(
                session / "checkpoint.msgpack",
                agent=agent,
                run_state=checkpoint_metadata(
                    agent, config, training_engine, identity, environment, prior
                ),
            )

        def on_step(step, stage, metrics):
            # One merged log per step avoids W&B dropping same-step evaluation.
            metrics = dict(metrics)
            log_due = step % config["train"]["log_interval"] == 0
            eval_due = env is not None and step % config["train"]["eval_interval"] == 0
            if log_due and val is not None:
                metrics.update(
                    agent.validation_metrics(
                        val.sample(config["data"]["batch_size"]),
                        evaluation_engine.task_key(0),
                        horizon_batches(val, config["data"]["batch_size"]),
                    )
                )
            if eval_due:
                metrics.update(evaluation_metrics())
            if log_due or eval_due:
                logger.log(metrics, step=step)
            if step % config["train"]["save_interval"] == 0:
                save()

        try:
            train_offline(
                agent,
                data,
                config["train"]["stages"],
                batch_size=config["data"]["batch_size"],
                max_steps=max_steps,
                on_step=on_step,
                workers=config["data"]["workers"],
                prefetch_batches=config["data"]["prefetch_batches"],
                device_prefetch=config["data"]["device_prefetch"],
                # Every log/eval/save step is a chunk end, so callbacks are unchanged.
                steps_per_call=min(
                    100,
                    gcd(
                        config["train"]["log_interval"],
                        config["train"]["eval_interval"],
                        config["train"]["save_interval"],
                    ),
                ),
            )
        except KeyboardInterrupt:
            save()
            write_json(
                session / "status.json",
                {"status": "interrupted", "step": int(agent.step[...])},
            )
            raise
        save()
        status = (
            "completed"
            if int(agent.step[...])
            == sum(stage["steps"] for stage in config["train"]["stages"])
            else "stopped"
        )
        write_json(
            session / "status.json", {"status": status, "step": int(agent.step[...])}
        )
        return session
    except KeyboardInterrupt:
        if session is not None:
            write_json(
                session / "status.json",
                {
                    "status": "interrupted",
                    "step": 0 if agent is None else int(agent.step[...]),
                },
            )
        raise
    except Exception as exc:
        if session is not None:
            write_json(
                session / "status.json",
                {
                    "status": "failed",
                    "step": 0 if agent is None else int(agent.step[...]),
                    "error": str(exc),
                },
            )
        raise
    finally:
        try:
            if logger is not None:
                logger.close()
        finally:
            if env is not None:
                env.close()
