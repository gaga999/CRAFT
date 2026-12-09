"""Online run assembly and lifecycle on JaxGCRL environments.

`method: craft` trains online CRAFT; `method: crl` runs the JaxGCRL CRL
baseline (craft.baselines.crl). Both use the same environment, schedule,
evaluator, random streams and session contract as offline runs
(craft.experiments): every check runs before the session directory is
allocated; a new run never reuses a directory; resume writes a new session
under the original run; evaluation writes outside it. A checkpoint holds the
learner (CRAFT agent, or CRL's networks, optimizers and counters) and the
trainer state (env states, replay buffer, plans, keys, iteration, env steps).
"""

import json

import jax

from craft.agents.craft import CRAFTAgent
from craft.config import (
    online_schedule,
    upgrade_saved_online_config,
    validate_online_config,
)
from craft.data.replay import ChunkReplay
from craft.envs.jaxgcrl import environment_identity, make_env
from craft.evaluators.online import OnlineEvaluator
from craft.experiments import CRITIC_HORIZONS
from craft.policies.chunk import CRAFTPlan
from craft.trainers.online import OnlineTrainer
from craft.utils.checkpoint import (
    read_checkpoint,
    restore_checkpoint,
    restore_tree,
    save_checkpoint,
)
from craft.utils.logging import Logger
from craft.utils.random import make_random_engines
from craft.utils.runs import allocate_session, provenance, write_json

CHECKPOINT_KIND = "online"
# Sections an evaluation may not change (it may change evaluation/logging).
LEARNING_SECTIONS = {"craft": "agent", "crl": "crl"}


def check_online_restore(config, saved, *, evaluate):
    if saved.get("kind") != CHECKPOINT_KIND:
        raise ValueError("Not an online checkpoint")
    saved_config = upgrade_saved_online_config(saved["config"])
    fields = (
        (
            "mode",
            "method",
            "seed",
            LEARNING_SECTIONS[config["method"]],
            "env",
            "replay",
            "collection",
            "train",
            "output_dir",
        )
        if evaluate
        else tuple(config)
    )
    if any(config[key] != saved_config.get(key) for key in fields):
        raise ValueError(
            "Checkpoint/config mismatch; resume needs the original configuration, evaluation may change only evaluation/logging settings"
        )
    schedule = online_schedule(saved_config)
    iteration = saved["iteration"]
    if (
        type(iteration) is not int
        or not 0 <= iteration <= schedule["iterations"]
        or saved["env_steps"] != iteration * schedule["steps_per_iteration"]
    ):
        raise ValueError("Checkpoint position is outside its online schedule")


class CRAFTRun:
    """Online CRAFT: agent, chunk replay, trainer and held-out diagnostics."""

    streams = ("environment", "collection", "replay")

    def __init__(self, config, env, spec, training_engine, *, evaluate):
        self.config, self.spec = config, spec
        self.agent = CRAFTAgent.create(
            spec.state_dim,
            spec.action_dim,
            config["agent"],
            rngs=training_engine.jax,
            batch_size=config["replay"]["batch_size"],
            goal_dim=spec.goal_dim,
        )
        self.execution_length = config["evaluation"]["execution_length"]
        self.trainer = None
        if not evaluate:
            self.replay = ChunkReplay(
                capacity=config["replay"]["capacity"],
                num_envs=config["env"]["num_envs"],
                validation_envs=config["env"]["validation_envs"],
                chunk_length=config["agent"]["chunk_length"],
                discount=config["replay"]["discount"],
                state_dim=spec.state_dim,
                goal_indices=spec.goal_indices,
            )
            self.trainer = OnlineTrainer(
                self.agent,
                env,
                spec,
                self.replay,
                config,
                keys={n: training_engine.jax_stream(n) for n in self.streams},
            )

    def plan(self):
        return CRAFTPlan.split(
            self.agent.representation,
            self.agent.actor,
            self.spec.state_dim,
            self.config["agent"]["actor_inputs"],
        )

    def updates(self):
        return int(self.agent.step[...])

    def save(self, path, run_state):
        save_checkpoint(
            path, agent=self.agent, trainer=self.trainer.state, run_state=run_state
        )

    def restore(self, checkpoint, payload, saved):
        restored = restore_checkpoint(checkpoint, agent=self.agent, payload=payload)
        if restored != saved:
            raise ValueError("Checkpoint metadata and agent state disagree")
        if self.trainer is not None:
            self.trainer.state = restore_tree(self.trainer.state, payload["trainer"])

    def diagnostics(self, key_root):
        """Held-out-env metrics `env_steps -> dict`, or None without held-out envs."""
        if not self.config["env"]["validation_envs"]:
            return None
        replay, agent = self.replay, self.agent
        sample = jax.jit(replay.sample, static_argnums=(2, 3))
        sample_offset = jax.jit(replay.sample_at_offset, static_argnums=(2, 3, 4))
        batch_size = self.config["replay"]["batch_size"]

        def metrics(env_steps):
            key = jax.random.fold_in(key_root, env_steps)
            batch_key, noise_key, *horizon_keys = jax.random.split(
                key, 2 + len(CRITIC_HORIZONS)
            )
            state = self.trainer.state.replay
            horizons = {}
            for k, horizon_key in zip(CRITIC_HORIZONS, horizon_keys):
                batch, count = sample_offset(state, horizon_key, batch_size, k)
                if int(count) > 0:
                    horizons[k] = batch
            batch = sample(state, batch_key, batch_size, "validation")
            return agent.validation_metrics(batch, noise_key, horizons)

        return metrics


class CRLRun:
    """JaxGCRL CRL baseline: upstream networks, buffer and updates."""

    streams = ("environment", "parameters", "collection", "replay")

    def __init__(self, config, env, spec, training_engine, *, evaluate):
        from craft.baselines.crl import CRLNetworks, CRLTrainer

        self.networks = CRLNetworks(config, spec)
        self.execution_length = 1
        keys = {n: training_engine.jax_stream(n) for n in self.streams}
        self.trainer = None
        if evaluate:
            self.training = self.networks.init_from_key(keys["parameters"])
        else:
            self.trainer = CRLTrainer(self.networks, env, config, keys=keys)

    @property
    def learner(self):
        return self.training if self.trainer is None else self.trainer.state.training

    def plan(self):
        from craft.baselines.crl import CRLPlan

        return CRLPlan.of(self.networks), self.learner.actor_state.params

    def updates(self):
        return int(self.learner.gradient_steps)

    def save(self, path, run_state):
        state = self.trainer.state
        save_checkpoint(
            path,
            agent=state.training,
            trainer=state.replace(training=None),
            run_state=run_state,
        )

    def restore(self, checkpoint, payload, saved):
        training = restore_tree(self.learner, payload["agent"], "CRL learner state")
        if self.trainer is None:
            self.training = training
            return
        trainer = restore_tree(
            self.trainer.state.replace(training=None), payload["trainer"]
        )
        self.trainer.state = trainer.replace(training=training)

    def diagnostics(self, key_root):
        return None


RUNS = {"craft": CRAFTRun, "crl": CRLRun}


def run_online(
    config,
    *,
    checkpoint=None,
    evaluate=False,
    max_env_steps=None,
    destination=None,
    allow_code_change=False,
):
    validate_online_config(config)
    if evaluate and checkpoint is None:
        raise ValueError("Evaluation requires a checkpoint")
    if max_env_steps is not None and (
        type(max_env_steps) is not int or max_env_steps < 1 or evaluate
    ):
        raise ValueError("--steps must be positive and is training-only")
    if not evaluate and destination is not None:
        raise ValueError(
            "--output-dir is evaluation-only; use output_dir=... for new training"
        )
    environment = provenance()
    saved = payload = None
    if checkpoint is not None:
        payload = read_checkpoint(checkpoint)
        saved = json.loads(payload["run_state"])
        check_online_restore(config, saved, evaluate=evaluate)
        if not evaluate and "trainer" not in payload:
            raise ValueError("Online checkpoint has no trainer state to resume")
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

    training_engine, evaluation_engine = make_random_engines(config["seed"])
    env_config = config["env"]
    env, spec = make_env(env_config["name"], env_config["backend"])
    identity = environment_identity(
        env_config["name"], env_config["backend"], env_config["episode_length"], spec
    )
    dimensions = [spec.state_dim, spec.action_dim, spec.goal_dim]
    if saved is not None and (
        identity != saved["environment_identity"] or dimensions != saved["dimensions"]
    ):
        raise ValueError(
            "Environment definition or dimensions changed since checkpoint"
        )
    run = RUNS[config["method"]](config, env, spec, training_engine, evaluate=evaluate)
    trainer = run.trainer
    evaluator = OnlineEvaluator(
        env,
        spec,
        num_envs=config["evaluation"]["num_envs"],
        episode_length=env_config["episode_length"],
        execution_length=run.execution_length,
    )
    if saved is not None:
        run.restore(checkpoint, payload, saved)
        if run.updates() != saved["updates"]:
            raise ValueError("Checkpoint metadata and learner update count disagree")
        if trainer is not None and (
            int(trainer.state.iteration),
            int(trainer.state.env_steps),
        ) != (saved["iteration"], saved["env_steps"]):
            raise ValueError("Checkpoint metadata and trainer position disagree")

    logger = session = None
    try:
        if saved is None:
            config = dict(config)
            session = allocate_session(config, mode="train")
            config["output_dir"] = str(session)
        else:
            session = allocate_session(
                config,
                mode="evaluate" if evaluate else "resume",
                checkpoint=checkpoint,
                destination=destination,
                allow_code_change=allow_code_change,
                checkpoint_sha256=payload["checkpoint_sha256"],
            )
        write_json(session / "environment.json", identity)
        logger = Logger(session, config)
        # Same streams for both methods: with one seed, CRAFT and CRL see the
        # same training resets and the same evaluation goals.
        evaluation_key = evaluation_engine.jax_stream("environment")

        def evaluation_metrics(env_steps):
            # Keyed by env steps: independent of evaluation cadence and order.
            key = jax.random.fold_in(evaluation_key, env_steps)
            plan, params = run.plan()
            return evaluator(plan, params, key)

        if evaluate:
            logger.log(evaluation_metrics(saved["env_steps"]), step=saved["env_steps"])
            write_json(
                session / "status.json",
                {"status": "completed", "env_steps": saved["env_steps"]},
            )
            return session

        def status(name):
            write_json(
                session / "status.json",
                {
                    "status": name,
                    "env_steps": int(trainer.state.env_steps),
                    "updates": run.updates(),
                },
            )

        def save():
            run.save(
                session / "checkpoint.msgpack",
                {
                    "kind": CHECKPOINT_KIND,
                    "iteration": int(trainer.state.iteration),
                    "env_steps": int(trainer.state.env_steps),
                    "updates": run.updates(),
                    "config": config,
                    "dimensions": dimensions,
                    "environment_identity": identity,
                    "source_sha256": environment["source_sha256"],
                },
            )

        validation_metrics = run.diagnostics(evaluation_engine.jax_stream("replay"))
        schedule = trainer.schedule
        train = config["train"]
        last = trainer.stop_iteration(max_env_steps) * schedule["steps_per_iteration"]

        def crossed(interval, env_steps):
            previous = env_steps - schedule["steps_per_iteration"]
            return env_steps // interval > previous // interval

        def on_iteration(env_steps, metrics):
            final = env_steps >= last
            metrics = {**metrics, "progress/env_steps": env_steps}
            training = bool(metrics["progress/phase_train"])
            log_due = crossed(train["log_interval"], env_steps) or final
            if log_due and training and validation_metrics is not None:
                metrics.update(validation_metrics(env_steps))
            eval_due = crossed(train["eval_interval"], env_steps) or final
            if eval_due:
                metrics.update(evaluation_metrics(env_steps))
            if log_due or eval_due:
                logger.log(metrics, step=env_steps)
            if crossed(train["save_interval"], env_steps) and not final:
                save()  # the final state is saved once, after the loop

        status("running")
        try:
            trainer.run(max_env_steps=max_env_steps, on_iteration=on_iteration)
        except KeyboardInterrupt:
            save()
            status("interrupted")
            raise
        save()
        status(
            "completed"
            if int(trainer.state.iteration) == schedule["iterations"]
            else "stopped"
        )
        return session
    except KeyboardInterrupt:
        if session is not None:
            write_json(
                session / "status.json",
                {
                    "status": "interrupted",
                    "env_steps": 0 if trainer is None else int(trainer.state.env_steps),
                },
            )
        raise
    except Exception as exc:
        if session is not None:
            write_json(
                session / "status.json",
                {
                    "status": "failed",
                    "env_steps": 0 if trainer is None else int(trainer.state.env_steps),
                    "error": str(exc),
                },
            )
        raise
    finally:
        if logger is not None:
            logger.close()
