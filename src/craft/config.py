"""Strict experiment schema and validation before side effects."""

import math
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf


@dataclass
class AgentConfig:
    chunk_length: int = 5
    # "latent": learned action representation (action encoder, decoder,
    # reconstruction, latent noise). "none" (online only): the critic encodes
    # the raw pair [s; A] (CRL's sa_encoder) and the actor outputs actions;
    # requires actor_output=action, reconstruction_weight=0, latent_noise=0.
    action_representation: str = "latent"
    # Representation capacity, per component.
    action_encoder_width: int = 128
    action_encoder_depth: int = 4
    exchange_every: int = 2
    latent_dim: int = 8
    state_encoder_width: int = 128
    state_encoder_depth: int = 1
    goal_encoder_width: int = 128
    goal_encoder_depth: int = 2
    # action_representation "none" only; defaults mirror the goal encoder.
    state_action_encoder_width: int = 128
    state_action_encoder_depth: int = 2
    head_width: int = 128
    head_depth: int = 1
    embedding_dim: int = 128
    decoder_width: int = 128
    decoder_depth: int = 2
    # Critic score: "cosine" (t * cos + b, t <= max_scale) or "dot" (phi.psi/sqrt(D) + b).
    similarity: str = "cosine"
    max_scale: float = 30.0
    # Actor.
    actor_width: int = 256
    actor_depth: int = 3
    actor_inputs: list[str] = field(default_factory=list)
    actor_output: str = "latent"
    guidance: str = "reencoded"
    bc_weight: float = 1.0
    bc_weighting: str = "none"
    advantage_beta: float = 1.0
    advantage_max_weight: float = 100.0
    advantage_baseline: str = "actor"
    # Objectives and optimization.
    contrastive_loss_fn: str = "binary_nce"
    logsumexp_penalty_coeff: float = 0.0
    reconstruction_weight: float = 1.0
    latent_noise: float = 0.2
    learning_rate: float = 0.0003
    actor_learning_rate: float = 0.0003
    weight_decay: float = 0.01
    actor_weight_decay: float = 0.0
    max_grad_norm: float = 10.0


@dataclass
class DataConfig:
    name: str = "puzzle-3x3-noisy-v0"
    directory: str = "data/ogbench"
    path: str | None = None
    synthetic: bool = False
    batch_size: int = 256
    discount: float = 0.95
    workers: int = 2
    prefetch_batches: int = 4
    device_prefetch: int = 2


@dataclass
class StageConfig:
    name: str = "joint"
    steps: int = 1000000


@dataclass
class TrainConfig:
    stages: list[StageConfig] = field(default_factory=lambda: [StageConfig()])
    log_interval: int = 1000
    eval_interval: int = 50000
    save_interval: int = 10000


@dataclass
class EvaluationConfig:
    episodes: int = 10
    execution_length: int = 1
    task_ids: list[int] = field(default_factory=list)


@dataclass
class InitConfig:
    checkpoint: str | None = None
    modules: list[str] = field(default_factory=lambda: ["representation", "actor"])


@dataclass
class LoggingConfig:
    backend: str = "console"
    project: str = "craft"
    # W&B display name; null uses the session directory name.
    name: str | None = None


@dataclass
class ExperimentConfig:
    # `craft --config` dispatches on mode (offline | online); see load_experiment.
    mode: str = "offline"
    seed: int = 0
    output_dir: str = "runs/puzzle"
    agent: AgentConfig = field(default_factory=AgentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    init: InitConfig = field(default_factory=InitConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def finite_float(value, name, minimum=0, strict=True):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (value <= minimum if strict else value < minimum)
    ):
        raise ValueError(
            f"{name} must be finite and {'>' if strict else '>='} {minimum}"
        )


def validate_agent(config):
    expected = set(OmegaConf.to_container(OmegaConf.structured(AgentConfig)))
    if set(config) != expected:
        raise ValueError(
            f"Agent configuration keys differ: {set(config) ^ expected}. Capacity keys are per component (e.g. action_encoder_width, goal_encoder_depth)."
        )
    for key in (
        "chunk_length",
        "action_encoder_width",
        "action_encoder_depth",
        "exchange_every",
        "state_encoder_width",
        "state_encoder_depth",
        "goal_encoder_width",
        "goal_encoder_depth",
        "state_action_encoder_width",
        "state_action_encoder_depth",
        "head_width",
        "head_depth",
        "embedding_dim",
        "decoder_width",
        "decoder_depth",
        "actor_width",
        "actor_depth",
    ):
        positive_int(config[key], f"agent.{key}")
    # Normalized latents have Z-2 degrees of freedom per action token.
    positive_int(config["latent_dim"], "agent.latent_dim", 3)
    for key in ("learning_rate", "actor_learning_rate", "max_grad_norm"):
        finite_float(config[key], f"agent.{key}")
    for key in (
        "reconstruction_weight",
        "logsumexp_penalty_coeff",
        "bc_weight",
        "latent_noise",
        "weight_decay",
        "actor_weight_decay",
        "advantage_beta",
    ):
        finite_float(config[key], f"agent.{key}", strict=False)
    finite_float(config["max_scale"], "agent.max_scale", 1)
    finite_float(
        config["advantage_max_weight"], "agent.advantage_max_weight", 1, strict=False
    )
    choices = {
        "action_representation": ("latent", "none"),
        "contrastive_loss_fn": ("binary_nce", "bwd_infonce"),
        "similarity": ("cosine", "dot"),
        "actor_output": ("latent", "action"),
        "guidance": ("reencoded", "latent"),
        "bc_weighting": ("none", "advantage"),
        "advantage_baseline": ("actor", "batch"),
    }
    for key, allowed in choices.items():
        if config[key] not in allowed:
            raise ValueError(f"agent.{key} must be one of {allowed}")
    if config["actor_output"] == "action" and config["guidance"] == "latent":
        raise ValueError(
            "agent.guidance=latent scores the actor's latent, which agent.actor_output=action does not produce; use guidance=reencoded"
        )
    inputs = config["actor_inputs"]
    if len(set(inputs)) != len(inputs) or not set(inputs) <= {
        "goal_embedding",
        "state_embedding",
    }:
        raise ValueError(
            "agent.actor_inputs must be a unique subset of [goal_embedding, state_embedding]"
        )
    if config["action_representation"] == "none":
        # No action encoder, decoder or latent: their settings must be off
        # rather than silently ignored.
        removed = {
            "actor_output": ("action", config["actor_output"]),
            "reconstruction_weight": (0, config["reconstruction_weight"]),
            "latent_noise": (0, config["latent_noise"]),
        }
        for key, (required, value) in removed.items():
            if value != required:
                raise ValueError(
                    f"agent.action_representation=none has no action latent or decoder; set agent.{key}={required}"
                )
        if "state_embedding" in inputs:
            raise ValueError(
                "agent.action_representation=none has no state encoder; remove state_embedding from agent.actor_inputs"
            )


LEGACY_AGENT_DEFAULTS = {
    "action_representation": "latent",
    "state_action_encoder_width": 128,
    "state_action_encoder_depth": 2,
    "actor_output": "latent",
    "contrastive_loss_fn": "binary_nce",
    "logsumexp_penalty_coeff": 0.0,
}


def upgrade_saved_config(config):
    """A saved run's config with keys it predates filled by their legacy value."""
    return {
        "mode": "offline",
        **config,
        "agent": {**LEGACY_AGENT_DEFAULTS, **config["agent"]},
    }


def _load_structured(path, overrides, schema):
    """Merge YAML and dotlist overrides into `schema`; reject unknown keys/types."""
    # Merge first without a schema to retain original numeric types for validation.
    supplied = OmegaConf.merge(
        OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides))
    )
    # Structured merge rejects unknown keys. Disable conversion during validation.
    merged = OmegaConf.merge(OmegaConf.structured(schema), supplied)
    config = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    raw = OmegaConf.to_container(supplied, resolve=True, throw_on_missing=True)

    def verify_types(source, defaults):
        if isinstance(source, dict):
            for key, value in source.items():
                verify_types(value, defaults[key])
        elif isinstance(source, list):
            for i, value in enumerate(source):
                verify_types(value, defaults[i])
        elif defaults is not None:
            if type(defaults) in (bool, int, str) and type(source) is not type(
                defaults
            ):
                raise ValueError(f"Configuration type mismatch: {source!r}")
            if type(defaults) is float and type(source) not in (float, int):
                raise ValueError(f"Expected numeric configuration, got {source!r}")

    verify_types(raw, config)
    return config


def load_config(path, overrides=()):
    config = _load_structured(path, overrides, ExperimentConfig)
    validate_config(config)
    for key in ("output_dir",):
        config[key] = str(Path(config[key]).expanduser().resolve())
    config["data"]["directory"] = str(
        Path(config["data"]["directory"]).expanduser().resolve()
    )
    for section, key in (("data", "path"), ("init", "checkpoint")):
        if config[section][key] is not None:
            config[section][key] = str(
                Path(config[section][key]).expanduser().resolve()
            )
    return config


def validate_config(config):
    if config["mode"] != "offline":
        raise ValueError("Offline configuration requires mode: offline")
    validate_agent(config["agent"])
    if config["agent"]["action_representation"] != "latent":
        raise ValueError(
            "agent.action_representation=none is an online-only variant; offline runs need latent"
        )
    positive_int(config["seed"], "seed", 0)
    if config["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32")
    positive_int(config["data"]["batch_size"], "data.batch_size", 2)
    positive_int(config["data"]["workers"], "data.workers", 0)
    positive_int(config["data"]["prefetch_batches"], "data.prefetch_batches")
    positive_int(config["data"]["device_prefetch"], "data.device_prefetch")
    finite_float(config["data"]["discount"], "data.discount")
    if config["data"]["discount"] >= 1:
        raise ValueError("data.discount must be < 1")
    if not config["train"]["stages"]:
        raise ValueError("At least one training stage is required")
    for stage in config["train"]["stages"]:
        if stage["name"] not in ("representation", "actor", "joint"):
            raise ValueError(f"Unknown stage: {stage['name']}")
        positive_int(stage["steps"], "stage.steps")
    if sum(s["steps"] for s in config["train"]["stages"]) >= 2**31:
        raise ValueError("Training schedule exceeds int32 step capacity")
    for key in ("log_interval", "eval_interval", "save_interval"):
        positive_int(config["train"][key], f"train.{key}")
    for key in ("episodes", "execution_length"):
        positive_int(config["evaluation"][key], f"evaluation.{key}")
    if config["evaluation"]["execution_length"] > config["agent"]["chunk_length"]:
        raise ValueError("execution_length must not exceed chunk_length")
    tasks = config["evaluation"]["task_ids"]
    for task in tasks:
        positive_int(task, "task_id")
    if len(set(tasks)) != len(tasks):
        raise ValueError("task_ids must be unique")
    init = config["init"]
    modules = init["modules"]
    if (
        not modules
        or len(set(modules)) != len(modules)
        or not set(modules) <= {"representation", "actor"}
    ):
        raise ValueError(
            "init.modules must be a nonempty unique subset of [representation, actor]"
        )
    if init["checkpoint"] is not None and (
        not isinstance(init["checkpoint"], str) or not init["checkpoint"].strip()
    ):
        raise ValueError("init.checkpoint must be null or a checkpoint path")
    if config["logging"]["backend"] not in ("console", "wandb"):
        raise ValueError("logging.backend must be console or wandb")
    name = config["logging"]["name"]
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("logging.name must be null or a non-empty string")
    for value in (
        config["output_dir"],
        config["logging"]["project"],
        config["data"]["directory"],
    ):
        if not value.strip():
            raise ValueError("Paths and logging project must not be empty")
    if config["data"]["synthetic"]:
        if config["agent"]["chunk_length"] > 32:
            raise ValueError("Synthetic episodes have only 32 transitions")
    else:
        name = config["data"]["name"]
        if not name.endswith("-v0") or any(
            mode in name.split("-")
            for mode in ("visual", "powderworld", "oraclerep", "singletask")
        ):
            raise ValueError(
                "Expected a standard state-based continuous-action OGBench dataset"
            )
        if config["data"]["path"] is not None:
            path = config["data"]["path"]
            if not isinstance(path, str) or Path(path).suffix != ".npz":
                raise ValueError("Custom dataset path must be a .npz filename")


# Online runs on JaxGCRL (docs/online.md): method craft (online CRAFT) or crl
# (the JaxGCRL CRL baseline). Defaults are the shipped ant runs; each
# setting's source is recorded in docs/online.md. Base classes hold the
# settings both methods share.


@dataclass
class JaxGCRLEnvConfig:
    name: str = "ant"
    backend: str = "spring"
    episode_length: int = 1000
    num_envs: int = 512


@dataclass
class OnlineEnvConfig(JaxGCRLEnvConfig):
    # The last `validation_envs` training envs are held out of updates and
    # feed the *_val diagnostics.
    validation_envs: int = 16


@dataclass
class ReplayConfig:
    # Rows per env (JaxGCRL max_replay_size / min_replay_size).
    capacity: int = 10000
    prefill_steps: int = 1000
    batch_size: int = 256
    discount: float = 0.99


@dataclass
class RolloutConfig:
    unroll_length: int = 62


@dataclass
class CollectionConfig(RolloutConfig):
    execution_length: int = 1
    # action: Gaussian per action, clipped; latent: one perturbation of z_hat
    # per chunk on the latent support; none: deterministic policy.
    exploration: str = "action"
    exploration_std: float = 0.4
    # uniform: iid U(-1, 1) actions; policy: the behaviour policy at init.
    prefill_policy: str = "uniform"


@dataclass
class OnlineScheduleConfig:
    total_env_steps: int = 10000000
    # Intervals in environment steps; each fires at the first iteration that
    # reaches the next multiple.
    log_interval: int = 100000
    eval_interval: int = 200000
    save_interval: int = 1000000


@dataclass
class OnlineTrainConfig(OnlineScheduleConfig):
    # Gradient updates after each rollout of num_envs * unroll_length steps.
    updates_per_rollout: int = 1998


@dataclass
class EpisodeEvaluationConfig:
    num_envs: int = 256


@dataclass
class OnlineEvaluationConfig(EpisodeEvaluationConfig):
    execution_length: int = 1


@dataclass
class CRLConfig:
    """JaxGCRL `CRL` fields used by its algorithm; values from scripts/train.sh.

    The upstream class defaults are fwd_infonce and norm; train.sh, the
    published ant command, selects bwd_infonce.
    """

    # Not an upstream field. Actions per actor output / critic input; the
    # first is executed and the actor replans every step. 1 is upstream CRL.
    chunk_length: int = 1
    policy_lr: float = 0.0003
    critic_lr: float = 0.0003
    alpha_lr: float = 0.0003
    logsumexp_penalty_coeff: float = 0.1
    h_dim: int = 256
    n_hidden: int = 2
    skip_connections: int = 4
    use_relu: bool = False
    repr_dim: int = 64
    use_ln: bool = False
    contrastive_loss_fn: str = "bwd_infonce"
    energy_fn: str = "norm"


@dataclass
class OnlineExperimentConfig:
    mode: str = "online"
    method: str = "craft"
    seed: int = 0
    output_dir: str = "runs/online/ant"
    agent: AgentConfig = field(default_factory=AgentConfig)
    env: OnlineEnvConfig = field(default_factory=OnlineEnvConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    train: OnlineTrainConfig = field(default_factory=OnlineTrainConfig)
    evaluation: OnlineEvaluationConfig = field(default_factory=OnlineEvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


@dataclass
class CRLExperimentConfig:
    mode: str = "online"
    method: str = "crl"
    seed: int = 0
    output_dir: str = "runs/online/ant-crl"
    crl: CRLConfig = field(default_factory=CRLConfig)
    env: JaxGCRLEnvConfig = field(default_factory=JaxGCRLEnvConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    collection: RolloutConfig = field(default_factory=RolloutConfig)
    train: OnlineScheduleConfig = field(default_factory=OnlineScheduleConfig)
    evaluation: EpisodeEvaluationConfig = field(default_factory=EpisodeEvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


ONLINE_METHODS = {"craft": OnlineExperimentConfig, "crl": CRLExperimentConfig}
ONLINE_EXPLORATION = ("action", "latent", "none")
ONLINE_PREFILL = ("uniform", "policy")
CRL_CONTRASTIVE_LOSSES = (
    "fwd_infonce",
    "sym_infonce",
    "bwd_infonce",
    "binary_nce",
    "binary_nce_corrected",
)
CRL_ENERGIES = ("norm", "l2", "dot", "cosine")


def upgrade_saved_online_config(config):
    """A saved online config with keys it predates filled by their legacy value."""
    if config.get("method") != "crl":
        return {**config, "agent": {**LEGACY_AGENT_DEFAULTS, **config["agent"]}}
    return {**config, "crl": {"chunk_length": 1, **config["crl"]}}


def online_updates_per_rollout(config):
    if config["method"] == "crl":
        from craft.baselines.crl import updates_per_rollout

        return updates_per_rollout(config)
    return config["train"]["updates_per_rollout"]


def online_schedule(config):
    """Iteration counts implied by a validated online config (JaxGCRL crl.py).

    Prefill: ceil(prefill_steps / unroll_length) rollouts without updates.
    Training: enough further rollouts to reach total_env_steps.
    """
    env, replay = config["env"], config["replay"]
    unroll = config["collection"]["unroll_length"]
    updates = online_updates_per_rollout(config)
    steps_per_iteration = env["num_envs"] * unroll
    prefill = -(-replay["prefill_steps"] // unroll)
    remaining = config["train"]["total_env_steps"] - prefill * steps_per_iteration
    training = -(-remaining // steps_per_iteration)
    return {
        "steps_per_iteration": steps_per_iteration,
        "prefill_iterations": prefill,
        "training_iterations": training,
        "iterations": prefill + training,
        "updates_per_rollout": updates,
        "updates": training * updates,
        # Gradient updates per environment step, and replay samples per step.
        "update_to_data": updates / steps_per_iteration,
        "samples_per_env_step": updates * replay["batch_size"] / steps_per_iteration,
    }


def _validate_online_common(config):
    from craft.envs.jaxgcrl import BACKENDS, ENVIRONMENTS

    if config["mode"] != "online" or config["method"] not in ONLINE_METHODS:
        raise ValueError(
            f"Online configuration requires method in {tuple(ONLINE_METHODS)}"
        )
    positive_int(config["seed"], "seed", 0)
    if config["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32")
    env, replay = config["env"], config["replay"]
    unroll, train = config["collection"]["unroll_length"], config["train"]
    if env["name"] not in ENVIRONMENTS:
        raise ValueError(f"env.name must be one of {ENVIRONMENTS}")
    if env["backend"] not in BACKENDS:
        raise ValueError(f"env.backend must be one of {BACKENDS}")
    positive_int(env["num_envs"], "env.num_envs")
    positive_int(env["episode_length"], "env.episode_length", 2)
    positive_int(replay["batch_size"], "replay.batch_size", 2)
    positive_int(unroll, "collection.unroll_length")
    positive_int(replay["prefill_steps"], "replay.prefill_steps", 2)
    # Inserts append unroll_length rows (JaxGCRL check_can_insert); the
    # prefill must survive until the first update.
    positive_int(
        replay["capacity"],
        "replay.capacity",
        max(unroll, replay["prefill_steps"]),
    )
    if replay["capacity"] * env["num_envs"] >= 2**31:
        raise ValueError("replay.capacity * env.num_envs exceeds int32 indexing")
    finite_float(replay["discount"], "replay.discount")
    if replay["discount"] >= 1:
        raise ValueError("replay.discount must be < 1")
    for key in ("total_env_steps", "log_interval", "eval_interval", "save_interval"):
        positive_int(train[key], f"train.{key}")
    positive_int(config["evaluation"]["num_envs"], "evaluation.num_envs")
    if config["logging"]["backend"] not in ("console", "wandb"):
        raise ValueError("logging.backend must be console or wandb")
    name = config["logging"]["name"]
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("logging.name must be null or a non-empty string")
    if not config["output_dir"].strip() or not config["logging"]["project"].strip():
        raise ValueError("Paths and logging project must not be empty")


def _validate_online_craft(config):
    validate_agent(config["agent"])
    agent = config["agent"]
    env, replay, collection = config["env"], config["replay"], config["collection"]
    positive_int(env["validation_envs"], "env.validation_envs", 0)
    if env["validation_envs"] >= env["num_envs"]:
        raise ValueError("env.validation_envs must leave at least one training env")
    # A chunk plus one later state must fit in an episode and in the prefill.
    positive_int(env["episode_length"], "env.episode_length", agent["chunk_length"] + 1)
    positive_int(
        replay["prefill_steps"], "replay.prefill_steps", agent["chunk_length"] + 1
    )
    for section in ("collection", "evaluation"):
        positive_int(config[section]["execution_length"], f"{section}.execution_length")
        if config[section]["execution_length"] > agent["chunk_length"]:
            raise ValueError(f"{section}.execution_length must not exceed chunk_length")
    if collection["exploration"] not in ONLINE_EXPLORATION:
        raise ValueError(f"collection.exploration must be one of {ONLINE_EXPLORATION}")
    if collection["exploration"] == "latent" and agent["actor_output"] != "latent":
        raise ValueError(
            "collection.exploration=latent perturbs the actor latent; agent.actor_output=action has none"
        )
    finite_float(
        collection["exploration_std"], "collection.exploration_std", strict=False
    )
    if collection["prefill_policy"] not in ONLINE_PREFILL:
        raise ValueError(f"collection.prefill_policy must be one of {ONLINE_PREFILL}")
    positive_int(config["train"]["updates_per_rollout"], "train.updates_per_rollout")


def _validate_online_crl(config):
    crl, env, replay = config["crl"], config["env"], config["replay"]
    for key in ("policy_lr", "critic_lr", "alpha_lr"):
        finite_float(crl[key], f"crl.{key}")
    finite_float(
        crl["logsumexp_penalty_coeff"], "crl.logsumexp_penalty_coeff", strict=False
    )
    for key in ("chunk_length", "h_dim", "n_hidden", "repr_dim"):
        positive_int(crl[key], f"crl.{key}")
    # A chunk plus one later state must fit in an episode (and its window).
    positive_int(env["episode_length"], "env.episode_length", crl["chunk_length"] + 1)
    positive_int(crl["skip_connections"], "crl.skip_connections", 0)
    if crl["contrastive_loss_fn"] not in CRL_CONTRASTIVE_LOSSES:
        raise ValueError(
            f"crl.contrastive_loss_fn must be one of {CRL_CONTRASTIVE_LOSSES}"
        )
    if crl["energy_fn"] not in CRL_ENERGIES:
        raise ValueError(f"crl.energy_fn must be one of {CRL_ENERGIES}")
    if (
        crl["contrastive_loss_fn"] == "binary_nce_corrected"
        and crl["logsumexp_penalty_coeff"] != 0
    ):
        raise ValueError(
            "crl.binary_nce_corrected replaces the InfoNCE + penalty objective; "
            "set crl.logsumexp_penalty_coeff=0"
        )
    # Upstream CRL.check_config: whole batches from the sampled windows.
    if env["num_envs"] * (env["episode_length"] - 1) % replay["batch_size"]:
        raise ValueError(
            "CRL needs env.num_envs * (env.episode_length - 1) divisible by replay.batch_size"
        )
    # Upstream samples one episode_length window per env from stored rows.
    unroll = config["collection"]["unroll_length"]
    stored = -(-replay["prefill_steps"] // unroll) * unroll
    if stored < env["episode_length"] or replay["capacity"] < env["episode_length"]:
        raise ValueError(
            "CRL prefill and replay.capacity must hold an env.episode_length window"
        )


def validate_online_config(config):
    _validate_online_common(config)
    if config["method"] == "crl":
        _validate_online_crl(config)
    else:
        _validate_online_craft(config)
    schedule = online_schedule(config)
    if schedule["training_iterations"] < 1:
        raise ValueError("train.total_env_steps leaves no training after the prefill")
    if (
        schedule["iterations"] * schedule["steps_per_iteration"] >= 2**31
        or schedule["updates"] >= 2**31
    ):
        raise ValueError("Online schedule exceeds int32 step capacity")


def _selected(path, overrides):
    """(mode, method) chosen by the YAML and overrides, before schema merge."""
    raw = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides)))
    mode, method = raw.get("mode", "offline"), raw.get("method", "craft")
    if mode not in ("offline", "online"):
        raise ValueError("mode must be offline or online")
    if mode == "online" and method not in ONLINE_METHODS:
        raise ValueError(f"method must be one of {tuple(ONLINE_METHODS)}")
    return mode, method


def load_online_config(path, overrides=()):
    mode, method = _selected(path, overrides)
    if mode != "online":
        raise ValueError("Online configuration requires mode: online")
    config = _load_structured(path, overrides, ONLINE_METHODS[method])
    validate_online_config(config)
    config["output_dir"] = str(Path(config["output_dir"]).expanduser().resolve())
    return config


def load_experiment(path, overrides=()):
    """Resolved config of any mode; `config["mode"]` selects the runner."""
    mode, _ = _selected(path, overrides)
    if mode == "online":
        return load_online_config(path, overrides)
    return load_config(path, overrides)


def validate_experiment(config):
    if config["mode"] == "online":
        validate_online_config(config)
    else:
        validate_config(config)
