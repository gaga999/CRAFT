"""Strict experiment schema and validation before side effects."""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

HEAD_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass
class AgentConfig:
    method: str = "craft"
    chunk_length: int = 5
    # Representation capacity, per component.
    action_encoder_width: int = 128
    action_encoder_depth: int = 4
    exchange_every: int = 2
    latent_dim: int = 8
    state_encoder_width: int = 128
    state_encoder_depth: int = 1
    goal_encoder_width: int = 128
    goal_encoder_depth: int = 2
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
    # Balanced binary NCE weighs the positive and the mean negative equally.
    contrastive_loss: str = "balanced_binary_nce"
    contrastive_symmetric: bool = False
    reconstruction_weight: float = 1.0
    latent_noise: float = 0.2
    learning_rate: float = 0.0003
    actor_learning_rate: float = 0.0003
    weight_decay: float = 0.01
    actor_weight_decay: float = 0.0
    max_grad_norm: float = 10.0


@dataclass
class CVAEActorHeadConfig:
    """One auxiliary (actor, alpha) head trained on the shared CVAE representation."""

    name: str = ""
    initial_alpha: float = 1.0
    alpha_learning_rate: float = 0.0
    target_kl: float = 0.5
    output_space: str | None = None
    max_alpha: float | None = None


@dataclass
class CVAEAgentConfig:
    """CVAE baseline on the CRL latent (agents/cvae.py); shares CRAFT's
    representation keys. KL terms are per latent dimension."""

    method: str = "cvae"
    actor_output: str = "latent"
    chunk_length: int = 5
    action_encoder_width: int = 128
    action_encoder_depth: int = 4
    exchange_every: int = 2
    latent_dim: int = 8
    state_encoder_width: int = 128
    state_encoder_depth: int = 1
    goal_encoder_width: int = 128
    goal_encoder_depth: int = 2
    head_width: int = 128
    head_depth: int = 1
    embedding_dim: int = 128
    decoder_width: int = 128
    decoder_depth: int = 2
    similarity: str = "cosine"
    max_scale: float = 30.0
    contrastive_loss: str = "balanced_binary_nce"
    contrastive_symmetric: bool = False
    reconstruction_weight: float = 1.0
    # beta of KL(q || N(0, I)), per dimension against MSE. Task-dependent:
    # see docs/method.md (0.1 locomotion/navigation, 0.01 manipulation).
    kl_weight: float = 0.1
    # Gaussian noise on training goals, for goals outside the training data such as
    # evaluation goals with an unseen arm pose. The same noise scale applies to all
    # entries; every sample draws it uniformly from [0, value], observation units.
    critic_goal_noise: float = 0.0
    policy_goal_noise: float = 0.0
    # Spread-aware noise: entries whose std over the batch is s get the factor
    # sqrt(1 - (s / value)^2), and none from s = value on. The less an entry varies in
    # the data, the less the data constrain the response to it. 0: factor 1 for all.
    goal_noise_spread: float = 0.0
    # Loss-level remedies for a critic that relies on one easy group of inputs;
    # see losses/contrastive.py::shortcut_resistant_loss. 0 disables each.
    negative_hardness: float = 0.0
    logit_margin: float = 0.0
    logit_decay: float = 0.0
    # Weight of 1 - cos between the embeddings of a critic goal and of a state up
    # to data.goal_neighbor_steps later in its trajectory. Entries that change at
    # every step lose influence; those that persist keep it (slow features).
    goal_consistency: float = 0.0
    # Share of critic training goals in which a random part is replaced by the
    # same part of another goal of the batch, so that no single group of entries
    # suffices to tell goals apart: "segment" (random contiguous range) or
    # "entries" (random subset). Uses no knowledge of the observation layout.
    goal_corruption: float = 0.0
    goal_corruption_mode: str = "segment"
    # Diagnostic only (privileged layout knowledge). First goal entry the critic and policies read; earlier ones are zeroed. 19
    # hides the arm in manipulation, whose success depends on the objects only.
    goal_start: int = 0
    # Diagnostic only (privileged). Extra critic negatives: the positive goal with one object moved. Weight of
    # that term; the objects' [first index, entries per object, count] in the
    # observation (x, y first); and the moved distance range, observation units.
    shift_weight: float = 0.0
    shift_objects: list[int] = field(default_factory=list)
    shift_range: list[float] = field(default_factory=lambda: [0.4, 1.0])
    # negative: every moved goal is a negative; rank: true > moved r > moved r + r'.
    shift_mode: str = "negative"
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    max_grad_norm: float = 10.0
    # Prior p(z|s,g) and actor pi(z|s,g) share one architecture.
    policy_width: int = 256
    policy_depth: int = 3
    # Optional policy MLP capacity overrides for action-space prior/actor heads
    # (e.g. matching latent actor + decoder rollout parameter count); null inherits policy_width/depth.
    action_policy_width: int | None = None
    action_policy_depth: int | None = None
    policy_inputs: list[str] = field(default_factory=list)
    policy_weight_decay: float = 0.0
    # Critic heads on the shared latent; guidance reads their minimum.
    critic_ensemble: int = 1
    # Decay of the averaged weights evaluation uses; 0 evaluates current weights.
    policy_ema: float = 0.0
    # bfloat16 token blocks; parameters, heads and losses stay float32.
    mixed_precision: bool = False
    # Samples per batch for the decoder passes (reconstruction and guidance),
    # the costliest part of a step; null uses the whole batch. CRL always does.
    decoder_batch_size: int | None = None
    prior_learning_rate: float = 0.0003
    actor_learning_rate: float = 0.0003
    # "prior": the actor copies the prior before its first update (SPiRL).
    actor_init: str = "prior"
    # Target KL(pi || p) per latent dimension; SPiRL kitchen: 5 nats over 10.
    target_kl: float = 0.5
    initial_alpha: float = 1.0
    alpha_learning_rate: float = 0.0003
    # Optional upper cap on dual alpha; null preserves unbounded native dual updates.
    max_alpha: float | None = None
    # Auxiliary (actor, alpha) heads trained synchronously on the shared
    # representation and prior during joint training. Empty keeps single-head layout.
    extra_actors: list[CVAEActorHeadConfig] = field(default_factory=list)


AGENT_SCHEMAS = {"craft": AgentConfig, "cvae": CVAEAgentConfig}


@dataclass
class DataConfig:
    name: str = "puzzle-3x3-noisy-v0"
    directory: str = "data/ogbench"
    path: str | None = None
    synthetic: bool = False
    batch_size: int = 256
    discount: float = 0.95
    # Share of critic goals drawn with `far_discount` instead of `discount`.
    far_fraction: float = 0.0
    far_discount: float = 0.99
    # Batch anchors drawn from each sampled episode; > 1 adds same-episode
    # negatives to the contrastive loss.
    anchors_per_episode: int = 1
    # Share of prior/actor goals drawn geometrically with `actor_near_discount`
    # instead of uniformly over the rest of the episode.
    actor_near_fraction: float = 0.0
    actor_near_discount: float = 0.98
    # Reach of the neighbor state that agent.goal_consistency compares with.
    goal_neighbor_steps: int = 0
    # While the policy reads its goal g, the critic guides it toward a state up to
    # this many steps after g: only what persists there is worth reaching.
    guidance_goal_steps: int = 0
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
    log_actor_gradients: bool = False
    keep_checkpoints: bool = False
    keep_snapshots: bool = False


@dataclass
class EvaluationConfig:
    episodes: int = 10
    execution_length: int = 1
    task_ids: list[int] = field(default_factory=list)
    # cvae only: evaluate the guided actor or the BC prior, at the latent
    # mean or a sample (evaluation RNG stream).
    policy: str = "actor"
    latent: str = "mean"
    # cvae only: execute the best of this many latents under the critic.
    candidates: int = 1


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
    seed: int = 0
    output_dir: str = "runs/puzzle"
    # AgentConfig or CVAEAgentConfig, chosen by agent.method (see load_config).
    agent: Any = field(default_factory=AgentConfig)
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
    method = config.get("method") if isinstance(config, dict) else None
    if method not in AGENT_SCHEMAS:
        raise ValueError(f"agent.method must be one of {tuple(AGENT_SCHEMAS)}")
    schema = AGENT_SCHEMAS[method]
    expected = set(OmegaConf.to_container(OmegaConf.structured(schema)))
    if set(config) != expected:
        raise ValueError(
            f"Agent configuration keys for method {method!r} differ: {set(config) ^ expected}. Capacity keys are per component (e.g. action_encoder_width, goal_encoder_depth)."
        )
    _validate_shared(config)
    (_validate_craft if method == "craft" else _validate_cvae)(config)


def _validate_shared(config):
    for key in (
        "chunk_length",
        "action_encoder_width",
        "action_encoder_depth",
        "exchange_every",
        "state_encoder_width",
        "state_encoder_depth",
        "goal_encoder_width",
        "goal_encoder_depth",
        "head_width",
        "head_depth",
        "embedding_dim",
        "decoder_width",
        "decoder_depth",
    ):
        positive_int(config[key], f"agent.{key}")
    for key in ("learning_rate", "max_grad_norm"):
        finite_float(config[key], f"agent.{key}")
    for key in ("reconstruction_weight", "weight_decay"):
        finite_float(config[key], f"agent.{key}", strict=False)
    finite_float(config["max_scale"], "agent.max_scale", 1)
    for key, allowed in (
        ("similarity", ("cosine", "dot")),
        ("contrastive_loss", ("binary_nce", "balanced_binary_nce", "infonce")),
    ):
        if config[key] not in allowed:
            raise ValueError(f"agent.{key} must be one of {allowed}")
    if type(config["contrastive_symmetric"]) is not bool:
        raise ValueError("agent.contrastive_symmetric must be a bool")


def _validate_inputs(inputs, name):
    if len(set(inputs)) != len(inputs) or not set(inputs) <= {
        "goal_embedding",
        "state_embedding",
    }:
        raise ValueError(
            f"agent.{name} must be a unique subset of [goal_embedding, state_embedding]"
        )


def _validate_cvae(config):
    if config["actor_output"] not in ("latent", "action"):
        raise ValueError("agent.actor_output must be latent or action")
    positive_int(config["latent_dim"], "agent.latent_dim")
    for key in ("policy_width", "policy_depth", "critic_ensemble"):
        positive_int(config[key], f"agent.{key}")
    for key in ("action_policy_width", "action_policy_depth"):
        if config[key] is not None:
            positive_int(config[key], f"agent.{key}")
    for key in (
        "prior_learning_rate",
        "actor_learning_rate",
        "target_kl",
        "initial_alpha",
    ):
        finite_float(config[key], f"agent.{key}")
    finite_float(
        config["alpha_learning_rate"], "agent.alpha_learning_rate", strict=False
    )
    if config["max_alpha"] is not None:
        finite_float(config["max_alpha"], "agent.max_alpha")
        if config["initial_alpha"] > config["max_alpha"]:
            raise ValueError("agent.initial_alpha must not exceed agent.max_alpha")
    for key in ("kl_weight", "policy_weight_decay"):
        finite_float(config[key], f"agent.{key}", strict=False)
    for key in ("critic_goal_noise", "policy_goal_noise", "goal_noise_spread"):
        finite_float(config[key], f"agent.{key}", strict=False)
    finite_float(config["goal_consistency"], "agent.goal_consistency", strict=False)
    loss_terms = ("negative_hardness", "logit_margin", "logit_decay")
    for key in loss_terms:
        finite_float(config[key], f"agent.{key}", strict=False)
    if any(config[key] for key in loss_terms) and (
        config["contrastive_loss"] == "infonce" or config["contrastive_symmetric"]
    ):
        raise ValueError(f"agent.{{{','.join(loss_terms)}}} need one-sided binary NCE")
    finite_float(config["goal_corruption"], "agent.goal_corruption", strict=False)
    if config["goal_corruption"] > 1:
        raise ValueError("agent.goal_corruption must be in [0, 1]")
    if config["goal_corruption_mode"] not in ("segment", "entries"):
        raise ValueError("agent.goal_corruption_mode must be segment or entries")
    positive_int(config["goal_start"], "agent.goal_start", 0)
    finite_float(config["shift_weight"], "agent.shift_weight", strict=False)
    if config["shift_weight"] and len(config["shift_objects"]) != 3:
        raise ValueError("agent.shift_weight needs shift_objects [start, size, count]")
    for value, least in zip(config["shift_objects"], (0, 2, 1)):
        positive_int(value, "agent.shift_objects", least)
    if len(config["shift_range"]) != 2:
        raise ValueError("agent.shift_range must be [low, high]")
    finite_float(config["shift_range"][0], "agent.shift_range low")
    finite_float(config["shift_range"][1], "agent.shift_range high")
    if config["shift_range"][0] > config["shift_range"][1]:
        raise ValueError("agent.shift_range must be [low, high]")
    if config["shift_mode"] not in ("negative", "rank"):
        raise ValueError("agent.shift_mode must be negative or rank")
    finite_float(config["policy_ema"], "agent.policy_ema", strict=False)
    if config["policy_ema"] >= 1:
        raise ValueError("agent.policy_ema must be in [0, 1)")
    if config["decoder_batch_size"] is not None:
        positive_int(config["decoder_batch_size"], "agent.decoder_batch_size")
    if type(config["mixed_precision"]) is not bool:
        raise ValueError("agent.mixed_precision must be a bool")
    if config["actor_init"] not in ("prior", "random"):
        raise ValueError("agent.actor_init must be one of ('prior', 'random')")
    extra = config["extra_actors"]
    if not isinstance(extra, list):
        raise ValueError("agent.extra_actors must be a list")
    if extra and config["policy_ema"]:
        raise ValueError("agent.extra_actors cannot be combined with agent.policy_ema")
    seen_heads = set()
    required_head_keys = {"name", "initial_alpha", "alpha_learning_rate", "target_kl"}
    allowed_head_keys = required_head_keys | {"output_space", "max_alpha"}
    reserved_heads = {"actor", "prior", "prior_latent", "prior_action"}
    for i, spec in enumerate(extra):
        if (
            not isinstance(spec, dict)
            or not required_head_keys <= set(spec) <= allowed_head_keys
        ):
            raise ValueError(
                f"agent.extra_actors[{i}] must specify {sorted(required_head_keys)} and optional {sorted(allowed_head_keys - required_head_keys)}"
            )
        head_name = spec["name"]
        if (
            not isinstance(head_name, str)
            or not HEAD_NAME_RE.match(head_name)
            or head_name in reserved_heads
            or head_name in seen_heads
        ):
            raise ValueError(
                f"agent.extra_actors[{i}].name must be a unique non-reserved identifier"
            )
        seen_heads.add(head_name)
        finite_float(spec["initial_alpha"], f"agent.extra_actors[{i}].initial_alpha")
        finite_float(spec["target_kl"], f"agent.extra_actors[{i}].target_kl")
        finite_float(
            spec["alpha_learning_rate"],
            f"agent.extra_actors[{i}].alpha_learning_rate",
            strict=False,
        )
        head_space = spec.get("output_space")
        if head_space is not None and head_space not in ("latent", "action"):
            raise ValueError(
                f"agent.extra_actors[{i}].output_space must be null, latent, or action"
            )
        head_max_alpha = spec.get("max_alpha")
        if head_max_alpha is not None:
            finite_float(head_max_alpha, f"agent.extra_actors[{i}].max_alpha")
        effective_max_alpha = (
            config["max_alpha"] if head_max_alpha is None else head_max_alpha
        )
        if (
            effective_max_alpha is not None
            and spec["initial_alpha"] > effective_max_alpha
        ):
            raise ValueError(
                f"agent.extra_actors[{i}].initial_alpha must not exceed effective max_alpha"
            )
    _validate_inputs(config["policy_inputs"], "policy_inputs")


def _validate_craft(config):
    for key in ("actor_width", "actor_depth"):
        positive_int(config[key], f"agent.{key}")
    # Normalized latents have Z-2 degrees of freedom per action token.
    positive_int(config["latent_dim"], "agent.latent_dim", 3)
    finite_float(config["actor_learning_rate"], "agent.actor_learning_rate")
    for key in (
        "bc_weight",
        "latent_noise",
        "actor_weight_decay",
        "advantage_beta",
    ):
        finite_float(config[key], f"agent.{key}", strict=False)
    finite_float(
        config["advantage_max_weight"], "agent.advantage_max_weight", 1, strict=False
    )
    choices = {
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
    _validate_inputs(config["actor_inputs"], "actor_inputs")


LEGACY_AGENT_DEFAULTS = {
    "method": "craft",
    "actor_output": "latent",
    "contrastive_loss": "binary_nce",
    "contrastive_symmetric": False,
}


LEGACY_CVAE_DEFAULTS = {
    "actor_output": "latent",
    "critic_ensemble": 1,
    "policy_ema": 0.0,
    "mixed_precision": False,
    "decoder_batch_size": None,
    "critic_goal_noise": 0.0,
    "policy_goal_noise": 0.0,
    "goal_noise_spread": 0.0,
    "negative_hardness": 0.0,
    "logit_margin": 0.0,
    "logit_decay": 0.0,
    "goal_consistency": 0.0,
    "goal_corruption": 0.0,
    "goal_corruption_mode": "segment",
    "goal_start": 0,
    "shift_weight": 0.0,
    "shift_objects": [],
    "shift_range": [0.4, 1.0],
    "shift_mode": "negative",
    "action_policy_width": None,
    "action_policy_depth": None,
    "max_alpha": None,
    "extra_actors": [],
}
LEGACY_CVAE_HEAD_DEFAULTS = {
    "output_space": None,
    "max_alpha": None,
}
LEGACY_DATA_DEFAULTS = {
    "far_fraction": 0.0,
    "far_discount": 0.99,
    "anchors_per_episode": 1,
    "actor_near_fraction": 0.0,
    "actor_near_discount": 0.98,
    "goal_neighbor_steps": 0,
    "guidance_goal_steps": 0,
}
LEGACY_EVALUATION_DEFAULTS = {"policy": "actor", "latent": "mean", "candidates": 1}


def upgrade_saved_config(config):
    """A saved run's config with keys it predates filled by their legacy value.

    Only CRAFT runs predate `agent.method`, so CRAFT legacy keys apply to them.
    """
    agent = config["agent"]
    if agent.get("method", "craft") == "craft":
        agent = {**LEGACY_AGENT_DEFAULTS, **agent}
    else:
        agent = {**LEGACY_CVAE_DEFAULTS, **agent}
        agent["extra_actors"] = [
            {**LEGACY_CVAE_HEAD_DEFAULTS, **spec}
            for spec in agent["extra_actors"]
        ]
    evaluation = {**LEGACY_EVALUATION_DEFAULTS, **config["evaluation"]}
    data = {**LEGACY_DATA_DEFAULTS, **config["data"]}
    train = {
        "log_actor_gradients": False,
        "keep_checkpoints": False,
        "keep_snapshots": False,
        **config["train"],
    }
    return {
        **config,
        "agent": agent,
        "data": data,
        "evaluation": evaluation,
        "train": train,
    }


def load_config(path, overrides=()):
    # Merge first without a schema to retain original numeric types for validation.
    supplied = OmegaConf.merge(
        OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides))
    )
    # The agent schema follows agent.method; a structured merge rejects
    # unknown keys. Disable conversion during validation.
    method = OmegaConf.select(supplied, "agent.method", default="craft")
    if method not in AGENT_SCHEMAS:
        raise ValueError(f"agent.method must be one of {tuple(AGENT_SCHEMAS)}")
    schema = OmegaConf.structured(ExperimentConfig(agent=AGENT_SCHEMAS[method]()))
    merged = OmegaConf.merge(schema, supplied)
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
    validate_agent(config["agent"])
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
    for share, discount in (
        ("far_fraction", "far_discount"),
        ("actor_near_fraction", "actor_near_discount"),
    ):
        finite_float(config["data"][share], f"data.{share}", strict=False)
        finite_float(config["data"][discount], f"data.{discount}")
        if config["data"][share] > 1 or config["data"][discount] >= 1:
            raise ValueError(f"data.{share} must be <= 1 and data.{discount} < 1")
    for key in ("goal_neighbor_steps", "guidance_goal_steps"):
        positive_int(config["data"][key], f"data.{key}", 0)
    if bool(config["agent"].get("goal_consistency")) != bool(
        config["data"]["goal_neighbor_steps"]
    ):
        raise ValueError(
            "Set agent.goal_consistency and data.goal_neighbor_steps together"
        )
    positive_int(config["data"]["anchors_per_episode"], "data.anchors_per_episode")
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
    for key in ("log_actor_gradients", "keep_checkpoints", "keep_snapshots"):
        if type(config["train"][key]) is not bool:
            raise ValueError(f"train.{key} must be a bool")
    if config["train"]["log_actor_gradients"] and config["agent"]["method"] != "cvae":
        raise ValueError("train.log_actor_gradients requires agent.method=cvae")
    for key in ("episodes", "execution_length", "candidates"):
        positive_int(config["evaluation"][key], f"evaluation.{key}")
    if config["evaluation"]["execution_length"] > config["agent"]["chunk_length"]:
        raise ValueError("execution_length must not exceed chunk_length")
    evaluation = config["evaluation"]
    if evaluation["policy"] not in (
        "actor",
        "prior",
        "prior_latent",
        "prior_action",
    ) or evaluation["latent"] not in (
        "mean",
        "sample",
    ):
        raise ValueError(
            "evaluation.policy must be actor|prior|prior_latent|prior_action and evaluation.latent mean|sample"
        )
    if config["agent"]["method"] == "craft" and (
        evaluation["policy"],
        evaluation["latent"],
        evaluation["candidates"],
    ) != ("actor", "mean", 1):
        raise ValueError(
            "CRAFT has only a deterministic actor; evaluation.policy/latent/candidates apply to method=cvae"
        )
    tasks = config["evaluation"]["task_ids"]
    for task in tasks:
        positive_int(task, "task_id")
    if len(set(tasks)) != len(tasks):
        raise ValueError("task_ids must be unique")
    init = config["init"]
    modules = init["modules"]
    allowed = (
        ("representation", "prior", "actor")
        if config["agent"]["method"] == "cvae"
        else ("representation", "actor")
    )
    if (
        not modules
        or len(set(modules)) != len(modules)
        or not set(modules) <= set(allowed)
    ):
        raise ValueError(
            f"init.modules must be a nonempty unique subset of {list(allowed)}"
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
