"""JaxGCRL goal-conditioned brax environments for online runs.

The environment code is vendored unmodified in `craft.vendor.jaxgcrl.envs`.
JaxGCRL observation convention: `obs = [state (state_dim), commanded goal]`;
the goal of a reached state is `obs[goal_indices]` (ant: torso x-y).
Wrapping follows JaxGCRL `agents/crl/crl.py` and `utils/evaluator.py`.
"""

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import craft.vendor.jaxgcrl as vendor
from craft.vendor.jaxgcrl import UPSTREAM_COMMIT, UPSTREAM_REPOSITORY

BACKENDS = ("spring", "mjx", "generalized", "positional")
# JaxGCRL utils/env.py:create_env backend default per supported name.
DEFAULT_BACKENDS = {"ant": "spring"}
ENVIRONMENTS = tuple(DEFAULT_BACKENDS)
_VENDORED = ("envs/ant.py", "envs/wrappers.py", "envs/assets/ant.xml")


@dataclass(frozen=True)
class GoalSpec:
    observation_dim: int
    state_dim: int
    goal_indices: tuple[int, ...]
    action_dim: int

    @property
    def goal_dim(self):
        return len(self.goal_indices)


def make_env(name, backend):
    """Unwrapped JaxGCRL env and its goal convention, checked like JaxGCRL CRL."""
    if name not in ENVIRONMENTS:
        raise ValueError(
            f"Unsupported JaxGCRL environment {name!r}; use {ENVIRONMENTS}"
        )
    if backend not in BACKENDS:
        raise ValueError(f"Unsupported brax backend {backend!r}; use {BACKENDS}")
    from craft.vendor.jaxgcrl.envs.ant import Ant

    env = Ant(backend=backend)
    # Host copy, same values: JaxGCRL CRL passes tuple(env.goal_indices) as a
    # static jit argument, which jax 0.4.25 allowed for a device array but
    # current JAX traces (unhashable). The env reads goal_indices nowhere.
    env.goal_indices = np.asarray(env.goal_indices)
    spec = GoalSpec(
        int(env.observation_size),
        int(env.state_dim),
        tuple(int(i) for i in env.goal_indices),
        int(env.action_size),
    )
    if spec.observation_dim != spec.state_dim + spec.goal_dim or not all(
        0 <= i < spec.state_dim for i in spec.goal_indices
    ):
        raise ValueError(f"Environment violates the JaxGCRL goal convention: {spec}")
    return env, spec


def wrap_training(env, episode_length):
    """JaxGCRL training wrapping: trajectory ids, then brax episode/auto-reset.

    brax's AutoResetWrapper restores each env's FIRST reset state, so every
    training episode of one env shares its start and commanded goal (JaxGCRL
    behaviour); hindsight goals make the commanded goal irrelevant to updates.
    """
    from brax import envs

    from craft.vendor.jaxgcrl.envs.wrappers import TrajectoryIdWrapper

    return envs.training.wrap(
        TrajectoryIdWrapper(env), episode_length=episode_length, action_repeat=1
    )


def wrap_evaluation(env, episode_length):
    """JaxGCRL ActorEvaluator wrapping; EvalWrapper sums metrics over active steps."""
    from brax import envs

    return envs.training.EvalWrapper(wrap_training(env, episode_length))


def environment_identity(name, backend, episode_length, spec):
    """What defines the online data source (the analogue of a dataset hash)."""
    root = Path(vendor.__file__).parent
    files = {
        path: hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in _VENDORED
    }
    return {
        "source": UPSTREAM_REPOSITORY,
        "commit": UPSTREAM_COMMIT,
        "name": name,
        "backend": backend,
        "episode_length": episode_length,
        # JSON types, so a checkpoint's stored identity compares equal.
        "spec": {**asdict(spec), "goal_indices": list(spec.goal_indices)},
        "vendored_sha256": files,
    }
