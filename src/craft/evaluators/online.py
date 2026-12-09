"""JaxGCRL-style evaluation of a deterministic online policy with chunk execution.

As JaxGCRL `ActorEvaluator`: `num_envs` parallel episodes of `episode_length`
steps from fresh resets (fresh commanded goals), wrapped by brax `EvalWrapper`,
which sums per-step metrics while an episode is active. Each env replans
after `execution_length` actions of its current chunk. CRAFT and the CRL
baseline share this code; a test checks it against the vendored
`ActorEvaluator` for a CRL actor.

`plan(params, observations) -> chunk [E, H, A]` must be hashable (it is a jit
static argument): `CRAFTPlan` (policies/chunk.py) or `CRLPlan`
(baselines/crl.py).

Metrics (`evaluation/`):
  success        fraction of episodes ever within the goal threshold
                 (JaxGCRL eval/episode_success_any)
  episode_success  mean steps at the goal (JaxGCRL eval/episode_success)
  time_at_goal   episode_success / episode_length
  success_easy   fraction of episodes ever within the easy threshold
  dist_mean, dist_min, dist_final  goal distance over active steps
  episode_length mean active steps (below episode_length: early termination)
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from craft.envs.jaxgcrl import wrap_evaluation
from craft.policies.chunk import execute_chunks


class OnlineEvaluator:
    def __init__(self, env, spec, *, num_envs, episode_length, execution_length):
        self.env = wrap_evaluation(env, episode_length)
        self.spec = spec
        self.num_envs, self.episode_length = num_envs, episode_length
        self.execution_length = execution_length

    def __call__(self, plan, params, key):
        """Evaluate `params`; `key` is a raw key from the evaluation stream."""
        out = jax.device_get(_unroll(self, plan, params, key))
        if not out["valid_actions"]:
            raise ValueError("Policy returned nonfinite/out-of-bounds actions")
        sums, steps = out["episode_metrics"], out["episode_steps"]
        if not all(np.isfinite(v).all() for v in (*sums.values(), steps)):
            raise ValueError("Evaluation produced nonfinite metrics")
        return {
            "evaluation/success": float(np.mean(sums["success"] > 0)),
            "evaluation/episode_success": float(np.mean(sums["success"])),
            "evaluation/time_at_goal": float(
                np.mean(sums["success"]) / self.episode_length
            ),
            "evaluation/success_easy": float(np.mean(sums["success_easy"] > 0)),
            "evaluation/dist_mean": float(np.mean(sums["dist"] / np.maximum(steps, 1))),
            "evaluation/dist_min": float(np.mean(out["dist_min"])),
            "evaluation/dist_final": float(np.mean(out["dist_final"])),
            "evaluation/episode_length": float(np.mean(steps)),
        }


@partial(jax.jit, static_argnums=(0, 1))
def _unroll(evaluator, plan, params, key):
    env = evaluator.env
    state = env.reset(jax.random.split(key, evaluator.num_envs))
    e = evaluator.num_envs
    chunk = jnp.zeros(jax.eval_shape(plan, params, state.obs).shape, jnp.float32)
    position = jnp.full((e,), evaluator.execution_length, jnp.int32)
    inf = jnp.full((e,), jnp.inf, jnp.float32)

    def step(carry, _):
        state, chunk, position, dist_min, dist_final, valid = carry
        obs = state.obs
        action, chunk, position = execute_chunks(
            lambda: plan(params, obs), chunk, position, evaluator.execution_length
        )
        valid &= jnp.all(jnp.isfinite(action)) & jnp.all(jnp.abs(action) <= 1.0001)
        active = state.info["eval_metrics"].active_episodes > 0
        state = env.step(state, action)
        dist = state.metrics["dist"]
        dist_min = jnp.where(active, jnp.minimum(dist_min, dist), dist_min)
        dist_final = jnp.where(active, dist, dist_final)
        position = jnp.where(state.done > 0, evaluator.execution_length, position)
        return (state, chunk, position, dist_min, dist_final, valid), None

    carry = (state, chunk, position, inf, inf, jnp.array(True))
    (state, _, _, dist_min, dist_final, valid), _ = jax.lax.scan(
        step, carry, None, length=evaluator.episode_length
    )
    metrics = state.info["eval_metrics"]
    return {
        "episode_metrics": metrics.episode_metrics,
        "episode_steps": metrics.episode_steps,
        "dist_min": dist_min,
        "dist_final": dist_final,
        "valid_actions": valid,
    }
