"""Optimizer construction and the finite-commit update protocol shared by agents.

An agent implements `train_step(batch, stage) -> (metrics, finite)`, which
mutates the merged (traced) agent; `update` and `update_chunk` commit the new
state only when every gradient, metric and input of the step (or chunk) is
finite.
"""

from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax import nnx


def all_finite(tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]))


def kernel_mask(params):
    """Decay weight matrices only: not biases, norms, positions, scale or bias."""

    def is_kernel(path, _):
        names = [k.key for k in path if isinstance(k, jax.tree_util.DictKey)]
        return bool(names) and names[-1] == "kernel"

    return jax.tree_util.tree_map_with_path(is_kernel, params)


def transform(learning_rate, weight_decay, max_grad_norm):
    return optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adamw(learning_rate, weight_decay=weight_decay, mask=kernel_mask),
    )


def optimizer(module, learning_rate, weight_decay, max_grad_norm):
    return nnx.Optimizer(
        module, transform(learning_rate, weight_decay, max_grad_norm), wrt=nnx.Param
    )


class FiniteUpdates:
    """`update` / `update_chunk` over `train_step`; subclasses define STAGES."""

    STAGES = ()

    def _check_stage(self, stage):
        if stage not in self.STAGES:
            raise ValueError(f"Unknown stage: {stage}")

    def update(self, batch, *, stage="joint"):
        """One update; state is committed only when every value is finite."""
        self._check_stage(stage)
        graphdef, state = nnx.split(self)
        state, metrics = _step(graphdef, state, batch, stage)
        if bool(metrics["numerics/finite"]):
            nnx.update(self, state)
        return metrics

    def update_chunk(self, batches, *, stage="joint"):
        """`update` over batches stacked on a leading axis, in one dispatch.

        Returns last-step metrics; a nonfinite step rejects the whole chunk.
        """
        self._check_stage(stage)
        graphdef, state = nnx.split(self)
        state, metrics = _scan(graphdef, state, batches, stage)
        if bool(metrics["numerics/finite"]):
            nnx.update(self, state)
        return metrics


@partial(jax.jit, static_argnames=("graphdef", "stage"))
def _step(graphdef, state, batch, stage):
    agent = nnx.merge(graphdef, state)
    metrics, finite = agent.train_step(batch, stage)
    return nnx.state(agent), {**metrics, "numerics/finite": finite}


@partial(jax.jit, static_argnames=("graphdef", "stage"))
def _scan(graphdef, state, batches, stage):
    # No per-step select: a nonfinite step rejects the whole chunk on the host,
    # so later steps of a rejected chunk never reach committed state.
    def body(state, batch):
        agent = nnx.merge(graphdef, state)
        metrics, finite = agent.train_step(batch, stage)
        return nnx.state(agent), (metrics, finite)

    state, (metrics, finite) = jax.lax.scan(body, state, batches)
    last = jax.tree.map(lambda x: x[-1], metrics)
    return state, {**last, "numerics/finite": jnp.all(finite)}
