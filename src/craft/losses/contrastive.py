"""Contrastive objectives on logits[i, j] = score(state-action i, goal j)."""

import jax
import jax.numpy as jnp


def contrastive_loss(logits):
    """Binary NCE: sum pairs per anchor, then mean anchors (not mean B²)."""
    labels = 2 * jnp.eye(logits.shape[0]) - 1
    return -jax.nn.log_sigmoid(labels * logits).sum(-1).mean()


def contrastive_objective(logits, name, logsumexp_penalty_coeff=0.0):
    """CRAFT loss swap; InfoNCE and penalty exactly follow JaxGCRL.

    Backward InfoNCE normalizes columns; the penalty normalizes ROWS,
    including upstream's 1e-6 shift inside logsumexp. No batch rescaling.
    """
    if name == "binary_nce":
        base = contrastive_loss(logits)
    elif name == "bwd_infonce":
        base = -jnp.mean(jnp.diag(logits) - jax.nn.logsumexp(logits, axis=0))
    else:
        raise ValueError(f"Unknown contrastive loss: {name}")
    penalty = jnp.zeros((), logits.dtype)
    if logsumexp_penalty_coeff != 0:
        penalty = logsumexp_penalty_coeff * jnp.mean(
            jax.nn.logsumexp(logits + 1e-6, axis=1) ** 2
        )
    return base + penalty, {"contrastive": base, "logsumexp_penalty": penalty}


def pairwise_auc(logits):
    """P(true goal outscores another sample's goal) over all off-diagonal pairs."""
    n = logits.shape[0]
    wins = (jnp.diag(logits)[:, None] > logits) & ~jnp.eye(n, dtype=bool)
    return wins.sum() / (n * (n - 1))
