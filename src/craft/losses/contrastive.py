"""Contrastive losses over BxB pairwise logits (binary NCE, balanced binary NCE, InfoNCE)."""

import jax
import jax.numpy as jnp

CONTRASTIVE_LOSSES = ("binary_nce", "balanced_binary_nce", "infonce")


def _binary_nce(logits):
    labels = 2 * jnp.eye(logits.shape[0], dtype=logits.dtype) - 1
    return -jax.nn.log_sigmoid(labels * logits).sum(-1).mean()


def _balanced_binary_nce(logits):
    n = logits.shape[0]
    eye = jnp.eye(n, dtype=logits.dtype)
    pos = -jax.nn.log_sigmoid(jnp.diag(logits)).mean()
    neg = (-jax.nn.log_sigmoid(-logits) * (1.0 - eye)).sum(-1).mean() / (n - 1)
    return 0.5 * (pos + neg)


def _infonce(logits):
    return -jnp.diag(jax.nn.log_softmax(logits, axis=-1)).mean()


def shortcut_resistant_loss(logits, kind, *, hardness=0.0, margin=0.0, decay=0.0):
    """Binary NCE that keeps learning from pairs an easy feature already separates.

    With one strongly predictive input group, most negatives are solved by it and
    the remaining inputs receive little gradient. No term reads the inputs:
    hardness  weighs the negatives of a row by softmax(hardness * logit), detached
              (hard-negative sampling, Robinson et al. 2021a);
    margin    lowers positive and raises negative logits by a constant (implicit
              feature modification for dot-product critics, Robinson et al. 2021b);
    decay     penalizes squared logits (spectral decoupling, Pezeshki et al. 2021).
    All zero gives the plain loss.
    """
    if kind not in ("binary_nce", "balanced_binary_nce"):
        raise ValueError("Shortcut-resistant terms need a binary NCE loss")
    n = logits.shape[0]
    eye = jnp.eye(n, dtype=bool)
    positives = jnp.diag(logits)
    weights = jax.nn.softmax(
        jnp.where(eye, -jnp.inf, hardness * jax.lax.stop_gradient(logits)), axis=-1
    )
    pos = -jax.nn.log_sigmoid(positives - margin).mean()
    neg = (weights * -jax.nn.log_sigmoid(-(logits + margin))).sum(-1).mean()
    size = 0.5 * (
        jnp.square(positives).mean() + (weights * jnp.square(logits)).sum(-1).mean()
    )
    if kind == "balanced_binary_nce":
        return 0.5 * (pos + neg) + decay * size
    return pos + (n - 1) * neg + decay * size


def contrastive_loss(logits, kind, *, symmetric=False):
    if kind == "binary_nce":
        fn = _binary_nce
    elif kind == "balanced_binary_nce":
        fn = _balanced_binary_nce
    elif kind == "infonce":
        fn = _infonce
    else:
        raise ValueError(
            f"Unknown contrastive_loss: {kind!r}; expected one of {CONTRASTIVE_LOSSES}"
        )
    loss = fn(logits)
    if symmetric:
        loss = 0.5 * (loss + fn(logits.T))
    return loss


def pairwise_auc(logits):
    """P(true goal outscores another sample's goal) over all off-diagonal pairs."""
    n = logits.shape[0]
    wins = (jnp.diag(logits)[:, None] > logits) & ~jnp.eye(n, dtype=bool)
    return wins.sum() / (n * (n - 1))
