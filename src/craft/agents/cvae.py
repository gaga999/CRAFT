"""CVAE baseline on the CRL latent: BC prior plus a KL-constrained guided actor.

In action mode prior and actor model pre-tanh actions. The prior fits
demonstrations by censored NLL. Both policies share the tanh transform,
so its Jacobian cancels in their KL. The representation stays unchanged.

Latent model (all latents [B,H,Z], one Gaussian per action token):
  posterior q(z | s, A)  shared CRL backbone; the critic head reads mu_q, so
                         phi depends on (s, A) only, never on a goal
  prior     p(z | s, g)  BC policy in latent space (goal-conditioned CVAE prior)
  actor     pi(z | s, g) guided policy, regularized toward the prior
  decoder   D(s, z)

Gradient ownership (all gradients of one step use pre-update parameters):
- representation (AdamW, kernels decayed): CRL on phi(mu_q) +
  reconstruction_weight * MSE(D(s, z ~ q), A) + kl_weight * KL(q || N(0, I)).
  As in SPiRL, the fixed N(0, I) sets the latent scale and bottleneck; the
  learned prior never moves the encoder. `goal_corruption` trains the critic
  on partly swapped goals. With `shift_weight`, the critic also
  rejects each positive goal with one object moved a few centimetres.
- prior: KL(sg q || p). No critic signal ever reaches the prior.
- actor: -score(s, mu_q(s, D(s, z ~ pi)), g) / sg(mean|score|)
  + sg(alpha) * KL(pi || sg p).
- alpha (log-parameterized): alpha * sg(target_kl - KL(pi || p)), SPiRL's
  dual update toward a target divergence.
KLs are analytic, averaged over the H*Z latent dimensions and the batch, so
`kl_weight` and `target_kl` are per dimension. The posterior and the actor
draw their reparameterization noise from the checkpointed `updates` stream.
Goals: value (geometric) goals for CRL; actor (uniform) goals for the prior
and the actor. Stages: representation (with the
prior) | actor | joint. With `actor_init: prior` the actor copies the prior's
weights once, before its first update.
"""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from craft.agents.common import FiniteUpdates, all_finite, optimizer
from craft.losses.action_prior import action_nll
from craft.losses.contrastive import (
    contrastive_loss,
    pairwise_auc,
    shortcut_resistant_loss,
)
from craft.losses.kl import gaussian_kl
from craft.losses.reconstruction import reconstruction_mse
from craft.models.cvae import GaussianPolicy, GaussianRepresentation, sample
from craft.models.representation import condition_dim, unit
from craft.policies.chunk import actor_condition

STAGES = ("representation", "actor", "joint")
EMA_MODULES = ("representation", "prior", "actor")
ACTOR_GRADIENT_METRICS = (
    "balance/grad_norm_q",
    "balance/grad_norm_bc",
    "balance/grad_norm_alpha_bc",
    "balance/grad_norm_actor_combined",
    "balance/q_to_bc",
    "balance/q_to_alpha_bc",
    "balance/q_bc_cosine",
    "balance/q_bc_cosine_valid",
)
sg = jax.lax.stop_gradient


class LogAlpha(nnx.Module):
    """The KL multiplier, optimized in log space so it stays positive."""

    def __init__(self, initial):
        self.value = nnx.Param(jnp.log(jnp.array(initial, jnp.float32)))

    def __call__(self):
        return jnp.exp(self.value[...])


def mean_kl(q, p):
    """Per-sample KL averaged over the H*Z latent dimensions -> [B]."""
    return gaussian_kl(q, p).mean((1, 2))


def standard_kl(q):
    """`mean_kl(q, N(0, I))` -> [B]."""
    return mean_kl(q, (jnp.zeros_like(q[0]), jnp.zeros_like(q[1])))


def _guided_score(rep, policy, states, z, goals):
    """Critic score of the chunk z executes, re-encoded under the true state."""
    return rep.score(states, rep.latent(states, policy.execute(rep, states, z)), goals)


def roundtrip_metrics(rep, states, actions, goals, action_variance):
    """Score drop and relative action MSE after one E -> D round-trip."""
    encoded = rep.latent(states, actions)
    reconstructed = rep.decode(states, encoded)
    reencoded = rep.latent(states, reconstructed)
    score_direct = rep.score(states, encoded, goals)
    score_roundtrip = rep.score(states, reencoded, goals)
    return {
        "rt_score_gap": (score_direct - score_roundtrip).mean(),
        "rt_mse": reconstruction_mse(actions, reconstructed) / action_variance,
    }


def _actor_term_gradients_pure(q_fn, kl_fn, graphdef, params, rest):
    """Differentiate guidance and KL terms wrt pure NNX param state."""
    gq = jax.grad(lambda p: q_fn(nnx.merge(graphdef, p, rest)))(params)
    kl, gbc = jax.value_and_grad(lambda p: kl_fn(nnx.merge(graphdef, p, rest)))(params)
    return gq, gbc, kl


def actor_term_gradients(q_fn, kl_fn, actor):
    """Compute pre-clip actor gradients of the guidance and KL terms separately."""
    graphdef, params, rest = nnx.split(actor, nnx.Param, ...)
    return _actor_term_gradients_pure(q_fn, kl_fn, graphdef, params, rest)


def actor_gradient_metrics(gq, gbc, alpha):
    """Norms, ratios and cosine similarity between guidance and BC-KL gradients."""
    eps = 1e-8
    q_norm, bc_norm = optax.tree.norm(gq), optax.tree.norm(gbc)
    weighted_norm = alpha * bc_norm
    combined = jax.tree.map(lambda q, bc: q + alpha * bc, gq, gbc)
    valid = (q_norm > eps) & (bc_norm > eps)
    denominator = jnp.where(valid, q_norm * bc_norm, 1.0)
    cosine = jnp.clip(optax.tree.vdot(gq, gbc) / denominator, -1.0, 1.0)
    values = (
        q_norm,
        bc_norm,
        weighted_norm,
        optax.tree.norm(combined),
        q_norm / (bc_norm + eps),
        q_norm / (weighted_norm + eps),
        jnp.where(valid, cosine, 0.0),
        valid.astype(jnp.float32),
    )
    return dict(zip(ACTOR_GRADIENT_METRICS, values, strict=True))


def kl_tracking_metrics(kl, alpha, target_kl, prior_kl=None):
    """KL target tracking diagnostics and relative KL ratios against the prior."""
    metrics = {
        "actor/alpha": alpha,
        "actor/kl": kl,
        "actor/target_kl": jnp.asarray(target_kl, dtype=kl.dtype),
        "actor/kl_tracking_error": kl - target_kl,
        "actor/alpha_kl": alpha * kl,
    }
    if prior_kl is not None:
        metrics["actor/target_to_prior_kl"] = target_kl / (prior_kl + 1e-8)
        metrics["actor/kl_to_prior_kl"] = kl / (prior_kl + 1e-8)
    return metrics


def noisy_goals(goals, key, scale, spread=0.0):
    """Add Gaussian noise whose std is drawn per sample from U(0, scale).

    With `spread`, an entry of batch std s gets the factor sqrt(1 - (s / spread)^2):
    full noise if it never varies, none if it varies by `spread` or more.
    """
    level, noise = jax.random.split(key)
    std = scale * jax.random.uniform(level, (len(goals), 1))
    if spread:
        std = std * jnp.sqrt(jnp.maximum(0.0, 1 - goals.var(0) / spread**2))
    return goals + std * jax.random.normal(noise, goals.shape)


def corrupt_goals(goals, key, share, mode):
    """Replace a random part of a `share` of goals by that of the next row."""
    pick, low, high = jax.random.split(key, 3)
    n, d = goals.shape
    if mode == "segment":
        ends = jax.random.randint(low, (2, n, 1), 0, d + 1)
        entry = jnp.arange(d)
        part = (entry >= ends.min(0)) & (entry < ends.max(0))
    else:
        rate = jax.random.uniform(low, (n, 1))
        part = jax.random.uniform(high, (n, d)) < rate
    part &= jax.random.uniform(pick, (n, 1)) < share
    return jnp.where(part, jnp.roll(goals, 1, 0), goals)


def shift_object(goals, key, objects, distance, extra=None):
    """Move one random object of every goal horizontally by a random distance.

    With `extra`, also return the goals moved further along the same direction
    by another random distance from that range.
    """
    start, size, count = objects
    which, angle, radius, more = jax.random.split(key, 4)
    n = len(goals)
    x = start + size * jax.random.randint(which, (n,), 0, count)
    angle = jax.random.uniform(angle, (n,), maxval=2 * jnp.pi)
    radius = jax.random.uniform(radius, (n,), minval=distance[0], maxval=distance[1])
    unit = jnp.stack([jnp.cos(angle), jnp.sin(angle)], 1)
    rows, cols = jnp.arange(n)[:, None], x[:, None] + jnp.arange(2)
    near = goals.at[rows, cols].add(radius[:, None] * unit)
    if extra is None:
        return near
    radius = radius + jax.random.uniform(more, (n,), minval=extra[0], maxval=extra[1])
    return near, goals.at[rows, cols].add(radius[:, None] * unit)


class CVAEAgent(FiniteUpdates, nnx.Module):
    STAGES = STAGES

    def __init__(self, observation_dim, action_dim, config, *, rngs, batch_size):
        self.representation = GaussianRepresentation(
            observation_dim, action_dim, config, rngs=rngs, batch_size=batch_size
        )
        self.policy_inputs = tuple(config["policy_inputs"])
        width = condition_dim(config, self.policy_inputs)
        self.prior = GaussianPolicy(
            observation_dim, width, action_dim, config, rngs=rngs
        )
        self.actor = GaussianPolicy(
            observation_dim, width, action_dim, config, rngs=rngs
        )
        self.prior_metric = (
            "prior/nll" if config["actor_output"] == "action" else "prior/kl"
        )
        self.alpha = LogAlpha(config["initial_alpha"])
        clip = config["max_grad_norm"]
        self.representation_optimizer = optimizer(
            self.representation, config["learning_rate"], config["weight_decay"], clip
        )
        self.prior_optimizer = optimizer(
            self.prior,
            config["prior_learning_rate"],
            config["policy_weight_decay"],
            clip,
        )
        self.actor_optimizer = optimizer(
            self.actor,
            config["actor_learning_rate"],
            config["policy_weight_decay"],
            clip,
        )
        self.alpha_optimizer = optimizer(
            self.alpha, config["alpha_learning_rate"], 0.0, clip
        )
        # False until the actor has copied the prior (actor_init: prior).
        self.actor_initialized = nnx.Variable(
            jnp.array(config["actor_init"] == "random")
        )
        self.observation_dim, self.action_dim = observation_dim, action_dim
        self.contrastive_loss = config["contrastive_loss"]
        self.contrastive_symmetric = config["contrastive_symmetric"]
        self.reconstruction_weight = config["reconstruction_weight"]
        self.kl_weight = config["kl_weight"]
        self.goal_consistency = config["goal_consistency"]
        self.compares_neighbors = config["goal_consistency"] > 0
        self.critic_goal_noise = config["critic_goal_noise"]
        self.policy_goal_noise = config["policy_goal_noise"]
        self.goal_noise_spread = config["goal_noise_spread"]
        self.adds_goal_noise = any((self.critic_goal_noise, self.policy_goal_noise))
        self.negative_hardness = config["negative_hardness"]
        self.logit_margin = config["logit_margin"]
        self.logit_decay = config["logit_decay"]
        self.resists_shortcuts = any(
            (self.negative_hardness, self.logit_margin, self.logit_decay)
        )
        self.goal_corruption = config["goal_corruption"]
        self.goal_corruption_mode = config["goal_corruption_mode"]
        self.corrupts_goals = config["goal_corruption"] > 0
        if config["goal_start"] >= observation_dim:
            raise ValueError("agent.goal_start leaves no goal entry")
        self.shift_weight = config["shift_weight"]
        self.shift_objects = tuple(config["shift_objects"])
        self.shift_range = tuple(config["shift_range"])
        self.shift_mode = config["shift_mode"]
        if self.shift_objects:
            start, size, count = self.shift_objects
            if start + size * count > observation_dim:
                raise ValueError("agent.shift_objects exceeds the observation")
        # Batches are i.i.d., so a prefix is an unbiased subsample; None: all.
        self.decoder_batch_size = config["decoder_batch_size"]
        self.actor_output = config["actor_output"]
        self.target_kl = config["target_kl"]
        self.alpha_learning_rate = float(config["alpha_learning_rate"])
        self.max_alpha = (
            None if config["max_alpha"] is None else float(config["max_alpha"])
        )
        self.actor_gradient_interval = 0
        # Hashable static tuple of
        # (name, initial_alpha, alpha_lr, target_kl, output_space, max_alpha).
        self.extra_actor_specs = tuple(
            (
                spec["name"],
                float(spec["initial_alpha"]),
                float(spec["alpha_learning_rate"]),
                float(spec["target_kl"]),
                self.actor_output
                if spec.get("output_space") is None
                else spec["output_space"],
                self.max_alpha
                if spec.get("max_alpha") is None
                else float(spec["max_alpha"]),
            )
            for spec in config["extra_actors"]
        )
        self.extra_actor_names = tuple(spec[0] for spec in self.extra_actor_specs)
        spaces = {self.actor_output, *(spec[4] for spec in self.extra_actor_specs)}
        self.has_dual_prior = len(spaces) > 1
        self.secondary_prior_attr = None
        if self.has_dual_prior:
            secondary_space = "action" if self.actor_output == "latent" else "latent"
            self.secondary_prior_attr = (
                "action_prior" if secondary_space == "action" else "latent_prior"
            )
            secondary_prior = GaussianPolicy(
                observation_dim,
                width,
                action_dim,
                config,
                rngs=rngs,
                output_space=secondary_space,
            )
            setattr(self, self.secondary_prior_attr, secondary_prior)
            setattr(
                self,
                f"{self.secondary_prior_attr}_optimizer",
                optimizer(
                    secondary_prior,
                    config["prior_learning_rate"],
                    config["policy_weight_decay"],
                    clip,
                ),
            )
        if self.extra_actor_names:
            # Clone `self.actor` for matching-space heads (zero extra init RNG).
            # Opposite-space heads share one template so all heads in that space
            # start identically under both actor_init=prior and actor_init=random.
            alt_template = None
            extra_actors = {}
            for name, _, _, _, head_space, _ in self.extra_actor_specs:
                if head_space == self.actor.output_space:
                    extra_actors[name] = nnx.clone(self.actor)
                else:
                    if alt_template is None:
                        alt_template = GaussianPolicy(
                            observation_dim,
                            width,
                            action_dim,
                            config,
                            rngs=rngs,
                            output_space=head_space,
                        )
                    extra_actors[name] = nnx.clone(alt_template)
            self.extra_actors = nnx.Dict(extra_actors)
            self.extra_alphas = nnx.Dict(
                {
                    name: LogAlpha(init_alpha)
                    for name, init_alpha, _, _, _, _ in self.extra_actor_specs
                }
            )
            self.extra_actor_optimizers = nnx.Dict(
                {
                    name: optimizer(
                        self.extra_actors[name],
                        config["actor_learning_rate"],
                        config["policy_weight_decay"],
                        clip,
                    )
                    for name in self.extra_actor_names
                }
            )
            self.extra_alpha_optimizers = nnx.Dict(
                {
                    name: optimizer(self.extra_alphas[name], alpha_lr, 0.0, clip)
                    for name, _, alpha_lr, _, _, _ in self.extra_actor_specs
                }
            )
            self.extra_rejected_steps = nnx.Dict(
                {
                    name: nnx.Variable(jnp.array(0, jnp.int32))
                    for name in self.extra_actor_names
                }
            )
        # Averaged weights for evaluation only; training never reads them.
        self.policy_ema = config["policy_ema"]
        if self.policy_ema:
            self.ema = nnx.Dict(
                {name: nnx.clone(getattr(self, name)) for name in EMA_MODULES}
            )
        self.rngs = rngs
        self.step = nnx.Variable(jnp.array(0, jnp.int32))

    @classmethod
    def create(cls, observation_dim, action_dim, config, *, rngs, batch_size=256):
        from craft.config import validate_agent

        validate_agent(config)
        if min(observation_dim, action_dim) > 0 and batch_size >= 2:
            return cls(
                observation_dim, action_dim, config, rngs=rngs, batch_size=batch_size
            )
        raise ValueError("Positive dimensions and batch_size >= 2 required")

    # Objectives -----------------------------------------------------------

    def condition(self, states, goals):
        return actor_condition(self.representation, states, goals, self.policy_inputs)

    def representation_terms(self, rep, batch, key):
        """Unweighted CRL, reconstruction and KL(q || N(0, I))."""
        s, a = batch["observations"], batch["action_chunks"]
        q = rep.posterior(s, a)
        goals = batch["value_goals"]
        if self.corrupts_goals:
            goals = corrupt_goals(
                goals,
                jax.random.fold_in(key, 2),
                self.goal_corruption,
                self.goal_corruption_mode,
            )
        if self.adds_goal_noise:
            goals = noisy_goals(
                goals,
                jax.random.fold_in(key, 3),
                self.critic_goal_noise,
                self.goal_noise_spread,
            )
        logits = rep.critic_logits(s, q[0], goals)
        if self.resists_shortcuts:
            loss = partial(
                shortcut_resistant_loss,
                hardness=self.negative_hardness,
                margin=self.logit_margin,
                decay=self.logit_decay,
            )
        else:
            loss = partial(contrastive_loss, symmetric=self.contrastive_symmetric)
        crl = sum(loss(x, self.contrastive_loss) for x in logits) / len(logits)
        n = self.decoder_batch_size
        rec = reconstruction_mse(rep.decode(s[:n], sample(q, key)[:n]), a[:n])
        kl = standard_kl(q).mean()
        terms = {"crl": crl, "rec": rec, "kl": kl}
        if self.compares_neighbors:
            goal, later = batch["value_goals"], batch["neighbor_goals"]
            cosine = [
                (unit(c.goal(goal)) * unit(c.goal(later))).sum(-1)
                for c in (rep, *rep.critics)
            ]
            terms["consistency"] = 1 - jnp.stack(cosine).mean()
        if self.shift_objects:
            shift = jax.random.fold_in(key, 1)
            goal = batch["value_goals"]
            if self.shift_mode == "rank":
                # Scores must fall with the distance of one object from its goal.
                near, far = shift_object(
                    goal, shift, self.shift_objects, self.shift_range, self.shift_range
                )
                true, near, far = (
                    rep.paired_logits(s, q[0], g) for g in (goal, near, far)
                )
                rank = jax.nn.softplus(near - true) + jax.nn.softplus(far - near)
                terms["shift"] = rank.mean()
            else:
                shifted = shift_object(
                    goal, shift, self.shift_objects, self.shift_range
                )
                # [members, B] logits of the moved goal; all are negatives.
                logits = rep.paired_logits(s, q[0], shifted)
                terms["shift"] = jax.nn.softplus(logits).mean()
        return terms, q

    def representation_objective(self, rep, batch, key):
        terms, q = self.representation_terms(rep, batch, key)
        loss = (
            terms["crl"]
            + self.reconstruction_weight * terms["rec"]
            + self.kl_weight * terms["kl"]
            + self.goal_consistency * terms.get("consistency", 0.0)
            + self.shift_weight * terms.get("shift", 0.0)
        )
        return loss, (terms, q)

    def _prior_for_space(self, space):
        if self.prior.output_space == space:
            return self.prior
        if self.secondary_prior_attr is not None:
            sec = getattr(self, self.secondary_prior_attr)
            if sec.output_space == space:
                return sec
        raise ValueError(f"Agent has no {space!r} prior")

    def prior_loss_for(self, module, actions, posterior, distribution):
        if module.output_space == "action":
            return action_nll(actions, distribution)
        return mean_kl(posterior, distribution).mean()

    def prior_loss(self, actions, posterior, prior):
        return self.prior_loss_for(self.prior, actions, posterior, prior)

    def guided_score(self, states, z, goals, policy=None):
        """Critic score of the chunk z executes, re-encoded under the true state."""
        return _guided_score(
            self.representation,
            self.actor if policy is None else policy,
            states,
            z,
            goals,
        )

    def actor_terms(self, actor, states, goals, condition, prior, key, seen=None):
        """Normalized guidance loss and per-sample KL(pi || prior) [B].

        `seen`: the goals as the policies read them; the critic scores `goals`.
        """
        pi = actor(states, goals if seen is None else seen, condition)
        score = self.guided_score(states, sample(pi, key), goals, policy=actor)
        q_loss = -score.mean() / sg(jnp.abs(score).mean() + 1e-6)
        return q_loss, mean_kl(pi, prior), score

    # Updates ----------------------------------------------------------------

    def train_step(self, batch, stage):
        """Trace-time update that mutates this (merged) agent; caller commits."""
        self._check_stage(stage)
        rep = self.representation
        s, a, goals = (
            batch["observations"],
            batch["action_chunks"],
            batch["actor_goals"],
        )
        seen = goals
        if self.adds_goal_noise:
            seen = noisy_goals(
                goals,
                self.rngs.updates(),
                self.policy_goal_noise,
                self.goal_noise_spread,
            )
        condition = self.condition(s, seen)
        prior = sg(self.prior(s, seen, condition))
        priors_by_space = {self.prior.output_space: prior}
        if self.secondary_prior_attr is not None:
            sec_prior = getattr(self, self.secondary_prior_attr)
            priors_by_space[sec_prior.output_space] = sg(
                sec_prior(s, seen, condition)
            )
        metrics, grads = {}, {}
        latent_prior_kl = None
        if stage != "actor":
            key = self.rngs.updates()
            (_, (terms, q)), grads["representation"] = nnx.value_and_grad(
                lambda m: self.representation_objective(m, batch, key),
                has_aux=True,
            )(rep)
            q = sg(q)
            prior_loss, grads["prior"] = nnx.value_and_grad(
                lambda m: self.prior_loss_for(m, a, q, m(s, seen, condition))
            )(self.prior)
            if self.prior.output_space == "latent":
                latent_prior_kl = prior_loss
            metrics.update(
                {
                    "critic/loss_train": terms["crl"],
                    "decoder/rec_train": terms["rec"],
                    "latent/kl_train": terms["kl"],
                    f"{self.prior_metric}_train": prior_loss,
                    "balance/grad_norm_representation_train": optax.tree.norm(
                        grads["representation"]
                    ),
                    "balance/grad_norm_prior_train": optax.tree.norm(grads["prior"]),
                }
            )
            if self.secondary_prior_attr is not None:
                sec_prior = getattr(self, self.secondary_prior_attr)
                sec_loss, grads[self.secondary_prior_attr] = nnx.value_and_grad(
                    lambda m: self.prior_loss_for(m, a, q, m(s, seen, condition))
                )(sec_prior)
                sec_metric = (
                    "prior/nll" if sec_prior.output_space == "action" else "prior/kl"
                )
                if sec_prior.output_space == "latent":
                    latent_prior_kl = sec_loss
                metrics[f"{sec_metric}_train"] = sec_loss
                metrics[f"balance/grad_norm_{self.secondary_prior_attr}_train"] = (
                    optax.tree.norm(grads[self.secondary_prior_attr])
                )
            if "consistency" in terms:
                metrics["critic/goal_consistency_train"] = terms["consistency"]
            if "shift" in terms:
                metrics["critic/shift_loss_train"] = terms["shift"]
            if rep.similarity == "cosine":
                metrics["critic/scale_train"] = rep.temperature()
        extra_updates = []
        extra_metrics = {}
        extra_diagnostics = {}
        if stage != "representation":
            key = self.rngs.updates()
            alpha = self.alpha()
            n = self.decoder_batch_size
            states, targets, inputs, features = jax.tree.map(
                lambda x: x[:n],
                (s, batch.get("guidance_goals", goals), seen, condition),
            )
            references = {
                space: jax.tree.map(lambda x: x[:n], dist)
                for space, dist in priors_by_space.items()
            }
            # The joint stage already encoded the data chunk with these weights.
            data_latent = rep.latent(states, a[:n]) if stage == "actor" else q[0][:n]
            data_score = rep.score(states, data_latent, targets)
            step_prior_kl_by_space = {
                "latent": None if stage == "actor" else latent_prior_kl,
                "action": None,
            }

            def head_value_and_grad(actor_module, head_alpha):
                ref = references[actor_module.output_space]

                def objective(actor):
                    q_loss, kl, score = self.actor_terms(
                        actor, states, targets, features, ref, key, inputs
                    )
                    return q_loss + sg(head_alpha) * kl.mean(), (
                        q_loss,
                        kl.mean(),
                        score,
                    )

                return nnx.value_and_grad(objective, has_aux=True)(actor_module)

            (_, (q_loss, kl, score)), grads["actor"] = head_value_and_grad(
                self.actor, alpha
            )
            if self.alpha_learning_rate > 0.0:
                grads["alpha"] = nnx.grad(lambda m: m() * sg(self.target_kl - kl))(
                    self.alpha
                )
            metrics.update(
                {
                    "actor/q_loss_train": q_loss,
                    "actor/kl_train": kl,
                    "actor/alpha_train": alpha,
                    "actor/score_gain_train": (score - data_score).mean(),
                    "balance/grad_norm_actor_train": optax.tree.norm(grads["actor"]),
                }
            )

            # Evaluate all auxiliary heads against the same pre-update representation,
            # matching-space prior, batch and sampled reparameterization key.
            extra_kl_info = {}
            for (
                name,
                _,
                h_alpha_lr,
                h_target_kl,
                h_space,
                h_max_alpha,
            ) in self.extra_actor_specs:
                h_actor = self.extra_actors[name]
                h_alpha_mod = self.extra_alphas[name]
                h_alpha = h_alpha_mod()
                (_, (h_q_loss, h_kl, h_score)), h_actor_grad = head_value_and_grad(
                    h_actor, h_alpha
                )
                h_alpha_grad = (
                    nnx.grad(lambda m: m() * sg(h_target_kl - h_kl))(h_alpha_mod)
                    if h_alpha_lr > 0.0
                    else None
                )
                h_raw_metrics = {
                    "actor/q_loss_train": h_q_loss,
                    "actor/kl_train": h_kl,
                    "actor/alpha_train": h_alpha,
                    "actor/score_gain_train": (h_score - data_score).mean(),
                    "balance/grad_norm_actor_train": optax.tree.norm(h_actor_grad),
                }
                h_finite = all_finite((h_actor_grad, h_raw_metrics))
                if h_alpha_grad is not None:
                    h_finite = h_finite & all_finite(h_alpha_grad)
                for m_key, m_val in h_raw_metrics.items():
                    extra_metrics[f"heads/{name}/{m_key}"] = jnp.where(
                        jnp.isfinite(m_val), m_val, jnp.zeros_like(m_val)
                    )
                extra_kl_info[name] = (h_kl, h_alpha, h_target_kl, h_space, h_finite)
                extra_updates.append(
                    (name, h_actor_grad, h_alpha_grad, h_max_alpha, h_finite)
                )

            if self.actor_gradient_interval:
                # Split before jax.lax.cond so gradients trace cleanly inside the
                # branch, reusing pre-update weights, batch, goals and key with no RNG use.
                actor_graph, actor_params, actor_rest = nnx.split(
                    self.actor, nnx.Param, ...
                )
                rep_graph, rep_state = nnx.split(rep)
                extra_splits = [
                    nnx.split(self.extra_actors[name], nnx.Param, ...)
                    for name in self.extra_actor_names
                ]
                extra_graphs = tuple(split[0] for split in extra_splits)
                extra_spaces = tuple(spec[4] for spec in self.extra_actor_specs)
                extra_inputs = tuple(
                    (split[1], split[2], extra_kl_info[name][1])
                    for name, split in zip(
                        self.extra_actor_names, extra_splits, strict=True
                    )
                )

                def measure(a_params, a_rest, r_state, aux_inputs):
                    rep_local = nnx.merge(rep_graph, r_state)

                    def measure_one(graph, params, rest, head_alpha, head_ref):
                        def q_only(actor):
                            pi = actor(states, inputs, features)
                            sc = _guided_score(
                                rep_local, actor, states, sample(pi, key), targets
                            )
                            return -sc.mean() / sg(jnp.abs(sc).mean() + 1e-6)

                        def kl_only(actor):
                            return mean_kl(
                                actor(states, inputs, features), head_ref
                            ).mean()

                        gq, gbc, _ = _actor_term_gradients_pure(
                            q_only, kl_only, graph, params, rest
                        )
                        return actor_gradient_metrics(gq, gbc, head_alpha)

                    primary_diag = measure_one(
                        actor_graph,
                        a_params,
                        a_rest,
                        alpha,
                        references[self.actor.output_space],
                    )
                    aux_diags = tuple(
                        measure_one(g, p, r, a, references[sp])
                        for g, sp, (p, r, a) in zip(
                            extra_graphs, extra_spaces, aux_inputs, strict=True
                        )
                    )
                    return primary_diag, aux_diags

                def zero_diag(*_):
                    zero = dict.fromkeys(ACTOR_GRADIENT_METRICS, jnp.float32(0))
                    return zero, tuple(dict(zero) for _ in self.extra_actor_names)

                due = (self.step[...] + 1) % self.actor_gradient_interval == 0
                diagnostics, aux_diags = jax.lax.cond(
                    due,
                    measure,
                    zero_diag,
                    actor_params,
                    actor_rest,
                    rep_state,
                    extra_inputs,
                )
                diagnostics.update(
                    kl_tracking_metrics(
                        kl,
                        alpha,
                        self.target_kl,
                        prior_kl=step_prior_kl_by_space[self.actor.output_space],
                    )
                )
                metrics["actor_diagnostics"] = {
                    f"{k}_train": value for k, value in diagnostics.items()
                }
                for name, h_diag in zip(self.extra_actor_names, aux_diags, strict=True):
                    h_kl, h_alpha, h_target_kl, h_space, _ = extra_kl_info[name]
                    h_diag = dict(h_diag)
                    h_diag.update(
                        kl_tracking_metrics(
                            h_kl,
                            h_alpha,
                            h_target_kl,
                            prior_kl=step_prior_kl_by_space[h_space],
                        )
                    )
                    for k, value in h_diag.items():
                        extra_diagnostics[f"heads/{name}/{k}_train"] = jnp.where(
                            jnp.isfinite(value), value, jnp.zeros_like(value)
                        )
        # Core finiteness depends strictly on core gradients/metrics and the batch,
        # so an overflowing auxiliary head never rejects shared representation steps.
        finite = all_finite((grads, metrics, batch))
        for name, grad in grads.items():
            getattr(self, f"{name}_optimizer").update(getattr(self, name), grad)
        if stage != "representation" and self.max_alpha is not None:
            if "alpha" in grads:
                log_cap = jnp.log(jnp.array(self.max_alpha, jnp.float32))
                raw_val = self.alpha.value[...]
                clamped = (raw_val > log_cap).astype(jnp.float32)
                self.alpha.value[...] = jnp.minimum(raw_val, log_cap)
            else:
                clamped = jnp.float32(0.0)
            metrics["actor/alpha_clamped_train"] = clamped
        for name in grads:
            finite = (
                finite
                & all_finite(nnx.state(getattr(self, name)))
                & all_finite(nnx.state(getattr(self, f"{name}_optimizer")))
            )
        if stage != "representation":
            finite = (
                finite
                & all_finite(nnx.state(self.alpha))
                & jnp.isfinite(self.alpha())
            )

        def rollback_if_failed(module, old_state, ok):
            nnx.update(
                module,
                jax.tree.map(
                    lambda new, old: jnp.where(ok, new, old),
                    nnx.to_pure_dict(nnx.state(module)),
                    old_state,
                ),
            )

        for name, h_actor_grad, h_alpha_grad, h_max_alpha, h_finite in extra_updates:
            actor_mod = self.extra_actors[name]
            actor_opt = self.extra_actor_optimizers[name]
            alpha_mod = self.extra_alphas[name]
            alpha_opt = self.extra_alpha_optimizers[name]

            old_actor = nnx.to_pure_dict(nnx.state(actor_mod))
            old_actor_opt = nnx.to_pure_dict(nnx.state(actor_opt))
            actor_opt.update(actor_mod, h_actor_grad)
            post_actor_finite = all_finite(nnx.state(actor_mod)) & all_finite(
                nnx.state(actor_opt)
            )

            if h_alpha_grad is not None:
                old_alpha = nnx.to_pure_dict(nnx.state(alpha_mod))
                old_alpha_opt = nnx.to_pure_dict(nnx.state(alpha_opt))
                alpha_opt.update(alpha_mod, h_alpha_grad)
                raw_val = alpha_mod.value[...]
                if h_max_alpha is not None:
                    log_cap = jnp.log(jnp.array(h_max_alpha, jnp.float32))
                    clamped_raw = raw_val > log_cap
                    alpha_mod.value[...] = jnp.minimum(raw_val, log_cap)
                else:
                    clamped_raw = jnp.array(False)
                post_alpha_finite = (
                    all_finite(nnx.state(alpha_mod))
                    & all_finite(nnx.state(alpha_opt))
                    & jnp.isfinite(alpha_mod())
                )
            else:
                clamped_raw = jnp.array(False)
                post_alpha_finite = jnp.isfinite(alpha_mod())

            step_ok = h_finite & post_actor_finite & post_alpha_finite
            rollback_if_failed(actor_mod, old_actor, step_ok)
            rollback_if_failed(actor_opt, old_actor_opt, step_ok)
            if h_alpha_grad is not None:
                rollback_if_failed(alpha_mod, old_alpha, step_ok)
                rollback_if_failed(alpha_opt, old_alpha_opt, step_ok)
            if h_max_alpha is not None:
                extra_metrics[f"heads/{name}/actor/alpha_clamped_train"] = (
                    step_ok & clamped_raw
                ).astype(jnp.float32)
            extra_metrics[f"heads/{name}/numerics/finite_train"] = step_ok.astype(
                jnp.float32
            )
            self.extra_rejected_steps[name][...] = self.extra_rejected_steps[name][
                ...
            ] + (~step_ok).astype(jnp.int32)
            extra_metrics[f"heads/{name}/numerics/rejected_steps_train"] = (
                self.extra_rejected_steps[name][...].astype(jnp.float32)
            )
        if extra_metrics:
            metrics.update(extra_metrics)
        if extra_diagnostics:
            metrics["actor_diagnostics"].update(extra_diagnostics)
        self.step[...] += 1
        if self.policy_ema:
            self._update_ema()
        return metrics, finite

    def _update_ema(self):
        # The warm-up keeps the random initialization out of the average.
        step = self.step[...].astype(jnp.float32)
        decay = jnp.minimum(self.policy_ema, (1 + step) / (10 + step))
        for name in EMA_MODULES:
            average = nnx.state(self.ema[name], nnx.Param)
            current = nnx.state(getattr(self, name), nnx.Param)
            nnx.update(
                self.ema[name],
                jax.tree.map(
                    lambda m, x: decay * m + (1 - decay) * x, average, current
                ),
            )

    def _initialize_actor(self, stage):
        """Copy the matching-space prior into every actor head once, before its first update."""
        if stage != "representation" and not bool(self.actor_initialized[...]):
            prior_params = {
                self.prior.output_space: nnx.state(self.prior, nnx.Param)
            }
            if self.secondary_prior_attr is not None:
                sec = getattr(self, self.secondary_prior_attr)
                prior_params[sec.output_space] = nnx.state(sec, nnx.Param)
            nnx.update(self.actor, nnx.clone(prior_params[self.actor.output_space]))
            for name in self.extra_actor_names:
                head = self.extra_actors[name]
                nnx.update(head, nnx.clone(prior_params[head.output_space]))
            self.actor_initialized[...] = jnp.array(True)

    def update(self, batch, *, stage="joint"):
        self._check_stage(stage)
        self._initialize_actor(stage)
        return super().update(batch, stage=stage)

    def update_chunk(self, batches, *, stage="joint"):
        self._check_stage(stage)
        self._initialize_actor(stage)
        return super().update_chunk(batches, stage=stage)

    # Inference and diagnostics ---------------------------------------------

    def _resolve_policy_module(self, source):
        if source in ("actor", "prior"):
            modules = (
                self.ema
                if self.policy_ema
                else {name: getattr(self, name) for name in EMA_MODULES}
            )
            return modules["representation"], modules[source]
        if source in ("prior_latent", "prior_action"):
            space = source.removeprefix("prior_")
            prior_mod = self._prior_for_space(space)
            if self.policy_ema and prior_mod is self.prior:
                return self.ema["representation"], self.ema["prior"]
            return self.representation, prior_mod
        if source.startswith("head:"):
            head = source.removeprefix("head:")
            if head in self.extra_actor_names:
                return self.representation, self.extra_actors[head]
        raise ValueError(
            "policy source must be actor|prior|prior_latent|prior_action or head:<name> for a configured extra actor"
        )

    def policy(self, source="actor", latent="mean", candidates=1):
        """Snapshot of current weights as `(observations, goals, key) -> chunk`.

        `source`: the guided actor, the BC prior (`prior`, `prior_latent`,
        `prior_action`), or `head:<name>` for an auxiliary actor head.
        `latent`: the Gaussian mean (deterministic; `key` unused) or a sample
        drawn with `key`. `candidates` > 1 adds sampled candidates to the
        chosen one and executes the chunk with the highest guidance score.
        Reads the averaged weights when `policy_ema` is set. Create a new
        policy after further updates.
        """
        if latent not in ("mean", "sample"):
            raise ValueError("policy latent must be mean|sample")
        if type(candidates) is not int or candidates < 1:
            raise ValueError("candidates must be an integer >= 1")
        rep_module, policy_module = self._resolve_policy_module(source)
        rep_graph, rep_state = nnx.split(rep_module)
        policy_graph, policy_state = nnx.split(policy_module)
        act = _compiled_act(
            rep_graph, policy_graph, self.policy_inputs, latent, candidates
        )

        def policy(observations, goals, key=None):
            if key is None and (latent == "sample" or candidates > 1):
                raise ValueError("Sampled latents need a key")
            return act(
                rep_state,
                policy_state,
                observations,
                goals,
                key,
            )

        return policy

    @nnx.jit
    def validation_metrics(self, batch, key, horizon_batches):
        """Validation-split diagnostics; each metric targets one failure mode.

        critic: generalization, horizon (auc_<k>), action use.
        decoder/latent: reconstruction, latent use, posterior collapse,
          latent scale drift, posterior noise.
        prior / actor: real gain over data under the critic, distance from
          data actions, goal use; actor also: off the encoder's image,
          sampled-vs-mean execution, spread relative to the prior.
        balance: gradient ratios of the representation's and actor's terms.
        """
        rep = self.representation
        s, a = batch["observations"], batch["action_chunks"]
        goals = batch["actor_goals"]
        roll = partial(jnp.roll, shift=1, axis=0)
        rec_key, actor_key, sample_key = jax.random.split(key, 3)
        condition = self.condition(s, goals)
        prior = self.prior(s, goals, condition)
        priors_by_space = {self.prior.output_space: prior}
        sec_prior_mod = (
            None
            if self.secondary_prior_attr is None
            else getattr(self, self.secondary_prior_attr)
        )
        sec_prior = None
        if sec_prior_mod is not None:
            sec_prior = sec_prior_mod(s, goals, condition)
            priors_by_space[sec_prior_mod.output_space] = sec_prior
        pi = self.actor(s, goals, condition)
        q = rep.posterior(s, a)
        mu, es = q[0], rep.state_features(s)
        phi = rep.embed(mu, es)
        logits = rep.logits(phi, rep.goal(batch["value_goals"]), pairwise=True)
        action_effect = jnp.linalg.norm(
            phi - rep.embed(rep.latent(s, roll(a)), es), axis=-1
        ).mean()
        state_effect = jnp.linalg.norm(
            phi - rep.embed(rep.latent(roll(s), a), rep.state_features(roll(s))),
            axis=-1,
        ).mean()
        action_variance = a.reshape(-1, a.shape[-1]).var(0).mean() + 1e-8
        latent_variance = mu.var(0)  # [H, Z] spread of mu_q across samples
        rec = reconstruction_mse(rep.decode(s, mu), a)
        data_score = rep.score(s, mu, goals)
        data_rt = roundtrip_metrics(rep, s, a, goals, action_variance)

        def policy_metrics(module, distribution):
            mean = distribution[0]
            actions = module.execute(rep, s, mean)
            sampled_actions = module.execute(
                rep, s, sample(distribution, sample_key)
            )
            swapped_goals = roll(goals)
            swapped = module.execute(
                rep, s, module(s, swapped_goals, self.condition(s, swapped_goals))[0]
            )
            rt = roundtrip_metrics(rep, s, actions, goals, action_variance)
            sample_rt = roundtrip_metrics(
                rep, s, sampled_actions, goals, action_variance
            )
            return actions, {
                "score_gain": (
                    self.guided_score(s, mean, goals, policy=module) - data_score
                ).mean(),
                "action_mse_rel": reconstruction_mse(actions, a) / action_variance,
                "goal_sensitivity": reconstruction_mse(actions, swapped)
                / action_variance,
                **rt,
                "sample_rt_score_gap": sample_rt["rt_score_gap"],
                "sample_rt_mse": sample_rt["rt_mse"],
            }

        _, prior_info = policy_metrics(self.prior, prior)
        sec_prior_info = (
            None
            if sec_prior_mod is None
            else policy_metrics(sec_prior_mod, sec_prior)[1]
        )
        actor_actions, actor_info = policy_metrics(self.actor, pi)
        # Dimensions whose spread across samples exceeds the posterior noise:
        # they carry information about (s, A). Scale-free.
        active = latent_variance > jnp.exp(2 * q[1]).mean(0)
        sampled_score = self.guided_score(s, sample(pi, sample_key), goals)

        # Gradient balance of the training terms (pre-clip, as weighted).
        def rep_grad(term, weight):
            def f(model):
                terms, _ = self.representation_terms(model, batch, rec_key)
                return weight * terms[term]

            grad = nnx.grad(f)(rep)
            return optax.tree.norm((grad["backbone"], grad["latent_projection"]))

        crl_grad = rep_grad("crl", 1.0)
        rec_grad = rep_grad("rec", self.reconstruction_weight)
        kl_grad = rep_grad("kl", self.kl_weight)
        alpha = self.alpha()
        prior_loss = self.prior_loss_for(self.prior, a, q, prior)
        val_prior_kl_by_space = {
            "latent": prior_loss if self.prior.output_space == "latent" else None,
            "action": None,
        }
        gq, gbc, val_actor_kl = actor_term_gradients(
            lambda actor: self.actor_terms(
                actor, s, goals, condition, sg(prior), actor_key
            )[0],
            lambda actor: mean_kl(actor(s, goals, condition), sg(prior)).mean(),
            self.actor,
        )
        actor_grad_info = actor_gradient_metrics(gq, gbc, alpha)

        metrics = {
            "critic/loss": contrastive_loss(
                logits, self.contrastive_loss, symmetric=self.contrastive_symmetric
            ),
            "critic/action_to_state_effect": action_effect / (state_effect + 1e-8),
            "decoder/rec": rec,
            "decoder/rec_to_shuffled": rec
            / (reconstruction_mse(rep.decode(s, roll(mu)), a) + 1e-8),
            "data/rt_score_gap": data_rt["rt_score_gap"],
            "data/rt_mse": data_rt["rt_mse"],
            "latent/kl": standard_kl(q).mean(),
            "latent/active_fraction": active.mean(),
            "latent/mu_rms": jnp.sqrt(jnp.square(mu).mean()),
            "latent/posterior_std": jnp.exp(q[1]).mean(),
            self.prior_metric: prior_loss,
            "actor/sample_score_drop": (
                self.guided_score(s, pi[0], goals) - sampled_score
            ).mean(),
            "actor/std_ratio": (jnp.exp(pi[1]) / jnp.exp(prior[1])).mean(),
            "balance/crl_to_rec": crl_grad / (rec_grad + 1e-8),
            "balance/crl_to_kl": crl_grad / (kl_grad + 1e-8),
            "balance/q_to_kl": actor_grad_info["balance/q_to_alpha_bc"],
        }
        if sec_prior_mod is not None:
            sec_loss = self.prior_loss_for(sec_prior_mod, a, q, sec_prior)
            sec_metric = (
                "prior/nll" if sec_prior_mod.output_space == "action" else "prior/kl"
            )
            metrics[sec_metric] = sec_loss
            if sec_prior_mod.output_space == "latent":
                val_prior_kl_by_space["latent"] = sec_loss
        if self.actor.output_space == "latent":
            cycle = rep.latent(s, actor_actions)
            # Over active dimensions only: the decoder ignores inactive ones,
            # whose near-zero spread would otherwise inflate the ratio.
            metrics["actor/cycle_mse_rel"] = (
                jnp.square(cycle - pi[0]).mean(0) * active
            ).sum() / ((latent_variance * active).sum() + 1e-8)
        else:
            metrics["actor/kl"] = val_actor_kl
            metrics["actor/weighted_kl"] = alpha * val_actor_kl
        metrics.update({f"prior/{k}": v for k, v in prior_info.items()})
        if sec_prior_mod is not None:
            metrics.update(
                {f"prior_{self.prior.output_space}/{k}": v for k, v in prior_info.items()}
            )
            metrics.update(
                {
                    f"prior_{sec_prior_mod.output_space}/{k}": v
                    for k, v in sec_prior_info.items()
                }
            )
        metrics.update({f"actor/{k}": v for k, v in actor_info.items()})
        if self.actor_gradient_interval:
            metrics.update(actor_grad_info)
            metrics.update(
                kl_tracking_metrics(
                    val_actor_kl,
                    alpha,
                    self.target_kl,
                    prior_kl=val_prior_kl_by_space[self.actor.output_space],
                )
            )
        for name, _, _, h_target_kl, h_space, _ in self.extra_actor_specs:
            h_actor = self.extra_actors[name]
            h_alpha = self.extra_alphas[name]()
            h_prior = priors_by_space[h_space]
            h_pi = h_actor(s, goals, condition)
            h_actions, h_info = policy_metrics(h_actor, h_pi)
            h_sampled_score = self.guided_score(
                s, sample(h_pi, sample_key), goals, policy=h_actor
            )
            h_gq, h_gbc, h_val_kl = actor_term_gradients(
                lambda actor: self.actor_terms(
                    actor, s, goals, condition, sg(h_prior), actor_key
                )[0],
                lambda actor: mean_kl(actor(s, goals, condition), sg(h_prior)).mean(),
                h_actor,
            )
            h_grad_info = actor_gradient_metrics(h_gq, h_gbc, h_alpha)
            head_metrics = {
                "actor/sample_score_drop": (
                    self.guided_score(s, h_pi[0], goals, policy=h_actor)
                    - h_sampled_score
                ).mean(),
                "actor/std_ratio": (
                    jnp.exp(h_pi[1]) / jnp.exp(h_prior[1])
                ).mean(),
                "balance/q_to_kl": h_grad_info["balance/q_to_alpha_bc"],
            }
            if h_space == "latent":
                h_cycle = rep.latent(s, h_actions)
                head_metrics["actor/cycle_mse_rel"] = (
                    jnp.square(h_cycle - h_pi[0]).mean(0) * active
                ).sum() / ((latent_variance * active).sum() + 1e-8)
            else:
                head_metrics["actor/kl"] = h_val_kl
                head_metrics["actor/weighted_kl"] = h_alpha * h_val_kl
            head_metrics.update({f"actor/{k}": v for k, v in h_info.items()})
            if self.actor_gradient_interval:
                head_metrics.update(h_grad_info)
                head_metrics.update(
                    kl_tracking_metrics(
                        h_val_kl,
                        h_alpha,
                        h_target_kl,
                        prior_kl=val_prior_kl_by_space[h_space],
                    )
                )
            h_val_finite = (
                all_finite(head_metrics)
                & jnp.isfinite(h_alpha)
                & all_finite(h_grad_info)
            )
            prefix = f"heads/{name}"
            metrics[f"{prefix}/numerics/finite"] = h_val_finite.astype(jnp.float32)
            for k, v in head_metrics.items():
                metrics[f"{prefix}/{k}"] = jnp.where(
                    jnp.isfinite(v), v, jnp.zeros_like(v)
                )
        for offset, horizon in horizon_batches.items():
            horizon_logits = rep.logits(
                rep.phi(horizon["observations"], horizon["action_chunks"]),
                rep.goal(horizon["value_goals"]),
                pairwise=True,
            )
            metrics[f"critic/auc_{offset}"] = pairwise_auc(horizon_logits)
        return {f"{k}_val": v for k, v in metrics.items()}


@lru_cache(maxsize=32)
def _compiled_act(rep_graph, policy_graph, inputs, latent, candidates):
    # Graphs are bound once per policy snapshot: as static arguments they
    # would be rehashed on every rollout step (~0.9 ms per call).
    return jax.jit(partial(_act, rep_graph, policy_graph, inputs, latent, candidates))


def _best_candidate(rep, module, distribution, observations, goals, key, latent, n):
    """Per observation, the candidate the (minimum) critic scores highest."""
    b = observations.shape[0]
    repeated = jax.tree.map(lambda x: jnp.repeat(x, n, 0), distribution)
    z = sample(repeated, key)
    if latent == "mean":
        z = z.at[::n].set(distribution[0])
    states, targets = jnp.repeat(observations, n, 0), jnp.repeat(goals, n, 0)
    actions = module.execute(rep, states, z)
    scores = rep.score(states, rep.latent(states, actions), targets).reshape(b, n)
    return actions.reshape(b, n, *actions.shape[1:])[jnp.arange(b), scores.argmax(1)]


def _act(
    rep_graph,
    policy_graph,
    inputs,
    latent,
    candidates,
    rep_state,
    policy_state,
    observations,
    goals,
    key,
):
    rep = nnx.merge(rep_graph, rep_state)
    module = nnx.merge(policy_graph, policy_state)
    single = observations.ndim == 1
    if single:
        observations, goals = observations[None], goals[None]
    distribution = module(
        observations, goals, actor_condition(rep, observations, goals, inputs)
    )
    if candidates == 1:
        z = distribution[0] if latent == "mean" else sample(distribution, key)
        actions = module.execute(rep, observations, z)
    else:
        actions = _best_candidate(
            rep, module, distribution, observations, goals, key, latent, candidates
        )
    return actions[0] if single else actions
