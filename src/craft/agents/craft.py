"""CRAFT agent: CRL representation plus a latent- or action-space actor.

Gradient ownership:
- representation optimizer (AdamW, kernels decayed): CRL (backbone, latent
  projection, state/goal encoders, head, temperature, bias) +
  reconstruction_weight * reconstruction (backbone, latent projection,
  decoder). The head and the decoder read the SAME noisy latent
  normalize(z + latent_noise * eps), so both stay smooth near the encoder's
  image where actor latents land.
- actor optimizer: normalized critic score + (optionally advantage-weighted,
  optionally variance-normalized) BC. actor_output "latent": with guidance
  "reencoded" the score is that of the executed chunk, E(s, D(s, z_hat)).
  actor_output "action": the score is E(s, A_hat) (no decoder), or with
  action_execution "reconstructed" that of the executed chunk
  E(s, D(s, E(s, A_hat))). BC compares the actor's latent (z_hat, or
  E(s, A_hat)) with the dataset latent, its executed chunk (D(s, z_hat),
  A_hat, or D(s, E(s, A_hat))) with the dataset chunk
  (`bc_space`; "output" is the actor's own space). Direct action BC can
  target frozen prior moments instead, with no prior optimizer. Score and BC are
  differentiated THROUGH fixed representation weights; representation
  features fed to the actor are detached. The decoder and its reconstruction
  loss are trained identically in every actor mode. guidance "none" drops the
  critic term: the score is computed under stop_gradient for metrics only.
All gradients use pre-update parameters. Stages: representation | actor | joint.

Metric names are `<component>/<name>_<split>` with split train or val, so each
W&B section holds one component and train/val curves sit side by side.
"""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from craft.agents.common import FiniteUpdates, all_finite, optimizer
from craft.losses.action_prior import action_moments
from craft.losses.actor import actor_loss, advantage_weights, data_variance
from craft.losses.contrastive import contrastive_loss, pairwise_auc
from craft.losses.reconstruction import reconstruction_mse
from craft.models.representation import (
    ChunkActor,
    Representation,
    normalize_latent,
)
from craft.policies.chunk import act, executed_chunk, generate

STAGES = ("representation", "actor", "joint")


class CRAFTAgent(FiniteUpdates, nnx.Module):
    STAGES = STAGES

    def __init__(self, observation_dim, action_dim, config, *, rngs, batch_size):
        self.representation = Representation(
            observation_dim, action_dim, config, rngs=rngs, batch_size=batch_size
        )
        # Created after the representation, so its initialization does not
        # depend on actor_output.
        self.actor = ChunkActor(observation_dim, action_dim, config, rngs=rngs)
        self.representation_optimizer = optimizer(
            self.representation,
            config["learning_rate"],
            config["weight_decay"],
            config["max_grad_norm"],
        )
        self.actor_optimizer = optimizer(
            self.actor,
            config["actor_learning_rate"],
            config["actor_weight_decay"],
            config["max_grad_norm"],
        )
        self.observation_dim, self.action_dim = observation_dim, action_dim
        self.contrastive_loss = config["contrastive_loss"]
        self.contrastive_symmetric = config["contrastive_symmetric"]
        self.reconstruction_weight = config["reconstruction_weight"]
        self.bc_weight = config["bc_weight"]
        self.bc_target = config["bc_target"]
        self.prior_variance_floor = config["prior_variance_floor"]
        # Attached only by checkpoint initialization or restore.
        self.prior = nnx.data(None)
        self.bc_space = (
            config["actor_output"]
            if config["bc_space"] == "output"
            else config["bc_space"]
        )
        self.bc_normalize = config["bc_normalization"] == "variance"
        self.latent_noise = config["latent_noise"]
        self.guidance = config["guidance"]
        self.actor_inputs = tuple(config["actor_inputs"])
        self.bc_weighting = config["bc_weighting"]
        self.advantage = (
            config["advantage_beta"],
            config["advantage_max_weight"],
            config["advantage_baseline"],
        )
        # params: initialization; updates: decoder-input noise (checkpointed).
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

    def perturb(self, z, key):
        """Noise on the latent support: re-apply the parameter-free LayerNorm."""
        if self.latent_noise == 0:
            return z
        return normalize_latent(
            z + self.latent_noise * jax.random.normal(key, z.shape, z.dtype)
        )

    def representation_objective(self, representation, batch, key):
        s, a, g = batch["observations"], batch["action_chunks"], batch["value_goals"]
        z = representation.latent(s, a)
        noisy = self.perturb(z, key)  # one sample shared by head and decoder
        phi = representation.embed(noisy, representation.state_features(s))
        crl = contrastive_loss(
            representation.logits(phi, representation.goal(g), pairwise=True),
            self.contrastive_loss,
            symmetric=self.contrastive_symmetric,
        )
        rec = reconstruction_mse(representation.decode(s, noisy), a)
        metrics = {"critic/loss_train": crl, "decoder/rec_train": rec}
        if representation.similarity == "cosine":
            metrics["critic/scale_train"] = representation.temperature()
        return crl + self.reconstruction_weight * rec, (metrics, z)

    def actor_views(self, representation, actor, states, output):
        """(executed chunk, actor latent, scored latent) of an actor output.

        The actor latent is z_hat, or E(s, A_hat) for the action output; the
        re-encoded chunk is E(s, executed chunk) (for a directly executed
        action output the actor latent itself). "latent" guidance scores
        z_hat itself; otherwise the re-encoded chunk is scored.
        """
        executed = executed_chunk(representation, actor, states, output)
        reencoded = representation.latent(states, executed)
        if actor.output_space == "action":
            if actor.execution == "direct":
                return executed, reencoded, reencoded
            latent = representation.latent(states, output)
            return executed, latent, reencoded
        scored = output if self.guidance == "latent" else reencoded
        return executed, output, scored

    def guided_score(self, representation, states, output, goals):
        """Critic score of an actor output under the TRUE state."""
        _, _, scored = self.actor_views(representation, self.actor, states, output)
        return representation.score(states, scored, goals)

    def actor_terms(self, actor, representation, states, goals, z_data, actions):
        """Actor loss on (s, g); shared by train and val.

        BC regresses the actor latent on `z_data` or the executed chunk on
        data or prior means. Both raw data distances are reported as metrics.
        """
        output = generate(representation, actor, states, goals, self.actor_inputs)
        executed, latent, scored = self.actor_views(
            representation, actor, states, output
        )
        score = representation.score(states, scored, goals)
        guided = self.guidance != "none"
        if not guided:
            # Metrics only: no critic gradient reaches the actor.
            score = jax.lax.stop_gradient(score)
        data_score = jax.lax.stop_gradient(representation.score(states, z_data, goals))
        weights = None
        info = {}
        if self.bc_weighting == "advantage":
            beta, max_weight, baseline_kind = self.advantage
            baseline = (
                jax.lax.stop_gradient(score)
                if baseline_kind == "actor"
                else data_score.mean()
            )
            weights, adv = advantage_weights(data_score, baseline, beta, max_weight)
            info = {
                "advantage": adv.mean(),
                "weight_mean": weights.mean(),
                "weight_clipped": (weights >= max_weight).mean(),
            }
        prediction, target = (
            (latent, z_data) if self.bc_space == "latent" else (executed, actions)
        )
        variance = None
        if self.bc_target != "data":
            if self.prior is None:
                raise ValueError("Prior BC requires a loaded action prior")
            target, var = action_moments(self.prior(states, goals))
            info["prior_variance"] = var.mean()
            info["prior_mse"] = jnp.square(target - actions).mean()
            if self.bc_target == "prior_variance":
                variance = jnp.maximum(var, self.prior_variance_floor)
                info["floor_fraction"] = (var < self.prior_variance_floor).mean()
        loss, (q_loss, bc) = actor_loss(
            score,
            prediction,
            target,
            self.bc_weight,
            weights,
            self.bc_normalize,
            guided,
            variance=variance,
        )
        info.update(
            {
                "q_loss": q_loss,
                "bc": bc,
                "weighted_bc": self.bc_weight * bc,
                # Unweighted raw MSE in each space, whichever one is trained.
                "bc_action": jnp.square(executed - actions).mean(),
                "bc_latent": jnp.square(latent - z_data).mean(),
                # Guided minus dataset score (re-encoded guidance: real gain).
                "score_gain": (score - data_score).mean(),
            }
        )
        return loss, info

    def actor_objective(self, actor, batch, z_data):
        loss, info = self.actor_terms(
            actor,
            self.representation,
            batch["observations"],
            batch["actor_goals"],
            z_data,
            batch["action_chunks"],
        )
        return loss, {f"actor/{k}_train": v for k, v in info.items()}

    # Updates ----------------------------------------------------------------

    def train_step(self, batch, stage):
        """Trace-time update that mutates this (merged) agent; caller commits."""
        if stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage}")
        s, a = batch["observations"], batch["action_chunks"]
        metrics, grads = {}, {}
        if stage == "actor":
            z = self.representation.latent(s, a)
        else:
            key = self.rngs.updates() if self.latent_noise > 0 else None
            (_, (metrics, z)), grads["representation"] = nnx.value_and_grad(
                lambda model: self.representation_objective(model, batch, key),
                has_aux=True,
            )(self.representation)
            metrics["balance/grad_norm_representation_train"] = optax.tree.norm(
                grads["representation"]
            )
        if stage != "representation":
            z_data = jax.lax.stop_gradient(z)
            (_, actor_metrics), grads["actor"] = nnx.value_and_grad(
                lambda model: self.actor_objective(model, batch, z_data),
                has_aux=True,
            )(self.actor)
            metrics.update(actor_metrics)
            metrics["balance/grad_norm_actor_train"] = optax.tree.norm(grads["actor"])
        finite = all_finite((grads, metrics, batch))
        if "representation" in grads:
            self.representation_optimizer.update(
                self.representation, grads["representation"]
            )
        if "actor" in grads:
            self.actor_optimizer.update(self.actor, grads["actor"])
        self.step[...] += 1
        return metrics, finite

    # Inference and diagnostics ---------------------------------------------

    def policy(self, source="actor", latent="mean", candidates=1):
        """Snapshot of current weights as `(observations, goals, key) -> chunk`.

        One `jax.jit` over explicit state avoids per-call NNX graph traversal
        during rollouts. The policy is deterministic; `key` is accepted for
        the evaluator interface. Create a new policy after further updates.
        `source`/`latent`/`candidates` exist for the evaluator interface; CRAFT has only a
        deterministic actor.
        """
        if (source, latent, candidates) != ("actor", "mean", 1):
            raise ValueError("CRAFT evaluates only its deterministic actor")
        rep_graph, rep_state = nnx.split(self.representation)
        actor_graph, actor_state = nnx.split(self.actor)

        act = _compiled_act(rep_graph, actor_graph, self.actor_inputs)

        def policy(observations, goals, key=None):
            return act(
                rep_state,
                actor_state,
                observations,
                goals,
            )

        return policy

    @nnx.jit
    def validation_metrics(self, batch, key, horizon_batches):
        """Validation-split diagnostics (clean latents), grouped by component.

        critic: generalization (loss), calibration (top-1, mean positive and
          negative logits), horizon (auc_<k>), action use (action vs state
          effect), embedding norms.
        decoder: reconstruction from clean, noisy and batch-shuffled latents.
        latent: per-dimension batch spread (collapse).
        actor: real gain over data, distance from data actions, goal
          sensitivity; latent output only: latent exploitation, distance
          from data latents, cycle consistency.
        balance: gradient ratios of each optimizer's objective terms.
        """
        rep, actor = self.representation, self.actor
        s, a = batch["observations"], batch["action_chunks"]
        g, actor_goals = batch["value_goals"], batch["actor_goals"]
        n = s.shape[0]
        roll = partial(jnp.roll, shift=1, axis=0)
        z, es = rep.latent(s, a), rep.state_features(s)
        phi_raw = rep.head_output(z, es)
        psi_raw = rep.goal_encoder(g)
        phi, psi = rep.embed(z, es), rep.goal(g)
        logits = rep.logits(phi, psi, pairwise=True)
        eye = jnp.eye(n)
        # Interventional sensitivity: swap actions OR states between samples.
        action_effect = jnp.linalg.norm(
            phi - rep.embed(rep.latent(s, roll(a)), es), axis=-1
        ).mean()
        state_effect = jnp.linalg.norm(
            phi - rep.embed(rep.latent(roll(s), a), rep.state_features(roll(s))),
            axis=-1,
        ).mean()
        reconstruction = rep.decode(s, z)

        output = generate(rep, actor, s, actor_goals, self.actor_inputs)
        actions_hat = executed_chunk(rep, actor, s, output)
        z_cycle = rep.latent(s, actions_hat)
        score_executed = rep.score(s, z_cycle, actor_goals)
        score_data = rep.score(s, z, actor_goals)
        swapped = executed_chunk(
            rep, actor, s, generate(rep, actor, s, roll(actor_goals), self.actor_inputs)
        )
        action_variance = data_variance(a) + 1e-8

        # Gradient balance of the TRAINING objectives (same noisy latent).
        def crl_term(model):
            noisy = self.perturb(model.latent(s, a), key)
            phi = model.embed(noisy, model.state_features(s))
            return contrastive_loss(
                model.logits(phi, model.goal(g), pairwise=True),
                self.contrastive_loss,
                symmetric=self.contrastive_symmetric,
            )

        def rec_term(model):
            prediction = model.decode(s, self.perturb(model.latent(s, a), key))
            return self.reconstruction_weight * reconstruction_mse(prediction, a)

        def shared_norm(grad):
            return optax.tree.norm((grad["backbone"], grad["latent_projection"]))

        def actor_term(model, name):
            _, info = self.actor_terms(model, rep, s, actor_goals, z, a)
            return info["q_loss"] if name == "q" else self.bc_weight * info["bc"]

        q_grad = optax.tree.norm(nnx.grad(lambda m: actor_term(m, "q"))(actor))
        bc_grad = optax.tree.norm(nnx.grad(lambda m: actor_term(m, "bc"))(actor))
        crl_grad = shared_norm(nnx.grad(crl_term)(rep))
        rec_grad = shared_norm(nnx.grad(rec_term)(rep))
        _, actor_info = self.actor_terms(actor, rep, s, actor_goals, z, a)

        metrics = {
            "critic/loss": contrastive_loss(
                logits, self.contrastive_loss, symmetric=self.contrastive_symmetric
            ),
            "critic/top1": (logits.argmax(-1) == jnp.arange(n)).mean(),
            "critic/logit_positive": jnp.diag(logits).mean(),
            "critic/logit_negative": (logits * (1 - eye)).sum() / (n * (n - 1)),
            "critic/action_effect": action_effect,
            "critic/state_effect": state_effect,
            "critic/action_to_state_effect": action_effect / (state_effect + 1e-8),
            "critic/phi_norm": jnp.linalg.norm(phi_raw, axis=-1).mean(),
            "critic/psi_norm": jnp.linalg.norm(psi_raw, axis=-1).mean(),
            "decoder/rec": reconstruction_mse(reconstruction, a),
            "decoder/rec_first": reconstruction_mse(reconstruction[:, 0], a[:, 0]),
            "decoder/rec_noisy": reconstruction_mse(
                rep.decode(s, self.perturb(z, key)), a
            ),
            "decoder/rec_shuffled": reconstruction_mse(rep.decode(s, roll(z)), a),
            "latent/batch_std": z.std(0).mean(),
            "decoder/data_cycle_mse": reconstruction_mse(
                rep.latent(s, reconstruction), z
            ),
            "actor/score_data": score_data.mean(),
            "actor/score_gain": (score_executed - score_data).mean(),
            "actor/action_mse_rel": reconstruction_mse(actions_hat, a)
            / action_variance,
            "actor/goal_sensitivity": reconstruction_mse(actions_hat, swapped)
            / action_variance,
            "actor/bc": actor_info["bc"],
            "actor/weighted_bc": actor_info["weighted_bc"],
            "actor/q_loss": actor_info["q_loss"],
            "actor/bc_action": actor_info["bc_action"],
            "actor/bc_latent": actor_info["bc_latent"],
            "balance/crl_to_rec": crl_grad / (rec_grad + 1e-8),
            "balance/grad_norm_q": q_grad,
            "balance/grad_norm_bc": bc_grad,
            "balance/q_to_bc": q_grad / (bc_grad + 1e-8),
        }
        if actor.output_space == "latent":
            # Latent-only: direct vs executed score, distance from data
            # latents, and how far z_hat lies off the encoder's image.
            direct = rep.score(s, output, actor_goals)
            gap = direct - score_executed
            metrics["actor/exploit_gap"] = gap.mean()
            metrics["actor/exploit_gap_abs"] = jnp.abs(gap).mean()
            metrics["actor/score_direct"] = direct.mean()
            metrics["actor/score_executed"] = score_executed.mean()
            metrics["actor/latent_mse"] = reconstruction_mse(output, z)
            metrics["actor/cycle_mse"] = reconstruction_mse(z_cycle, output)
        elif actor.execution == "reconstructed":
            # How far the round trip moves the actor's chunk, and how far its
            # latent E(s, A_hat) lies off the encoder's image (as cycle_mse).
            actor_latent = rep.latent(s, output)
            metrics["actor/execution_shift"] = reconstruction_mse(actions_hat, output)
            metrics["actor/cycle_mse"] = reconstruction_mse(z_cycle, actor_latent)
        if self.bc_weighting == "advantage":
            metrics["actor/weight_mean"] = actor_info["weight_mean"]
            metrics["actor/weight_clipped"] = actor_info["weight_clipped"]
        for offset, horizon in horizon_batches.items():
            horizon_logits = rep.logits(
                rep.phi(horizon["observations"], horizon["action_chunks"]),
                rep.goal(horizon["value_goals"]),
                pairwise=True,
            )
            metrics[f"critic/auc_{offset}"] = pairwise_auc(horizon_logits)
        return {f"{k}_val": v for k, v in metrics.items()}


@lru_cache(maxsize=8)
def _compiled_act(rep_graph, actor_graph, inputs):
    # Graphs are bound once per policy snapshot: as static arguments they
    # would be rehashed on every rollout step (~0.9 ms per call).
    return jax.jit(partial(_act, rep_graph, actor_graph, inputs))


def _act(rep_graph, actor_graph, inputs, rep_state, actor_state, observations, goals):
    return act(
        nnx.merge(rep_graph, rep_state),
        nnx.merge(actor_graph, actor_state),
        observations,
        goals,
        inputs,
    )
