"""CRAFT agent: CRL representation plus a latent- or action-space actor.

Gradient ownership:
- representation optimizer (AdamW, kernels decayed): CRL (backbone, latent
  projection, state/goal encoders, head, temperature, bias) +
  reconstruction_weight * reconstruction (backbone, latent projection,
  decoder). The head and the decoder read the SAME noisy latent
  normalize(z + latent_noise * eps), so both stay smooth near the encoder's
  image where actor latents land.
- actor optimizer: normalized critic score + (optionally advantage-weighted)
  BC. actor_output "latent": BC on dataset latents; with guidance "reencoded"
  the score is that of the executed chunk, E(s, D(s, z_hat)). actor_output
  "action": BC on dataset chunks; the score is E(s, A_hat) (no decoder). The
  score is differentiated THROUGH fixed representation weights;
  representation features fed to the actor are detached. The decoder and its
  reconstruction loss are trained identically in both actor modes.
All gradients use pre-update parameters. Stages: representation | actor | joint.

action_representation "none" (online variant): the representation is
StateActionRepresentation, phi = encoder([s; A]), trained by the critic
objective alone (no latent noise, decoder or reconstruction); the actor
outputs actions and is scored on E(s, A_hat) as in actor_output "action".

Metric names are `<component>/<name>_<split>` with split train or val, so each
W&B section holds one component and train/val curves sit side by side.
"""

from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from craft.losses.actor import actor_loss, advantage_weights
from craft.losses.contrastive import contrastive_objective, pairwise_auc
from craft.losses.reconstruction import reconstruction_mse
from craft.models.representation import (
    ChunkActor,
    Representation,
    StateActionRepresentation,
    normalize_latent,
)
from craft.policies.chunk import act, executed_chunk, generate

STAGES = ("representation", "actor", "joint")


def all_finite(tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]))


def kernel_mask(params):
    """Decay weight matrices only: not biases, norms, positions, scale or bias."""

    def is_kernel(path, _):
        names = [k.key for k in path if isinstance(k, jax.tree_util.DictKey)]
        return bool(names) and names[-1] == "kernel"

    return jax.tree_util.tree_map_with_path(is_kernel, params)


def optimizer(module, learning_rate, weight_decay, max_grad_norm):
    return nnx.Optimizer(
        module,
        optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adamw(learning_rate, weight_decay=weight_decay, mask=kernel_mask),
        ),
        wrt=nnx.Param,
    )


class CRAFTAgent(nnx.Module):
    def __init__(
        self, observation_dim, action_dim, config, *, rngs, batch_size, goal_dim=None
    ):
        # goal_dim=None: goals are observations (OGBench). Online JaxGCRL goals
        # are a projection of the state (e.g. the ant's x-y position).
        self.latent_actions = config["action_representation"] == "latent"
        representation = (
            Representation if self.latent_actions else StateActionRepresentation
        )
        self.representation = representation(
            observation_dim,
            action_dim,
            config,
            rngs=rngs,
            batch_size=batch_size,
            goal_dim=goal_dim,
        )
        # Created after the representation, so its initialization does not
        # depend on actor_output.
        self.actor = ChunkActor(
            observation_dim, action_dim, config, rngs=rngs, goal_dim=goal_dim
        )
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
        self.goal_dim = observation_dim if goal_dim is None else goal_dim
        self.reconstruction_weight = config["reconstruction_weight"]
        self.contrastive_loss_fn = config["contrastive_loss_fn"]
        self.logsumexp_penalty_coeff = config["logsumexp_penalty_coeff"]
        self.bc_weight = config["bc_weight"]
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
    def create(
        cls,
        observation_dim,
        action_dim,
        config,
        *,
        rngs,
        batch_size=256,
        goal_dim=None,
    ):
        from craft.config import validate_agent

        validate_agent(config)
        dims = (observation_dim, action_dim) + (() if goal_dim is None else (goal_dim,))
        if min(dims) > 0 and batch_size >= 2:
            return cls(
                observation_dim,
                action_dim,
                config,
                rngs=rngs,
                batch_size=batch_size,
                goal_dim=goal_dim,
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
        """(loss, (metrics, z)); z is the critic's clean action input for BC/data scores."""
        s, a, g = batch["observations"], batch["action_chunks"], batch["value_goals"]
        if not self.latent_actions:
            crl, terms = self.critic_objective(
                representation.logits(
                    representation.phi(s, a), representation.goal(g), pairwise=True
                )
            )
            return crl, (self.critic_metrics(representation, crl, terms), a)
        z = representation.latent(s, a)
        noisy = self.perturb(z, key)  # one sample shared by head and decoder
        phi = representation.embed(noisy, representation.state_features(s))
        crl, terms = self.critic_objective(
            representation.logits(phi, representation.goal(g), pairwise=True)
        )
        rec = reconstruction_mse(representation.decode(s, noisy), a)
        metrics = self.critic_metrics(representation, crl, terms)
        metrics["decoder/rec_train"] = rec
        return crl + self.reconstruction_weight * rec, (metrics, z)

    @staticmethod
    def critic_metrics(representation, loss, terms):
        metrics = {"critic/loss_train": loss}
        metrics.update({f"critic/{k}_train": v for k, v in terms.items()})
        if representation.similarity == "cosine":
            metrics["critic/scale_train"] = representation.temperature()
        return metrics

    def critic_objective(self, logits):
        return contrastive_objective(
            logits, self.contrastive_loss_fn, self.logsumexp_penalty_coeff
        )

    def guided_score(self, representation, states, output, goals):
        """Critic score of an actor output under the TRUE state.

        "latent" guidance scores z_hat itself; otherwise the executed chunk
        (decoded latent, or the action output) is re-encoded and scored
        (without an action representation, the chunk is the critic input).
        """
        if self.actor.output_space == "latent":
            if self.guidance == "latent":
                return representation.score(states, output, goals)
            output = representation.decode(states, output)
        return representation.score(
            states, representation.critic_actions(states, output), goals
        )

    def actor_terms(self, actor, representation, states, goals, z_data, actions):
        """Actor loss on (s, g); shared by train and val.

        BC targets the dataset latent `z_data` or the dataset chunk `actions`,
        matching the actor's output space. `z_data` is the critic's action
        input for the data (the chunk itself without an action representation).
        """
        output = generate(representation, actor, states, goals, self.actor_inputs)
        score = self.guided_score(representation, states, output, goals)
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
        target = z_data if actor.output_space == "latent" else actions
        loss, (q_loss, bc) = actor_loss(score, output, target, self.bc_weight, weights)
        info.update(
            {
                "q_loss": q_loss,
                "bc": bc,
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
            z = self.representation.critic_actions(s, a)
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

    def update(self, batch, *, stage="joint"):
        """One update; state is committed only when every value is finite."""
        if stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage}")
        graphdef, state = nnx.split(self)
        state, metrics = _step(graphdef, state, batch, stage)
        if bool(metrics["numerics/finite"]):
            nnx.update(self, state)
        return metrics

    def update_chunk(self, batches, *, stage="joint"):
        """`update` over batches stacked on a leading axis, in one dispatch.

        Returns last-step metrics; a nonfinite step rejects the whole chunk.
        """
        if stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage}")
        graphdef, state = nnx.split(self)
        state, metrics = _scan(graphdef, state, batches, stage)
        if bool(metrics["numerics/finite"]):
            nnx.update(self, state)
        return metrics

    # Inference and diagnostics ---------------------------------------------

    def policy(self):
        """Snapshot of current weights as `(observations, goals, key) -> chunk`.

        One `jax.jit` over explicit state avoids per-call NNX graph traversal
        during rollouts. The policy is deterministic; `key` is accepted for
        the evaluator interface. Create a new policy after further updates.
        """
        rep_graph, rep_state = nnx.split(self.representation)
        actor_graph, actor_state = nnx.split(self.actor)

        inputs = self.actor_inputs

        def policy(observations, goals, key=None):
            return _act(
                rep_graph,
                actor_graph,
                inputs,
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
        (decoder, latent and crl_to_rec need action_representation "latent".)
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
        # z: the critic's action input (the latent, or the chunk itself).
        if self.latent_actions:
            z, es = rep.latent(s, a), rep.state_features(s)
            phi_raw, phi = rep.head_output(z, es), rep.embed(z, es)
        else:
            z, phi_raw, phi = rep.critic_actions(s, a), rep.phi_raw(s, a), rep.phi(s, a)
        psi_raw = rep.goal_encoder(g)
        psi = rep.goal(g)
        logits = rep.logits(phi, psi, pairwise=True)
        eye = jnp.eye(n)
        # Interventional sensitivity: swap actions OR states between samples.
        action_effect = jnp.linalg.norm(phi - rep.phi(s, roll(a)), axis=-1).mean()
        state_effect = jnp.linalg.norm(phi - rep.phi(roll(s), a), axis=-1).mean()

        output = generate(rep, actor, s, actor_goals, self.actor_inputs)
        actions_hat = executed_chunk(rep, actor, s, output)
        z_cycle = rep.critic_actions(s, actions_hat)
        score_executed = rep.score(s, z_cycle, actor_goals)
        score_data = rep.score(s, z, actor_goals)
        swapped = executed_chunk(
            rep, actor, s, generate(rep, actor, s, roll(actor_goals), self.actor_inputs)
        )
        action_variance = a.reshape(-1, a.shape[-1]).var(0).mean() + 1e-8

        # Gradient balance of the TRAINING objectives (same noisy latent).
        def crl_term(model, component=None):
            if self.latent_actions:
                noisy = self.perturb(model.latent(s, a), key)
                phi = model.embed(noisy, model.state_features(s))
            else:
                phi = model.phi(s, a)
            loss, terms = self.critic_objective(
                model.logits(phi, model.goal(g), pairwise=True)
            )
            return loss if component is None else terms[component]

        def rec_term(model):
            prediction = model.decode(s, self.perturb(model.latent(s, a), key))
            return self.reconstruction_weight * reconstruction_mse(prediction, a)

        def shared_norm(grad):
            """Gradient norm on the encoder that reads the actions."""
            if not self.latent_actions:
                return optax.tree.norm(grad["state_action_encoder"])
            return optax.tree.norm((grad["backbone"], grad["latent_projection"]))

        def actor_term(model, name):
            _, info = self.actor_terms(model, rep, s, actor_goals, z, a)
            return info["q_loss"] if name == "q" else self.bc_weight * info["bc"]

        _, actor_info = self.actor_terms(actor, rep, s, actor_goals, z, a)

        critic_loss, critic_terms = self.critic_objective(logits)
        metrics = {
            "critic/loss": critic_loss,
            "critic/top1": (logits.argmax(-1) == jnp.arange(n)).mean(),
            "critic/logit_positive": jnp.diag(logits).mean(),
            "critic/logit_negative": (logits * (1 - eye)).sum() / (n * (n - 1)),
            "critic/action_effect": action_effect,
            "critic/state_effect": state_effect,
            "critic/action_to_state_effect": action_effect / (state_effect + 1e-8),
            "critic/phi_norm": jnp.linalg.norm(phi_raw, axis=-1).mean(),
            "critic/psi_norm": jnp.linalg.norm(psi_raw, axis=-1).mean(),
            "actor/score_data": score_data.mean(),
            "actor/score_gain": (score_executed - score_data).mean(),
            "actor/action_mse_rel": reconstruction_mse(actions_hat, a)
            / action_variance,
            "actor/goal_sensitivity": reconstruction_mse(actions_hat, swapped)
            / action_variance,
        }
        if self.latent_actions:
            reconstruction = rep.decode(s, z)
            crl_grad = shared_norm(nnx.grad(crl_term)(rep))
            rec_grad = shared_norm(nnx.grad(rec_term)(rep))
            metrics.update(
                {
                    "decoder/rec": reconstruction_mse(reconstruction, a),
                    "decoder/rec_first": reconstruction_mse(
                        reconstruction[:, 0], a[:, 0]
                    ),
                    "decoder/rec_noisy": reconstruction_mse(
                        rep.decode(s, self.perturb(z, key)), a
                    ),
                    "decoder/rec_shuffled": reconstruction_mse(
                        rep.decode(s, roll(z)), a
                    ),
                    "latent/batch_std": z.std(0).mean(),
                    "balance/crl_to_rec": crl_grad / (rec_grad + 1e-8),
                }
            )
        metrics.update({f"critic/{k}": v for k, v in critic_terms.items()})
        if self.logsumexp_penalty_coeff != 0:
            base_grad = shared_norm(nnx.grad(lambda m: crl_term(m, "contrastive"))(rep))
            penalty_grad = shared_norm(
                nnx.grad(lambda m: crl_term(m, "logsumexp_penalty"))(rep)
            )
            metrics["balance/grad_norm_contrastive"] = base_grad
            metrics["balance/grad_norm_logsumexp_penalty"] = penalty_grad
            metrics["balance/logsumexp_to_contrastive"] = penalty_grad / (
                base_grad + 1e-8
            )
        if self.bc_weight > 0:
            # Undefined without a BC term (the 1e-8 floor would log ~1e8).
            q_grad = nnx.grad(lambda m: actor_term(m, "q"))(actor)
            bc_grad = nnx.grad(lambda m: actor_term(m, "bc"))(actor)
            metrics["balance/q_to_bc"] = optax.tree.norm(q_grad) / (
                optax.tree.norm(bc_grad) + 1e-8
            )
        if actor.output_space == "latent":
            # Latent-only: direct vs executed score, distance from data
            # latents, and how far z_hat lies off the encoder's image.
            metrics["actor/exploit_gap"] = (
                rep.score(s, output, actor_goals) - score_executed
            ).mean()
            metrics["actor/latent_mse"] = reconstruction_mse(output, z)
            metrics["actor/cycle_mse"] = reconstruction_mse(z_cycle, output)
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


@partial(jax.jit, static_argnames=("rep_graph", "actor_graph", "inputs"))
def _act(rep_graph, actor_graph, inputs, rep_state, actor_state, observations, goals):
    return act(
        nnx.merge(rep_graph, rep_state),
        nnx.merge(actor_graph, actor_state),
        observations,
        goals,
        inputs,
    )
