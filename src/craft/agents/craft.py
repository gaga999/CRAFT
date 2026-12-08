"""CRAFT agent: CRL representation plus a flow Q-learning (FQL) policy.

Gradient ownership:
- representation optimizer (AdamW, kernels decayed): CRL (backbone, latent
  projection, state/goal encoders, head, temperature, bias) +
  reconstruction_weight * reconstruction (backbone, latent projection,
  decoder). The head and the decoder read the SAME noisy latent
  normalize(z + latent_noise * eps), so both stay smooth near the encoder's
  image where policy latents land.
- flow optimizer: flow matching from N(0, I) to the detached dataset target,
  the latent z = E(s, A) (actor_output "latent") or the chunk A ("action").
- actor optimizer: one-step actor mu(s, g, eps); normalized critic score of
  its projected output + distill_weight * MSE to the projected 10-step Euler
  solution of the flow from the same eps (detached teacher). With guidance
  "reencoded" the score is that of the executed chunk. The score is
  differentiated THROUGH fixed representation weights; representation
  features fed to the networks are detached.
All gradients use pre-update parameters. Stages: representation | actor
(flow + actor) | joint. Every update draws one key from `rngs.updates`, split
into latent-noise, flow and actor keys, so stages share streams.

Metric names are `<component>/<name>_<split>` with split train or val, so each
W&B section holds one component and train/val curves sit side by side.
"""

from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from craft.losses.actor import actor_loss, flow_matching_loss
from craft.losses.contrastive import contrastive_loss, pairwise_auc
from craft.losses.reconstruction import reconstruction_mse
from craft.models.flow import ChunkVectorField, project
from craft.models.representation import Representation, normalize_latent
from craft.policies.chunk import (
    POLICIES,
    act,
    actor_condition,
    actor_output,
    executed_chunk,
    flow_output,
)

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
    def __init__(self, observation_dim, action_dim, config, *, rngs, batch_size):
        self.representation = Representation(
            observation_dim, action_dim, config, rngs=rngs, batch_size=batch_size
        )
        # Created after the representation, so its initialization does not
        # depend on actor_output.
        self.flow = ChunkVectorField(
            observation_dim, action_dim, config, time=True, rngs=rngs
        )
        self.actor = ChunkVectorField(
            observation_dim, action_dim, config, time=False, rngs=rngs
        )
        self.representation_optimizer = optimizer(
            self.representation,
            config["learning_rate"],
            config["weight_decay"],
            config["max_grad_norm"],
        )
        # Separate optimizers: their gradients are disjoint (the teacher is
        # detached), and separate global-norm clips keep them uncoupled.
        self.flow_optimizer, self.actor_optimizer = (
            optimizer(
                module,
                config["actor_learning_rate"],
                config["actor_weight_decay"],
                config["max_grad_norm"],
            )
            for module in (self.flow, self.actor)
        )
        self.observation_dim, self.action_dim = observation_dim, action_dim
        self.output_space = config["actor_output"]
        self.contrastive_loss = config["contrastive_loss"]
        self.contrastive_symmetric = config["contrastive_symmetric"]
        self.reconstruction_weight = config["reconstruction_weight"]
        self.distill_weight = config["distill_weight"]
        self.flow_steps = config["flow_steps"]
        self.latent_noise = config["latent_noise"]
        self.guidance = config["guidance"]
        self.actor_inputs = tuple(config["actor_inputs"])
        # params: initialization; updates: one key per update (checkpointed).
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

    def guided_score(self, representation, states, output, goals):
        """Critic score of a projected policy output under the TRUE state.

        "latent" guidance scores z_hat itself; otherwise the executed chunk
        (decoded latent, or the action output) is re-encoded and scored.
        """
        if self.output_space == "latent":
            if self.guidance == "latent":
                return representation.score(states, output, goals)
            output = representation.decode(states, output)
        return representation.score(
            states, representation.latent(states, output), goals
        )

    def flow_target(self, z_data, actions):
        return z_data if self.output_space == "latent" else actions

    def flow_terms(self, flow, representation, states, goals, target, key):
        condition = actor_condition(representation, states, goals, self.actor_inputs)
        return flow_matching_loss(
            lambda x_t, t: flow(states, goals, x_t, t, condition=condition),
            target,
            key,
        )

    def teacher(self, flow, representation, states, goals, noise):
        """Projected Euler solution of the flow; never differentiated."""
        return jax.lax.stop_gradient(
            flow_output(
                representation,
                flow,
                states,
                goals,
                noise,
                self.actor_inputs,
                self.flow_steps,
            )
        )

    def actor_terms(self, actor, flow, representation, states, goals, z_data, key):
        """Actor loss on (s, g) with noise from `key`; shared by train and val.

        Latent outputs are distilled after the LayerNorm projection (the
        unnormalized scale is not executable); action outputs before clipping,
        as in FQL. Both are scored after projection.
        """
        noise = jax.random.normal(key, (states.shape[0], *actor.shape))
        teacher = self.teacher(flow, representation, states, goals, noise)
        raw = actor_output(
            representation, actor, states, goals, noise, self.actor_inputs
        )
        output = project(self.output_space, raw)
        distilled = output if self.output_space == "latent" else raw
        score = self.guided_score(representation, states, output, goals)
        data_score = jax.lax.stop_gradient(representation.score(states, z_data, goals))
        loss, (q_loss, distill) = actor_loss(
            score, distilled, teacher, self.distill_weight
        )
        info = {
            "q_loss": q_loss,
            "distill": distill,
            # Guided minus dataset score (re-encoded guidance: real gain).
            "score_gain": (score - data_score).mean(),
        }
        return loss, info

    # Updates ----------------------------------------------------------------

    def train_step(self, batch, stage):
        """Trace-time update that mutates this (merged) agent; caller commits."""
        if stage not in STAGES:
            raise ValueError(f"Unknown stage: {stage}")
        rep = self.representation
        s, a = batch["observations"], batch["action_chunks"]
        goals = batch["actor_goals"]
        noise_key, flow_key, actor_key = jax.random.split(self.rngs.updates(), 3)
        metrics, grads = {}, {}
        if stage == "actor":
            z = rep.latent(s, a)
        else:
            key = noise_key if self.latent_noise > 0 else None
            (_, (metrics, z)), grads["representation"] = nnx.value_and_grad(
                lambda model: self.representation_objective(model, batch, key),
                has_aux=True,
            )(rep)
        if stage != "representation":
            z_data = jax.lax.stop_gradient(z)
            target = self.flow_target(z_data, a)
            metrics["flow/loss_train"], grads["flow"] = nnx.value_and_grad(
                lambda model: self.flow_terms(model, rep, s, goals, target, flow_key)
            )(self.flow)
            (_, info), grads["actor"] = nnx.value_and_grad(
                lambda model: self.actor_terms(
                    model, self.flow, rep, s, goals, z_data, actor_key
                ),
                has_aux=True,
            )(self.actor)
            metrics.update({f"actor/{k}_train": v for k, v in info.items()})
        for name, grad in grads.items():
            metrics[f"balance/grad_norm_{name}_train"] = optax.tree.norm(grad)
        finite = all_finite((grads, metrics, batch))
        for name, grad in grads.items():
            getattr(self, f"{name}_optimizer").update(getattr(self, name), grad)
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

    def policy(self, kind="actor"):
        """Snapshot of current weights as `(observations, goals, key) -> chunk`.

        `kind` "actor": the one-step actor (FQL's policy); "flow": the
        `flow_steps` Euler BC flow. Noise eps ~ N(0, I) is drawn from `key`.
        One `jax.jit` over explicit state avoids per-call NNX graph traversal
        during rollouts. Create a new policy after further updates.
        """
        if kind not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        rep_graph, rep_state = nnx.split(self.representation)
        graph, state = nnx.split(getattr(self, kind))
        static = (kind, self.actor_inputs, self.flow_steps)

        def policy(observations, goals, key):
            return _act(
                rep_graph, graph, static, rep_state, state, observations, goals, key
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
        flow: flow-matching loss; the BC teacher's gain over data, distance
          from data actions and goal sensitivity.
        actor: distillation distance, gain over data and over the teacher
          (same noise), distance from data actions, goal and noise
          sensitivity; latent output only: latent exploitation, distance
          from data latents, cycle consistency.
        balance: gradient ratios of each optimizer's objective terms.
        """
        rep, flow, actor = self.representation, self.flow, self.actor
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

        # `key` perturbs latents as in training; policy noise uses its own keys.
        flow_key, actor_key, other_key = jax.random.split(jax.random.fold_in(key, 1), 3)
        noise = jax.random.normal(actor_key, (n, *actor.shape))
        other_noise = jax.random.normal(other_key, noise.shape)
        inputs = self.actor_inputs

        def executed(output, states=s):
            return executed_chunk(rep, self.output_space, states, output)

        def actor_chunk(goals, eps):
            raw = actor_output(rep, actor, s, goals, eps, inputs)
            return project(self.output_space, raw)

        def teacher_chunk(goals):
            return flow_output(rep, flow, s, goals, noise, inputs, self.flow_steps)

        output = actor_chunk(actor_goals, noise)
        actions_hat = executed(output)
        z_cycle = rep.latent(s, actions_hat)
        score_executed = rep.score(s, z_cycle, actor_goals)
        score_data = rep.score(s, z, actor_goals)
        teacher = teacher_chunk(actor_goals)
        teacher_actions = executed(teacher)
        score_teacher = rep.score(s, rep.latent(s, teacher_actions), actor_goals)
        action_variance = a.reshape(-1, a.shape[-1]).var(0).mean() + 1e-8

        def relative_mse(x, y):
            return reconstruction_mse(x, y) / action_variance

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
            _, info = self.actor_terms(model, flow, rep, s, actor_goals, z, actor_key)
            if name == "q":
                return info["q_loss"]
            return self.distill_weight * info["distill"]

        q_grad = nnx.grad(lambda m: actor_term(m, "q"))(actor)
        distill_grad = nnx.grad(lambda m: actor_term(m, "distill"))(actor)
        crl_grad = shared_norm(nnx.grad(crl_term)(rep))
        rec_grad = shared_norm(nnx.grad(rec_term)(rep))
        _, actor_info = self.actor_terms(actor, flow, rep, s, actor_goals, z, actor_key)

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
            "flow/loss": self.flow_terms(
                flow, rep, s, actor_goals, self.flow_target(z, a), flow_key
            ),
            "flow/score_gain": (score_teacher - score_data).mean(),
            "flow/action_mse_rel": relative_mse(teacher_actions, a),
            "flow/goal_sensitivity": relative_mse(
                teacher_actions, executed(teacher_chunk(roll(actor_goals)))
            ),
            "actor/distill": actor_info["distill"],
            "actor/score_data": score_data.mean(),
            "actor/score_gain": (score_executed - score_data).mean(),
            "actor/score_over_flow": (score_executed - score_teacher).mean(),
            "actor/action_mse_rel": relative_mse(actions_hat, a),
            "actor/goal_sensitivity": relative_mse(
                actions_hat, executed(actor_chunk(roll(actor_goals), noise))
            ),
            "actor/noise_sensitivity": relative_mse(
                actions_hat, executed(actor_chunk(actor_goals, other_noise))
            ),
            "balance/crl_to_rec": crl_grad / (rec_grad + 1e-8),
            "balance/q_to_distill": optax.tree.norm(q_grad)
            / (optax.tree.norm(distill_grad) + 1e-8),
        }
        if self.output_space == "latent":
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


@partial(jax.jit, static_argnames=("rep_graph", "graph", "static"))
def _act(rep_graph, graph, static, rep_state, state, observations, goals, key):
    kind, inputs, steps = static
    return act(
        nnx.merge(rep_graph, rep_state),
        nnx.merge(graph, state),
        kind,
        observations,
        goals,
        key,
        inputs,
        steps,
    )
