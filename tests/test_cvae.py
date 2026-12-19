"""Numerical, gradient-ownership, RNG and lifecycle contracts of the CVAE agent."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from omegaconf.errors import OmegaConfBaseException
from test_agent import FakeEnv, assert_equivalent_training, equal, seeded_source
from test_runtime import snapshot

from craft.agents import create_agent
from craft.agents.cvae import (
    actor_gradient_metrics,
    actor_term_gradients,
    corrupt_goals,
    mean_kl,
    noisy_goals,
    shift_object,
)
from craft.config import load_config
from craft.experiments import run_experiment
from craft.losses.contrastive import contrastive_loss, shortcut_resistant_loss
from craft.losses.kl import gaussian_kl
from craft.utils.checkpoint import (
    pure_state,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from craft.utils.random import make_random_engines

SMOKE = "configs/experiment/smoke.yaml"
OWNED = {
    "representation": (
        "representation",
        "representation_optimizer",
        "prior",
        "prior_optimizer",
    ),
    "actor": ("actor", "actor_optimizer", "alpha", "alpha_optimizer"),
}
VALIDATION_METRICS = {
    f"{k}_val"
    for k in (
        "critic/loss",
        "critic/action_to_state_effect",
        "decoder/rec",
        "decoder/rec_to_shuffled",
        "latent/kl",
        "latent/active_fraction",
        "latent/mu_rms",
        "latent/posterior_std",
        "prior/kl",
        "prior/score_gain",
        "prior/action_mse_rel",
        "prior/goal_sensitivity",
        "actor/score_gain",
        "actor/action_mse_rel",
        "actor/goal_sensitivity",
        "actor/cycle_mse_rel",
        "actor/sample_score_drop",
        "actor/std_ratio",
        "balance/crl_to_rec",
        "balance/crl_to_kl",
        "balance/q_to_kl",
    )
}


def cvae_agent(config, seed=0):
    engine, _ = make_random_engines(seed)
    return create_agent(6, 2, config, rngs=engine.jax, batch_size=4)


class KLTests(unittest.TestCase):
    def test_closed_form_matches_monte_carlo_and_vanishes_at_equality(self):
        key = jax.random.key(0)
        q = (jnp.array([0.3, -1.0]), jnp.log(jnp.array([0.5, 2.0])))
        p = (jnp.array([-0.2, 0.5]), jnp.log(jnp.array([1.5, 0.7])))
        z = q[0] + jnp.exp(q[1]) * jax.random.normal(key, (400000, 2))

        def log_density(x, d):
            return -0.5 * jnp.square((x - d[0]) / jnp.exp(d[1])) - d[1]

        mc = (log_density(z, q) - log_density(z, p)).mean(0)
        np.testing.assert_allclose(gaussian_kl(q, p), mc, rtol=0.02)
        np.testing.assert_allclose(gaussian_kl(q, q), 0.0, atol=1e-7)


class ShiftNegativeTests(unittest.TestCase):
    def test_moves_one_object_within_range_and_nothing_else(self):
        goals = jnp.zeros((2000, 12))
        moved = np.asarray(
            shift_object(goals, jax.random.key(0), (3, 4, 2), (0.4, 1.0))
        )
        first = np.linalg.norm(moved[:, 3:5], axis=1)
        second = np.linalg.norm(moved[:, 7:9], axis=1)
        self.assertTrue(((first > 0) ^ (second > 0)).all())
        self.assertAlmostEqual((first > 0).mean(), 0.5, delta=0.05)
        distance = first + second
        self.assertGreaterEqual(distance.min(), 0.4 - 1e-6)
        self.assertLessEqual(distance.max(), 1.0 + 1e-6)
        self.assertFalse(np.delete(moved, [3, 4, 7, 8], axis=1).any())

    def test_shortcut_resistant_loss(self):
        logits = 5 * jax.random.normal(jax.random.key(0), (16, 16))
        for kind in ("binary_nce", "balanced_binary_nce"):
            plain = contrastive_loss(logits, kind)
            np.testing.assert_allclose(
                shortcut_resistant_loss(logits, kind), plain, rtol=1e-5
            )
            for term in ("hardness", "margin", "decay"):
                value = shortcut_resistant_loss(logits, kind, **{term: 0.5})
                self.assertGreater(float(value), float(plain))

        # Hardness moves gradient from solved to unsolved negatives.
        def gradient(hardness):
            return jax.grad(
                lambda x: shortcut_resistant_loss(
                    x, "balanced_binary_nce", hardness=hardness
                )
            )(jnp.array([[5.0, 2.0, -2.0]] * 3))[0]

        ratio = [float(g[1] / g[2]) for g in (gradient(0.0), gradient(1.0))]
        self.assertGreater(ratio[1], 10 * ratio[0])
        with self.assertRaises(ValueError):
            shortcut_resistant_loss(logits, "infonce")

    def test_goal_noise_is_bounded_per_sample_and_optional(self):
        goals = jnp.zeros((4000, 50))
        np.testing.assert_array_equal(noisy_goals(goals, jax.random.key(0), 0.0), goals)
        std = np.asarray(noisy_goals(goals, jax.random.key(0), 2.0)).std(1)
        self.assertLess(std.max(), 2.0 * 1.5)
        np.testing.assert_allclose(std.mean(), 1.0, rtol=0.05)
        # Spread-aware: entries of std 0, 0.4 and 0.6 against a spread of 0.5.
        wide = jnp.array([[0.0, 0.4, 0.6]]) * jnp.tile(
            jnp.array([[1.0], [-1]]), (2000, 1)
        )
        added = noisy_goals(wide, jax.random.key(1), 1.0, 0.5) - wide
        rms = np.sqrt(np.square(added).mean(0))
        np.testing.assert_allclose(rms / rms[0], [1, 0.6, 0], atol=0.05)
        base = load_config(SMOKE)["agent"]
        for key in ("critic_goal_noise", "policy_goal_noise"):
            agent = cvae_agent({**base, key: 1.0})
            metrics = agent.update(seeded_source()[0].sample(4))
            self.assertTrue(bool(metrics["numerics/finite"]))

    def test_goal_consistency_pulls_neighbors_together(self):
        base = load_config(SMOKE)["agent"]
        batch = seeded_source()[0].sample(4)
        batch["neighbor_goals"] = batch["value_goals"] + 0.5
        distance = []
        for weight in (0.01, 30.0):
            agent = cvae_agent({**base, "goal_consistency": weight})
            for _ in range(30):
                metrics = agent.update(batch)
            distance.append(float(metrics["critic/goal_consistency_train"]))
        self.assertTrue(0 <= distance[1] < distance[0])

    def test_goal_corruption_swaps_parts_of_the_chosen_share(self):
        goals = jnp.repeat(jnp.arange(4000.0)[:, None], 8, 1)
        for mode in ("segment", "entries"):
            out = np.asarray(corrupt_goals(goals, jax.random.key(0), 0.5, mode))
            swapped = out != np.asarray(goals)
            np.testing.assert_array_equal(
                out, np.where(swapped, np.roll(goals, 1, 0), goals)
            )
            # Half the rows are chosen; some of those draw an empty part.
            self.assertTrue(0.3 < swapped.any(1).mean() <= 0.52)
            self.assertTrue((swapped.mean(0) > 0.05).all())
            same = corrupt_goals(goals, jax.random.key(0), 0.0, mode)
            np.testing.assert_array_equal(same, goals)
        steps = np.abs(np.diff(swapped.astype(int), axis=1)).sum(1)
        self.assertGreater(steps.max(), 2)

    def test_hidden_goal_entries_never_reach_critic_or_policies(self):
        base = load_config(SMOKE)["agent"]
        agent = cvae_agent({**base, "goal_start": 2, "critic_ensemble": 2})
        s = jax.random.normal(jax.random.key(0), (4, 6))
        g = jax.random.normal(jax.random.key(1), (4, 6))
        hidden, visible = g.at[:, :2].add(5.0), g.at[:, 2].add(5.0)
        rep = agent.representation
        z = jnp.zeros((4, base["chunk_length"], base["latent_dim"]))
        for read in (
            lambda x: agent.actor(s, x)[0],
            lambda x: agent.prior(s, x)[0],
            lambda x: rep.goal(x),
            lambda x: rep.critics[0].goal(x),
            lambda x: rep.score(s, z, x),
        ):
            np.testing.assert_array_equal(read(g), read(hidden))
            self.assertFalse(np.array_equal(read(g), read(visible)))

    def test_term_is_logged_changes_only_the_representation_loss(self):
        base = load_config(SMOKE)["agent"]
        shift = {**base, "shift_weight": 1.0, "shift_objects": [2, 2, 2]}
        batch = seeded_source()[0].sample(4)
        for mode in ("negative", "rank"):
            agents = [cvae_agent(c) for c in (base, {**shift, "shift_mode": mode})]
            metrics = [a.update(batch) for a in agents]
            self.assertNotIn("critic/shift_loss_train", metrics[0])
            self.assertTrue(np.isfinite(float(metrics[1]["critic/shift_loss_train"])))
            for key in ("critic/loss_train", "decoder/rec_train", "actor/kl_train"):
                np.testing.assert_allclose(metrics[0][key], metrics[1][key], rtol=1e-5)
            states = [jax.tree.leaves(pure_state(a.representation)) for a in agents]
            self.assertFalse(
                all(np.array_equal(x, y) for x, y in zip(*states, strict=True))
            )

    def test_ranked_shift_moves_further_along_the_same_direction(self):
        goals = jnp.zeros((64, 8))
        near, far = shift_object(
            goals, jax.random.key(0), (2, 3, 2), (0.2, 0.5), (0.1, 0.3)
        )
        a, b = (np.asarray(x) for x in (near, far))
        moved = np.abs(a).sum(1) > 0
        self.assertTrue(moved.all())
        np.testing.assert_array_equal(np.abs(a) > 0, np.abs(b) > 0)
        ra, rb = (np.linalg.norm(x, axis=1) for x in (a, b))
        self.assertTrue(((ra >= 0.2 - 1e-6) & (ra <= 0.5 + 1e-6)).all())
        self.assertTrue(((rb - ra >= 0.1 - 1e-6) & (rb - ra <= 0.3 + 1e-6)).all())
        np.testing.assert_allclose((a * b).sum(1), ra * rb, rtol=1e-5)


class CVAEAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load_config(SMOKE)["agent"]
        cls.initial = cvae_agent(cls.c)
        cls.b = seeded_source()[0].sample(4)

    def setUp(self):
        self.a = nnx.clone(self.initial)

    def test_critic_reads_only_the_goal_free_posterior_mean(self):
        rep = self.a.representation
        s, a = self.b["observations"], self.b["action_chunks"]
        mean, log_std = rep.posterior(s, a)
        self.assertEqual(mean.shape, (4, 5, self.c["latent_dim"]))
        np.testing.assert_allclose(rep.latent(s, a), mean)
        # Initial std is near 1 everywhere (small-init log-std heads), never e^-5.
        np.testing.assert_allclose(log_std, 0.0, atol=0.5)
        prior_log_std = self.a.prior(s, self.b["actor_goals"])[1]
        np.testing.assert_allclose(prior_log_std, 0.0, atol=0.5)
        phi = rep.phi(s, a)
        kernel = rep.log_std_projection.kernel
        kernel[...] = kernel[...] + 1.0
        np.testing.assert_array_equal(phi, rep.phi(s, a))

    def test_stage_ownership_and_prior_receives_no_critic_signal(self):
        before = pure_state(self.initial)
        for stage, trained in (
            ("representation", ("representation",)),
            ("actor", ("actor",)),
            ("joint", ("representation", "actor")),
        ):
            with self.subTest(stage=stage):
                agent = nnx.clone(self.initial)
                self.assertTrue(
                    bool(agent.update(self.b, stage=stage)["numerics/finite"])
                )
                after = pure_state(agent)
                for group, keys in OWNED.items():
                    for key in keys:
                        changed = not equal(before[key], after[key])
                        self.assertEqual(changed, group in trained, (stage, key))
        # The prior's gradient is the KL alone: critic parameters do not move it.
        s, goals = self.b["observations"], self.b["actor_goals"]
        q = jax.lax.stop_gradient(
            self.a.representation.posterior(s, self.b["action_chunks"])
        )

        def prior_grad(agent):
            return nnx.grad(lambda m: gaussian_kl(q, m(s, goals)).mean())(agent.prior)

        reference = prior_grad(self.a)
        self.a.representation.head.layers[0].kernel[...] *= 3.0
        self.a.representation.log_scale[...] += 1.0
        self.assertTrue(equal(reference, prior_grad(self.a)))

    def test_posterior_kl_targets_the_standard_normal_not_the_prior(self):
        """The prior never moves the encoder: N(0, I) is the posterior's target."""
        key = jax.random.key(0)

        def rep_grad(agent):
            return nnx.grad(
                lambda m: agent.representation_objective(m, self.b, key)[0]
            )(agent.representation)

        reference = rep_grad(self.a)
        self.a.prior.network.layers[-1].kernel[...] += 1.0
        self.assertTrue(equal(reference, rep_grad(self.a)))
        s, a = self.b["observations"], self.b["action_chunks"]
        q = self.a.representation.posterior(s, a)
        terms, _ = self.a.representation_terms(self.a.representation, self.b, key)
        standard = (jnp.zeros_like(q[0]), jnp.zeros_like(q[1]))
        np.testing.assert_allclose(
            terms["kl"], gaussian_kl(q, standard).mean(), rtol=1e-6
        )

    def test_actor_copies_prior_once_before_its_first_update(self):
        agent = nnx.clone(self.initial)
        self.assertFalse(equal(pure_state(agent.prior), pure_state(agent.actor)))
        agent.update(self.b, stage="representation")
        self.assertFalse(bool(agent.actor_initialized[...]))
        prior = pure_state(agent.prior)
        with patch.object(
            type(agent).__mro__[1], "update", return_value={"numerics/finite": True}
        ):
            agent.update(self.b, stage="actor")
        self.assertTrue(bool(agent.actor_initialized[...]))
        self.assertTrue(equal(prior, pure_state(agent.actor)))
        agent.update(self.b, stage="actor")
        actor = pure_state(agent.actor)
        agent.update(self.b, stage="representation")
        agent.update(self.b, stage="actor")
        self.assertFalse(equal(pure_state(agent.prior), pure_state(agent.actor)))
        self.assertFalse(equal(actor, pure_state(agent.actor)))
        # Random initialization never copies.
        random = cvae_agent({**self.c, "actor_init": "random"})
        self.assertTrue(bool(random.actor_initialized[...]))
        actor = pure_state(random.actor)
        with patch.object(
            type(random).__mro__[1], "update", return_value={"numerics/finite": True}
        ):
            random.update(self.b, stage="actor")
        self.assertTrue(equal(actor, pure_state(random.actor)))

    def test_alpha_moves_toward_the_target_kl(self):
        for target, direction in ((100.0, -1), (1e-6, 1)):
            with self.subTest(target=target):
                agent = cvae_agent(
                    {**self.c, "target_kl": target, "actor_init": "random"}
                )
                before = float(agent.alpha())
                metrics = agent.update(self.b, stage="actor")
                self.assertGreater(float(metrics["actor/kl_train"]), 1e-6)
                self.assertEqual(np.sign(float(agent.alpha()) - before), direction)

    def test_guidance_reaches_the_actor_through_fixed_decoder_and_critic(self):
        s, goals = self.b["observations"], self.b["actor_goals"]
        prior = self.a.prior(s, goals)
        key = jax.random.key(1)

        def q_loss(actor):
            return self.a.actor_terms(actor, s, goals, None, prior, key)[0]

        def kl(actor):
            return self.a.actor_terms(actor, s, goals, None, prior, key)[1].mean()

        def total_norm(tree):
            return float(sum(jnp.square(x).sum() for x in jax.tree.leaves(tree)))

        self.assertGreater(total_norm(nnx.grad(q_loss)(self.a.actor)), 0)
        self.assertGreater(total_norm(nnx.grad(kl)(self.a.actor)), 0)
        # Score normalization removes the learned temperature from the step.
        rep = self.a.representation
        first = nnx.grad(q_loss)(self.a.actor)
        rep.log_scale[...] = rep.log_scale[...] + 0.5
        for x, y in zip(
            jax.tree.leaves(first), jax.tree.leaves(nnx.grad(q_loss)(self.a.actor))
        ):
            np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6)

    def test_rng_reproducibility_and_atomic_rejection(self):
        twin = nnx.clone(self.initial)
        self.a.update(self.b)
        twin.update(self.b)
        self.assertTrue(equal(pure_state(self.a), pure_state(twin)))
        # Only the updates stream advances: one draw per stochastic objective.
        counts = {}
        for stage in ("representation", "actor", "joint"):
            agent = nnx.clone(self.initial)
            start = int(agent.rngs.updates.count[...])
            agent.update(self.b, stage=stage)
            counts[stage] = int(agent.rngs.updates.count[...]) - start
        self.assertEqual(counts, {"representation": 1, "actor": 1, "joint": 2})
        before = pure_state(self.a)
        bad = {**self.b, "action_chunks": np.full_like(self.b["action_chunks"], np.nan)}
        for stage in ("representation", "actor", "joint"):
            self.assertFalse(bool(self.a.update(bad, stage=stage)["numerics/finite"]))
            self.assertTrue(equal(before, pure_state(self.a)))
        with self.assertRaises(ValueError):
            self.a.update(self.b, stage="prior")

    def test_update_chunk_matches_sequential_updates(self):
        source = seeded_source()[0]
        batches = [source.sample(4) for _ in range(3)]
        stacked = jax.tree.map(lambda *x: jnp.stack(x), *batches)
        sequential = nnx.clone(self.initial)
        for batch in batches:
            sequential.update(batch)
        self.assertTrue(bool(self.a.update_chunk(stacked)["numerics/finite"]))
        assert_equivalent_training(self, sequential, self.a, 3, self.c, batches[0])

    def test_policies_mean_is_deterministic_sample_uses_the_key(self):
        s, goals = self.b["observations"], self.b["actor_goals"]
        for source in ("actor", "prior"):
            module = getattr(self.a, source)
            mean = self.a.policy(source, "mean")
            actions = mean(s, goals, jax.random.key(0))
            self.assertEqual(actions.shape, (4, 5, 2))
            self.assertTrue((np.abs(actions) <= 1).all())
            np.testing.assert_allclose(
                actions,
                self.a.representation.decode(s, module(s, goals)[0]),
                rtol=1e-5,
                atol=1e-6,
            )
            np.testing.assert_array_equal(actions, mean(s, goals, jax.random.key(5)))
            self.assertEqual(mean(s[0], goals[0]).shape, (5, 2))
            sampled = self.a.policy(source, "sample")
            first = sampled(s, goals, jax.random.key(0))
            np.testing.assert_array_equal(first, sampled(s, goals, jax.random.key(0)))
            self.assertFalse(np.allclose(first, sampled(s, goals, jax.random.key(1))))
            with self.assertRaises(ValueError):
                sampled(s, goals)
        with self.assertRaises(ValueError):
            self.a.policy("decoder")

    def test_ensemble_guides_with_the_minimum_and_trains_every_member(self):
        agent = cvae_agent({**self.c, "critic_ensemble": 2})
        rep, s = agent.representation, self.b["observations"]
        goals = self.b["actor_goals"]
        z = rep.latent(s, self.b["action_chunks"])
        extra = rep.critics[0].score(s, z, goals)
        own = super(type(rep), rep).score(s, z, goals)
        np.testing.assert_allclose(rep.score(s, z, goals), jnp.minimum(own, extra))
        self.assertFalse(np.allclose(own, extra))
        before = pure_state(rep)["critics"]
        agent.update(self.b, stage="joint")
        after = pure_state(rep)["critics"]
        for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after)):
            self.assertFalse(np.array_equal(x, y))

    def test_averaged_weights_follow_training_and_serve_evaluation(self):
        plain = cvae_agent(self.c)
        agent = cvae_agent({**self.c, "policy_ema": 0.5})
        for _ in range(3):
            plain.update(self.b, stage="joint")
            agent.update(self.b, stage="joint")
        # Averaging never changes training itself.
        self.assertTrue(equal(pure_state(plain.actor), pure_state(agent.actor)))
        s, goals = self.b["observations"], self.b["actor_goals"]
        self.assertFalse(
            np.allclose(agent.policy()(s, goals), plain.policy()(s, goals))
        )
        self.assertFalse(equal(pure_state(agent.ema["actor"]), pure_state(agent.actor)))

    def test_best_candidate_never_scores_below_the_mean(self):
        s, goals = self.b["observations"], self.b["actor_goals"]
        rep, key = self.a.representation, jax.random.key(3)

        def score(actions):
            return rep.score(s, rep.latent(s, actions), goals)

        mean, best = (
            self.a.policy()(s, goals),
            self.a.policy(candidates=8)(s, goals, key),
        )
        self.assertEqual(best.shape, mean.shape)
        self.assertTrue(np.all(score(best) >= score(mean) - 1e-5))
        self.assertTrue(np.any(score(best) > score(mean) + 1e-5))
        with self.assertRaises(ValueError):
            self.a.policy(candidates=8)(s, goals)

    def test_mixed_precision_keeps_float32_parameters_and_close_outputs(self):
        agent = cvae_agent({**self.c, "mixed_precision": True})
        s, a = self.b["observations"], self.b["action_chunks"]
        low, full = (
            agent.representation.latent(s, a),
            self.a.representation.latent(s, a),
        )
        self.assertEqual(low.dtype, jnp.float32)
        np.testing.assert_allclose(low, full, atol=0.05)
        self.assertTrue(bool(agent.update(self.b)["numerics/finite"]))
        for x in jax.tree.leaves(nnx.state(agent.representation, nnx.Param)):
            self.assertEqual(x.dtype, jnp.float32)

    def test_validation_metrics_are_finite_read_only_and_complete(self):
        self.a.update(self.b)
        before = pure_state(self.a)
        source = seeded_source()[0]
        horizons = {5: source.sample_at_offset(4, 5)}
        key = jax.random.key(0)
        first = self.a.validation_metrics(self.b, key, horizons)
        self.assertTrue(equal(first, self.a.validation_metrics(self.b, key, horizons)))
        self.assertTrue(equal(before, pure_state(self.a)))
        self.assertEqual(set(first), VALIDATION_METRICS | {"critic/auc_5_val"})
        self.assertTrue(all(np.isfinite(v) for v in first.values()), first)

    def test_actor_gradient_diagnostics_match_objective_and_preserve_updates(self):
        cfg = {
            **self.c,
            "policy_goal_noise": 0.25,
            "decoder_batch_size": 2,
            "target_kl": 0.5,
        }
        baseline = cvae_agent(cfg, seed=7)
        baseline.update(self.b, stage="joint")
        measured = nnx.clone(baseline)
        measured.actor_gradient_interval = 1

        # Verify gQ + alpha * gBC equals the exact actor objective gradient.
        s, goals = self.b["observations"][:2], self.b["actor_goals"][:2]
        prior = jax.lax.stop_gradient(baseline.prior(s, goals))
        key = jax.random.key(42)
        alpha = baseline.alpha()

        def q_fn(actor):
            return baseline.actor_terms(actor, s, goals, None, prior, key, goals)[0]

        def kl_fn(actor):
            return mean_kl(actor(s, goals, None), prior).mean()

        def objective(actor):
            return q_fn(actor) + alpha * kl_fn(actor)

        gq, gbc, kl = actor_term_gradients(q_fn, kl_fn, baseline.actor)
        total = nnx.grad(objective)(baseline.actor)
        self.assertGreater(float(kl), 0.0)
        for q_leaf, bc_leaf, ref_leaf in zip(
            jax.tree.leaves(gq),
            jax.tree.leaves(gbc),
            jax.tree.leaves(total),
            strict=True,
        ):
            np.testing.assert_allclose(
                q_leaf + alpha * bc_leaf, ref_leaf, rtol=1e-5, atol=2e-7
            )

        # Enabling diagnostics must leave model, optimizer and RNG states identical.
        chunk = jax.tree.map(lambda x: x[None], self.b)
        base_m = baseline.update_chunk(chunk, stage="joint")
        meas_m = measured.update_chunk(chunk, stage="joint")
        self.assertTrue(bool(base_m["numerics/finite"]))
        self.assertTrue(bool(meas_m["numerics/finite"]))
        diag = meas_m["actor_diagnostics"]
        self.assertEqual(float(diag["balance/q_bc_cosine_valid_train"]), 1.0)
        self.assertTrue(-1.0 <= float(diag["balance/q_bc_cosine_train"]) <= 1.0)
        self.assertTrue(np.isfinite(float(diag["actor/target_to_prior_kl_train"])))
        self.assertTrue(np.isfinite(float(diag["actor/kl_to_prior_kl_train"])))
        self.assertTrue(equal(pure_state(baseline.rngs), pure_state(measured.rngs)))
        for b_val, m_val in zip(
            jax.tree.leaves(pure_state(baseline)),
            jax.tree.leaves(pure_state(measured)),
            strict=True,
        ):
            np.testing.assert_allclose(b_val, m_val, rtol=1e-6, atol=1e-7)

        # Validation diagnostics must use clean goals and the full batch,
        # matching balance/q_to_kl_val exactly without mutating state.
        before = pure_state(measured)
        val = measured.validation_metrics(self.b, jax.random.key(1), {})
        self.assertTrue(equal(before, pure_state(measured)))
        np.testing.assert_allclose(
            val["balance/q_to_alpha_bc_val"], val["balance/q_to_kl_val"], rtol=1e-6
        )
        self.assertEqual(float(val["actor/target_kl_val"]), 0.5)
        self.assertTrue(np.isfinite(float(val["balance/q_bc_cosine_val"])))
        self.assertTrue(np.isfinite(float(val["actor/target_to_prior_kl_val"])))

    def test_zero_kl_gradient_marks_cosine_invalid(self):
        metrics = actor_gradient_metrics({"x": jnp.ones(2)}, {"x": jnp.zeros(2)}, 1.0)
        self.assertEqual(float(metrics["balance/q_bc_cosine_valid"]), 0.0)
        self.assertEqual(float(metrics["balance/q_bc_cosine"]), 0.0)
        self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))
        # Real prior-init edge case: actor == prior gives zero KL gradient on step 1.
        agent = nnx.clone(self.initial)
        agent.actor_gradient_interval = 1
        out = agent.update(self.b, stage="joint")
        self.assertTrue(bool(out["numerics/finite"]))
        diag = out["actor_diagnostics"]
        self.assertEqual(float(diag["balance/q_bc_cosine_valid_train"]), 0.0)
        self.assertEqual(float(diag["balance/q_bc_cosine_train"]), 0.0)
        self.assertTrue(all(np.isfinite(float(v)) for v in diag.values()))

    def test_checkpoint_round_trip(self):
        self.a.update(self.b)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cp"
            save_checkpoint(path, agent=self.a, run_state={})
            other = nnx.clone(self.initial)
            restore_checkpoint(path, agent=other)
            self.assertTrue(equal(pure_state(self.a), pure_state(other)))
            self.a.update(self.b)
            other.update(self.b)
            self.assertTrue(equal(pure_state(self.a), pure_state(other)))


class CVAEConfigTests(unittest.TestCase):
    def test_invalid_cvae_configs_fail(self):
        for override in (
            "agent.bc_weight=1.0",
            "agent.actor_output=latent",
            "agent.latent_noise=0.2",
            "agent.actor_init=decoder",
            "agent.target_kl=0",
            "agent.initial_alpha=-1",
            "agent.kl_weight=-1",
            "agent.kl_weight=nan",
            "agent.policy_inputs=[goal]",
            "agent.shift_weight=1.0",
            "agent.goal_start=-1",
            "agent.logit_margin=-1",
            "agent.policy_goal_noise=-1",
            "agent.goal_consistency=1.0",
            "data.goal_neighbor_steps=5",
            "agent.goal_corruption=1.5",
            "agent.goal_corruption_mode=arm",
            "agent.shift_objects=[0,1,1]",
            "agent.shift_range=[1.0,0.4]",
            "agent.shift_mode=far",
            "agent.method=vae",
            "init.modules=[decoder]",
            "evaluation.policy=decoder",
            "evaluation.latent=mode",
            "train.log_actor_gradients=always",
            "train.keep_checkpoints=1",
        ):
            with (
                self.subTest(override=override),
                self.assertRaises((ValueError, OmegaConfBaseException)),
            ):
                load_config(SMOKE, [override])
        config = load_config(
            SMOKE, ["init.modules=[prior]", "evaluation.latent=sample"]
        )
        self.assertEqual(config["init"]["modules"], ["prior"])
        # CRAFT has only a deterministic actor.
        for override in (
            "evaluation.latent=sample",
            "evaluation.policy=prior",
            "init.modules=[prior]",
            "train.log_actor_gradients=true",
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                load_config("tests/fixtures/craft_smoke.yaml", [override])


class CVAERuntimeTests(unittest.TestCase):
    def config(self, directory, name="run"):
        config = load_config(SMOKE)
        config["output_dir"] = str(Path(directory) / name)
        return config

    def test_resume_matches_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config["train"].update(
                log_actor_gradients=True, keep_checkpoints=True, save_interval=1
            )
            run = run_experiment(config, max_steps=2)
            before = snapshot(run)
            shots = run / "checkpoints"
            first = (shots / "step-00000001.msgpack").read_bytes()
            self.assertEqual(
                (shots / "step-00000002.msgpack").read_bytes(),
                (run / "checkpoint.msgpack").read_bytes(),
            )
            first_meta = json.loads(
                read_checkpoint(shots / "step-00000001.msgpack")["run_state"]
            )
            self.assertEqual(first_meta["step"], 1)
            rows = [
                json.loads(line)
                for line in (run / "metrics.jsonl").read_text().splitlines()
            ]
            # Step 1 is stage=representation (no actor diagnostics); step 2 is stage=actor.
            self.assertNotIn("balance/grad_norm_q_train", rows[0])
            self.assertIn("balance/grad_norm_q_train", rows[1])
            resumed = run_experiment(
                load_config(run / "config.yaml"), checkpoint=run / "checkpoint.msgpack"
            )
            self.assertEqual(before, {k: (run / k).read_bytes() for k in before})
            self.assertEqual(first, (shots / "step-00000001.msgpack").read_bytes())
            self.assertTrue((resumed / "checkpoints" / "step-00000003.msgpack").is_file())
            config["output_dir"] = str(Path(directory) / "whole")
            full = run_experiment(config)
            a, b = (
                cvae_agent(load_config(SMOKE)["agent"]),
                cvae_agent(load_config(SMOKE)["agent"]),
            )
            restore_checkpoint(resumed / "checkpoint.msgpack", agent=a)
            restore_checkpoint(full / "checkpoint.msgpack", agent=b)
            self.assertTrue(equal(pure_state(a), pure_state(b)))

    def test_init_rules_and_prior_evaluation_keeps_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = run_experiment(self.config(directory), max_steps=2)
            checkpoint = source / "checkpoint.msgpack"
            # A copied actor is kept, not overwritten by the prior copy.
            c = self.config(directory, "child")
            c["init"]["checkpoint"] = str(checkpoint)
            c["train"]["stages"] = [{"name": "actor", "steps": 1}]
            child = run_experiment(c)
            parent, loaded = cvae_agent(c["agent"]), cvae_agent(c["agent"])
            restore_checkpoint(checkpoint, agent=parent)
            restore_checkpoint(child / "checkpoint.msgpack", agent=loaded)
            self.assertFalse(equal(pure_state(parent.prior), pure_state(parent.actor)))
            self.assertFalse(equal(pure_state(loaded.prior), pure_state(loaded.actor)))
            self.assertTrue(equal(pure_state(parent.prior), pure_state(loaded.prior)))
            # Modules never transfer across methods.
            craft = load_config("tests/fixtures/craft_smoke.yaml")
            craft["output_dir"] = str(Path(directory) / "craft")
            craft["init"]["checkpoint"] = str(checkpoint)
            craft["init"]["modules"] = ["representation"]
            with self.assertRaisesRegex(ValueError, "method"):
                run_experiment(craft)
            self.assertEqual(list(Path(directory).glob("craft*")), [])
            # Evaluate the BC prior with sampled latents; the source is untouched.
            config = load_config(source / "config.yaml")
            config["data"]["synthetic"] = False
            meta = json.loads(read_checkpoint(checkpoint)["run_state"])
            meta["config"] = config
            agent = cvae_agent(config["agent"])
            restore_checkpoint(checkpoint, agent=agent)
            save_checkpoint(checkpoint, agent=agent, run_state=meta)
            before = snapshot(source)
            config["evaluation"].update(policy="prior", latent="sample")
            with patch("craft.experiments.make_env", return_value=FakeEnv()):
                destination = run_experiment(
                    config,
                    checkpoint=checkpoint,
                    evaluate=True,
                    destination=str(Path(directory) / "eval"),
                )
            self.assertEqual(before, snapshot(source))
            rows = (destination / "metrics.jsonl").read_text().splitlines()
            self.assertIn("evaluation/overall_success", json.loads(rows[-1]))


if __name__ == "__main__":
    unittest.main()
