"""Numerical, gradient-ownership, RNG and lifecycle contracts of the CVAE agent."""

import json
import math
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
from craft.agents.cvae import corrupt_goals, noisy_goals, shift_object
from craft.config import load_config
from craft.experiments import REPRESENTATION_KEYS, check_restore, run_experiment
from craft.losses.action_prior import action_nll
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


class GoalRegularizationTests(unittest.TestCase):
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

    def test_action_prior_density_and_boundary_gradients(self):
        a = jnp.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        zeros = jnp.zeros_like(a)
        nll, (dm, ds) = jax.value_and_grad(lambda m, s: action_nll(a, (m, s)), (0, 1))(
            zeros, zeros
        )
        inside = np.arctanh(np.asarray(a[1:-1], dtype=float))

        tail = 0.5 * math.erfc(math.atanh(0.999) / math.sqrt(2))
        expected = (
            np.sum(
                0.5 * (inside**2 + np.log(2 * np.pi))
                + np.log1p(-(np.asarray(a[1:-1]) ** 2))
            )
            - 2 * math.log(tail)
        ) / 5
        np.testing.assert_allclose(nll, expected, rtol=1e-5)
        self.assertTrue(np.isfinite([dm, ds]).all())
        self.assertGreater(dm[0], 0)
        self.assertLess(dm[-1], 0)

    def test_action_training_and_inference(self):
        agent = cvae_agent(dict(self.c, actor_output="action"))
        s, goals = self.b["observations"], self.b["actor_goals"]
        before = pure_state(agent)
        metrics = agent.update(self.b, stage="representation")
        self.assertTrue(metrics["numerics/finite"])
        self.assertIn("prior/nll_train", metrics)
        after = pure_state(agent)
        self.a.update(self.b, stage="representation")
        for left, right in zip(
            jax.tree.leaves(pure_state(self.a.representation)),
            jax.tree.leaves(after["representation"]),
            strict=True,
        ):
            np.testing.assert_allclose(left, right, atol=1e-6)
        for group, fields in OWNED.items():
            for field in fields:
                self.assertEqual(equal(before[field], after[field]), group == "actor")
        metrics = agent.update(self.b, stage="actor")
        self.assertTrue(metrics["numerics/finite"])
        self.assertAlmostEqual(float(metrics["actor/kl_train"]), 0.0, places=5)
        self.assertGreater(metrics["balance/grad_norm_actor_train"], 0)
        final = pure_state(agent)
        for group, fields in OWNED.items():
            for field in fields:
                self.assertEqual(
                    equal(after[field], final[field]), group == "representation"
                )
        key = jax.random.key(4)

        def score(a):
            rep = agent.representation
            return rep.score(s, rep.latent(s, a), goals)

        for source in ("actor", "prior"):
            mu = getattr(agent, source)(s, goals)[0]
            self.assertEqual(mu.shape, (4, 5, 2))
            mean = agent.policy(source)(s, goals)
            np.testing.assert_allclose(mean, jnp.tanh(mu), atol=1e-6)
            best = agent.policy(source, "mean", 3)(s, goals, key)
            self.assertTrue((score(best) >= score(mean) - 1e-5).all())
            for n in (1, 3):
                policy = agent.policy(source, "sample", n)
                sample = policy(s, goals, key)
                np.testing.assert_array_equal(sample, policy(s, goals, key))
                self.assertTrue((abs(sample) <= 1).all())
                self.assertFalse(equal(sample, policy(s, goals, jax.random.key(5))))
        val = agent.validation_metrics(self.b, key, {})
        self.assertIn("prior/nll_val", val)
        self.assertNotIn("actor/cycle_mse_rel_val", val)
        self.assertTrue(all(np.isfinite(v) for v in val.values()))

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
        np.testing.assert_array_equal(
            agent.policy(weights="raw")(s, goals), plain.policy()(s, goals)
        )
        with self.assertRaisesRegex(ValueError, "weights"):
            agent.policy(weights="mean")
        self.assertFalse(equal(pure_state(agent.ema["actor"]), pure_state(agent.actor)))

    def test_averaged_prior_as_kl_reference(self):
        config = {**self.c, "policy_ema": 0.9}
        with self.assertRaisesRegex(ValueError, "kl_reference"):
            cvae_agent({**self.c, "kl_reference": "prior_ema"})
        plain = cvae_agent(config)
        agent = cvae_agent({**config, "kl_reference": "prior_ema"})
        for _ in range(3):
            plain.update(self.b, stage="joint")
            before = pure_state(agent.ema["prior"])
            metrics = agent.update(self.b, stage="joint")
        self.assertTrue(np.isfinite(float(metrics["actor/kl_train"])))
        # Only the actor sees the reference; the prior and representation do not.
        self.assertTrue(equal(pure_state(plain.prior), pure_state(agent.prior)))
        self.assertTrue(
            equal(pure_state(plain.representation), pure_state(agent.representation))
        )
        self.assertFalse(equal(pure_state(plain.actor), pure_state(agent.actor)))
        self.assertFalse(equal(before, pure_state(agent.ema["prior"])))
        self.assertIs(agent.reference_prior(), agent.ema["prior"])

    def test_scaled_kl_reference_std(self):
        for value in (0.0, 1.5, float("nan")):
            with self.assertRaisesRegex(ValueError, "kl_reference_std"):
                cvae_agent({**self.c, "kl_reference_std": value})
        plain, agent = (
            cvae_agent(self.c),
            cvae_agent({**self.c, "kl_reference_std": 0.5}),
        )
        s, goals = self.b["observations"], self.b["actor_goals"]
        condition = agent.condition(s, goals)
        mean, log_std = agent.prior(s, goals, condition)
        reference = agent.reference_distribution(s, goals, condition)
        np.testing.assert_allclose(reference[0], mean)
        np.testing.assert_allclose(
            jnp.exp(reference[1]), 0.5 * jnp.exp(log_std), rtol=1e-5
        )
        for _ in range(3):
            plain.update(self.b, stage="joint")
            agent.update(self.b, stage="joint")
        # Only the actor sees the reference.
        self.assertTrue(equal(pure_state(plain.prior), pure_state(agent.prior)))
        self.assertTrue(
            equal(pure_state(plain.representation), pure_state(agent.representation))
        )
        self.assertFalse(equal(pure_state(plain.actor), pure_state(agent.actor)))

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

    def test_action_checkpoint_continuation(self):
        config = dict(self.c, actor_output="action")
        agent = cvae_agent(config)
        agent.update(self.b)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cp"
            save_checkpoint(path, agent=agent, run_state={})
            other = cvae_agent(config, seed=42)
            restore_checkpoint(path, agent=other)
            agent.update(self.b)
            other.update(self.b)
            self.assertTrue(equal(pure_state(agent), pure_state(other)))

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
    def test_paired_action_configs(self):
        dims = {
            "cube_single_play": 28,
            "cube_double_play": 37,
            "cube_triple_play": 46,
            "puzzle_3x3_noisy": 55,
            "puzzle_4x4_noisy": 83,
            "puzzle_4x4_play": 83,
            "puzzle_4x6_play": 115,
            "cube_single_noisy": 28,
            "cube_double_noisy": 37,
            "cube_triple_noisy": 46,
            "cube_quadruple_play": 55,
            "cube_quadruple_noisy": 55,
            "puzzle_3x3_play": 55,
            "puzzle_4x5_play": 99,
            "puzzle_4x5_noisy": 99,
            "puzzle_4x6_noisy": 115,
            "scene_play": 40,
            "scene_noisy": 40,
        }

        retuned = {
            "cube_double_noisy",
            "puzzle_3x3_play",
            "puzzle_4x4_noisy",
            "puzzle_4x5_play",
            "puzzle_4x5_noisy",
            "puzzle_4x6_noisy",
            "scene_play",
            "scene_noisy",
        }

        def count(config, obs):
            def rollout_params():
                engine, _ = make_random_engines(0)
                agent = create_agent(obs, 5, config, rngs=engine.jax, batch_size=1024)
                modules = [agent.actor]
                if config["actor_output"] == "latent":
                    modules.append(agent.representation.decoder)
                return [nnx.state(m, nnx.Param) for m in modules]

            return sum(x.size for x in jax.tree.leaves(jax.eval_shape(rollout_params)))

        for name, obs in dims.items():
            with self.subTest(name=name):
                old = load_config(f"configs/experiment/{name}.yaml")
                new = load_config(f"configs/cvae_action/{name}.yaml")
                self.assertEqual(new["agent"]["actor_output"], "action")
                self.assertEqual(old["agent"]["actor_output"], "latent")
                ratio = count(new["agent"], obs) / count(old["agent"], obs)
                self.assertAlmostEqual(ratio, 1, delta=0.0022)
                for field in ("actor_output", "policy_depth", "policy_width"):
                    del new["agent"][field], old["agent"][field]
                if name in retuned:
                    # The latent config was tuned further after the pairs were run.
                    for key in REPRESENTATION_KEYS:
                        self.assertEqual(old["agent"][key], new["agent"][key])
                    self.assertEqual(old["data"]["name"], new["data"]["name"])
                    continue
                self.assertNotEqual(new.pop("output_dir"), old.pop("output_dir"))
                self.assertEqual(old, new)

    def test_chunk_length_configs_accept_every_length(self):
        paths = sorted(Path("configs/action_chunk_length").glob("*.yaml"))
        self.assertEqual(len(paths), 10)
        for path in paths:
            with self.subTest(name=path.stem):
                self.assertEqual(load_config(path)["agent"]["chunk_length"], 10)
                load_config(path, ["agent.chunk_length=25", "evaluation.weights=raw"])
        with self.assertRaisesRegex(ValueError, "weights"):
            load_config(path, ["evaluation.weights=mean"])

    def test_legacy_cvae_restore_defaults_to_latent(self):
        saved = load_config(SMOKE)
        del saved["agent"]["actor_output"]
        metadata = {"config": saved, "step": 0}
        check_restore(load_config(SMOKE), metadata, evaluate=False)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_restore(
                load_config(SMOKE, ["agent.actor_output=action"]),
                metadata,
                evaluate=True,
            )

    def test_invalid_cvae_configs_fail(self):
        for override in (
            "agent.bc_weight=1.0",
            "agent.actor_output=invalid",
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
            run = run_experiment(self.config(directory), max_steps=2)
            before = snapshot(run)
            resumed = run_experiment(
                load_config(run / "config.yaml"), checkpoint=run / "checkpoint.msgpack"
            )
            self.assertEqual(before, {k: (run / k).read_bytes() for k in before})
            full = run_experiment(self.config(directory, "whole"))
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
            for field in ("actor", "prior"):
                mismatch = self.config(directory, "mismatch")
                mismatch["agent"]["actor_output"] = "action"
                mismatch["init"].update(checkpoint=str(checkpoint), modules=[field])
                with self.assertRaisesRegex(ValueError, "actor_output"):
                    run_experiment(mismatch)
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
