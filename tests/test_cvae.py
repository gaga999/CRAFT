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
from craft.agents.cvae import (
    actor_gradient_metrics,
    actor_term_gradients,
    corrupt_goals,
    mean_kl,
    noisy_goals,
    roundtrip_metrics,
    shift_object,
)
from craft.config import load_config
from craft.experiments import check_restore, run_experiment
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
        "data/rt_score_gap",
        "data/rt_mse",
        "latent/kl",
        "latent/active_fraction",
        "latent/mu_rms",
        "latent/posterior_std",
        "prior/kl",
        "prior/score_gain",
        "prior/action_mse_rel",
        "prior/goal_sensitivity",
        "prior/rt_score_gap",
        "prior/rt_mse",
        "prior/sample_rt_score_gap",
        "prior/sample_rt_mse",
        "actor/score_gain",
        "actor/action_mse_rel",
        "actor/goal_sensitivity",
        "actor/rt_score_gap",
        "actor/rt_mse",
        "actor/sample_rt_score_gap",
        "actor/sample_rt_mse",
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

    def test_fixed_alpha_keeps_alpha_constant_and_skips_dual_update(self):
        cfg = {
            **self.c,
            "initial_alpha": 0.25,
            "alpha_learning_rate": 0.0,
            "target_kl": 0.5,
        }
        agent = cvae_agent(cfg, seed=5)
        agent.actor_gradient_interval = 1
        alpha_before = pure_state(agent.alpha)
        alpha_opt_before = pure_state(agent.alpha_optimizer)
        actor_before = pure_state(agent.actor)
        for _ in range(3):
            out = agent.update(self.b, stage="joint")
            self.assertTrue(bool(out["numerics/finite"]))
            np.testing.assert_allclose(float(out["actor/alpha_train"]), 0.25, rtol=1e-7)
        self.assertTrue(equal(alpha_before, pure_state(agent.alpha)))
        self.assertTrue(equal(alpha_opt_before, pure_state(agent.alpha_optimizer)))
        self.assertFalse(equal(actor_before, pure_state(agent.actor)))

    def test_multi_head_joint_training_matches_independent_single_head_runs(self):
        # Three distinct heads: primary adaptive, fixed alpha, and alternate adaptive target_kl.
        head_a = {
            "initial_alpha": 1.0,
            "alpha_learning_rate": 0.0003,
            "target_kl": 0.5,
        }
        head_b = {
            "initial_alpha": 0.2,
            "alpha_learning_rate": 0.0,
            "target_kl": 0.5,
        }
        head_c = {
            "initial_alpha": 1.0,
            "alpha_learning_rate": 0.0003,
            "target_kl": 0.15,
        }
        for mode in ("step", "chunk"):
            with self.subTest(mode=mode):
                source = seeded_source(seed=13)[0]
                batches = [source.sample(4) for _ in range(4)]
                standalone_a = cvae_agent({**self.c, **head_a}, seed=11)
                standalone_b = cvae_agent({**self.c, **head_b}, seed=11)
                standalone_c = cvae_agent({**self.c, **head_c}, seed=11)
                multi = cvae_agent(
                    {
                        **self.c,
                        **head_a,
                        "extra_actors": [
                            {"name": "fixed_b", **head_b},
                            {"name": "adapt_c", **head_c},
                        ],
                    },
                    seed=11,
                )
                for ag in (standalone_a, standalone_b, standalone_c, multi):
                    ag.actor_gradient_interval = 2

                if mode == "step":
                    for batch in batches:
                        ma = standalone_a.update(batch, stage="joint")
                        mb = standalone_b.update(batch, stage="joint")
                        mc = standalone_c.update(batch, stage="joint")
                        mm = multi.update(batch, stage="joint")
                else:
                    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *batches)
                    ma = standalone_a.update_chunk(stacked, stage="joint")
                    mb = standalone_b.update_chunk(stacked, stage="joint")
                    mc = standalone_c.update_chunk(stacked, stage="joint")
                    mm = multi.update_chunk(stacked, stage="joint")

                for out in (ma, mb, mc, mm):
                    self.assertTrue(bool(out["numerics/finite"]))
                self.assertEqual(float(mm["heads/fixed_b/numerics/finite_train"]), 1.0)
                self.assertEqual(
                    float(mm["heads/fixed_b/numerics/rejected_steps_train"]), 0.0
                )
                self.assertEqual(float(mm["heads/adapt_c/numerics/finite_train"]), 1.0)
                self.assertEqual(
                    float(mm["heads/adapt_c/numerics/rejected_steps_train"]), 0.0
                )

                # Shared representation, prior and RNG states match every standalone run.
                self.assertTrue(equal(pure_state(multi.rngs), pure_state(standalone_a.rngs)))
                self.assertTrue(equal(pure_state(multi.rngs), pure_state(standalone_b.rngs)))
                for attr in (
                    "representation",
                    "representation_optimizer",
                    "prior",
                    "prior_optimizer",
                ):
                    for ref in (standalone_a, standalone_b, standalone_c):
                        for l_m, l_r in zip(
                            jax.tree.leaves(pure_state(getattr(multi, attr))),
                            jax.tree.leaves(pure_state(getattr(ref, attr))),
                            strict=True,
                        ):
                            np.testing.assert_allclose(l_m, l_r, rtol=1e-6, atol=1e-7)

                # Each head's weights, alpha and optimizer states match its standalone run.
                pairs = (
                    (multi.actor, multi.actor_optimizer, multi.alpha, multi.alpha_optimizer, standalone_a),
                    (
                        multi.extra_actors["fixed_b"],
                        multi.extra_actor_optimizers["fixed_b"],
                        multi.extra_alphas["fixed_b"],
                        multi.extra_alpha_optimizers["fixed_b"],
                        standalone_b,
                    ),
                    (
                        multi.extra_actors["adapt_c"],
                        multi.extra_actor_optimizers["adapt_c"],
                        multi.extra_alphas["adapt_c"],
                        multi.extra_alpha_optimizers["adapt_c"],
                        standalone_c,
                    ),
                )
                for m_act, m_act_opt, m_alp, m_alp_opt, ref in pairs:
                    for lhs, rhs in (
                        (m_act, ref.actor),
                        (m_act_opt, ref.actor_optimizer),
                        (m_alp, ref.alpha),
                        (m_alp_opt, ref.alpha_optimizer),
                    ):
                        for l_m, l_r in zip(
                            jax.tree.leaves(pure_state(lhs)),
                            jax.tree.leaves(pure_state(rhs)),
                            strict=True,
                        ):
                            np.testing.assert_allclose(l_m, l_r, rtol=1e-5, atol=1e-6)
                np.testing.assert_allclose(
                    float(multi.extra_alphas["fixed_b"]()), 0.2, rtol=1e-7
                )

                # Train diagnostics and validation metrics match standalone runs.
                for key in (
                    "actor/q_loss_train",
                    "actor/kl_train",
                    "actor/alpha_train",
                    "actor/score_gain_train",
                    "balance/grad_norm_actor_train",
                ):
                    np.testing.assert_allclose(mm[key], ma[key], rtol=1e-5, atol=1e-6)
                    np.testing.assert_allclose(
                        mm[f"heads/fixed_b/{key}"], mb[key], rtol=1e-5, atol=1e-6
                    )
                    np.testing.assert_allclose(
                        mm[f"heads/adapt_c/{key}"], mc[key], rtol=1e-5, atol=1e-6
                    )
                for key in (
                    "balance/grad_norm_q_train",
                    "balance/grad_norm_bc_train",
                    "balance/q_to_alpha_bc_train",
                    "balance/q_bc_cosine_train",
                    "actor/target_to_prior_kl_train",
                ):
                    np.testing.assert_allclose(
                        mm["actor_diagnostics"][key],
                        ma["actor_diagnostics"][key],
                        rtol=1e-4,
                        atol=1e-5,
                    )
                    np.testing.assert_allclose(
                        mm["actor_diagnostics"][f"heads/fixed_b/{key}"],
                        mb["actor_diagnostics"][key],
                        rtol=1e-4,
                        atol=1e-5,
                    )
                    np.testing.assert_allclose(
                        mm["actor_diagnostics"][f"heads/adapt_c/{key}"],
                        mc["actor_diagnostics"][key],
                        rtol=1e-4,
                        atol=1e-5,
                    )

                val_key = jax.random.key(99)
                va = standalone_a.validation_metrics(self.b, val_key, {})
                vb = standalone_b.validation_metrics(self.b, val_key, {})
                vc = standalone_c.validation_metrics(self.b, val_key, {})
                vm = multi.validation_metrics(self.b, val_key, {})
                for key in (
                    "actor/score_gain_val",
                    "actor/action_mse_rel_val",
                    "actor/cycle_mse_rel_val",
                    "balance/q_to_alpha_bc_val",
                    "balance/q_bc_cosine_val",
                    "actor/alpha_val",
                    "actor/kl_val",
                ):
                    np.testing.assert_allclose(vm[key], va[key], rtol=1e-4, atol=1e-5)
                    np.testing.assert_allclose(
                        vm[f"heads/fixed_b/{key}"], vb[key], rtol=1e-4, atol=1e-5
                    )
                    np.testing.assert_allclose(
                        vm[f"heads/adapt_c/{key}"], vc[key], rtol=1e-4, atol=1e-5
                    )

                # Inference policies match standalone runs for mean and sampled latents.
                obs, goals = self.b["observations"], self.b["actor_goals"]
                for latent in ("mean", "sample"):
                    act_key = None if latent == "mean" else jax.random.key(7)
                    np.testing.assert_allclose(
                        multi.policy("actor", latent, 1)(obs, goals, act_key),
                        standalone_a.policy("actor", latent, 1)(obs, goals, act_key),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    np.testing.assert_allclose(
                        multi.policy("head:fixed_b", latent, 1)(obs, goals, act_key),
                        standalone_b.policy("actor", latent, 1)(obs, goals, act_key),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    np.testing.assert_allclose(
                        multi.policy("head:adapt_c", latent, 1)(obs, goals, act_key),
                        standalone_c.policy("actor", latent, 1)(obs, goals, act_key),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                with self.assertRaises(ValueError):
                    multi.policy("head:missing", "mean", 1)

    def test_multi_head_nonfinite_extra_head_is_isolated_from_core(self):
        cfg = {
            **self.c,
            "extra_actors": [
                {
                    "name": "bad_head",
                    "initial_alpha": 0.5,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                },
                {
                    "name": "good_head",
                    "initial_alpha": 0.25,
                    "alpha_learning_rate": 0.0003,
                    "target_kl": 0.3,
                },
            ],
        }
        reference = cvae_agent(cfg, seed=19)
        corrupted = cvae_agent(cfg, seed=19)
        # Warm up 1 step so actor_init=prior is already done.
        reference.update(self.b, stage="joint")
        corrupted.update(self.b, stage="joint")
        # Inject an overflow into bad_head's alpha so bad_head's loss/grad overflows.
        corrupted.extra_alphas["bad_head"].value[...] = jnp.array(jnp.inf, jnp.float32)
        bad_actor_before = pure_state(corrupted.extra_actors["bad_head"])
        bad_opt_before = pure_state(corrupted.extra_actor_optimizers["bad_head"])

        ref_out = reference.update(self.b, stage="joint")
        cor_out = corrupted.update(self.b, stage="joint")
        self.assertTrue(bool(ref_out["numerics/finite"]))
        self.assertTrue(bool(cor_out["numerics/finite"]))
        self.assertEqual(float(cor_out["heads/bad_head/numerics/finite_train"]), 0.0)
        self.assertEqual(
            float(cor_out["heads/bad_head/numerics/rejected_steps_train"]), 1.0
        )
        self.assertEqual(float(cor_out["heads/good_head/numerics/finite_train"]), 1.0)
        # bad_head stayed frozen at pre-step weights/optimizer.
        self.assertTrue(
            equal(bad_actor_before, pure_state(corrupted.extra_actors["bad_head"]))
        )
        self.assertTrue(
            equal(
                bad_opt_before,
                pure_state(corrupted.extra_actor_optimizers["bad_head"]),
            )
        )
        # Core modules and healthy extra head match the uncorrupted run exactly.
        for lhs, rhs in (
            (corrupted.representation, reference.representation),
            (corrupted.prior, reference.prior),
            (corrupted.actor, reference.actor),
            (corrupted.extra_actors["good_head"], reference.extra_actors["good_head"]),
            (corrupted.extra_alphas["good_head"], reference.extra_alphas["good_head"]),
        ):
            self.assertTrue(equal(pure_state(lhs), pure_state(rhs)))

        # A nonfinite batch still rejects the entire agent atomically.
        before_all = pure_state(reference)
        bad_obs = np.array(self.b["observations"], copy=True)
        bad_obs[0, 0] = np.nan
        bad_batch = {**self.b, "observations": bad_obs}
        self.assertFalse(bool(reference.update(bad_batch, stage="joint")["numerics/finite"]))
        self.assertTrue(equal(before_all, pure_state(reference)))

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

    def test_dual_space_prior_init_gradient_isolation_and_inference(self):
        # Single-space latent agent must not allocate an action_prior.
        self.assertFalse(hasattr(self.a, "action_prior"))
        self.assertFalse(hasattr(self.a, "latent_prior"))
        with self.assertRaises(ValueError):
            self.a.policy("prior_action")
        s, goals = self.b["observations"], self.b["actor_goals"]
        np.testing.assert_array_equal(
            self.a.policy("prior_latent")(s, goals),
            self.a.policy("prior")(s, goals),
        )

        dual_cfg = {
            **self.c,
            "actor_output": "latent",
            "actor_init": "prior",
            "initial_alpha": 1.0,
            "alpha_learning_rate": 0.0003,
            "target_kl": 0.5,
            "extra_actors": [
                {
                    "name": "lat_fix",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "latent",
                },
                {
                    "name": "act_fix",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "action",
                },
                {
                    "name": "act_adapt",
                    "initial_alpha": 1.0,
                    "alpha_learning_rate": 0.0003,
                    "target_kl": 0.2,
                    "output_space": "action",
                },
            ],
        }
        standalone_lat = cvae_agent(self.c, seed=21)
        dual = cvae_agent(dual_cfg, seed=21)
        standalone_lat.actor_gradient_interval = 1
        dual.actor_gradient_interval = 1
        self.assertTrue(hasattr(dual, "action_prior"))
        self.assertEqual(dual.prior.output_space, "latent")
        self.assertEqual(dual.action_prior.output_space, "action")

        # Stage=representation updates representation + both priors, never actors,
        # and action_prior never perturbs representation or latent prior.
        before_actors = {
            k: pure_state(m)
            for k, m in [
                ("actor", dual.actor),
                ("lat_fix", dual.extra_actors["lat_fix"]),
                ("act_fix", dual.extra_actors["act_fix"]),
                ("act_adapt", dual.extra_actors["act_adapt"]),
            ]
        }
        before_act_prior = pure_state(dual.action_prior)
        rep_m = dual.update(self.b, stage="representation")
        standalone_lat.update(self.b, stage="representation")
        self.assertTrue(bool(rep_m["numerics/finite"]))
        self.assertIn("prior/kl_train", rep_m)
        self.assertIn("prior/nll_train", rep_m)
        self.assertFalse(equal(before_act_prior, pure_state(dual.action_prior)))
        for name, mod in [
            ("actor", dual.actor),
            ("lat_fix", dual.extra_actors["lat_fix"]),
            ("act_fix", dual.extra_actors["act_fix"]),
            ("act_adapt", dual.extra_actors["act_adapt"]),
        ]:
            self.assertTrue(equal(before_actors[name], pure_state(mod)))
        for attr in ("representation", "representation_optimizer", "prior", "prior_optimizer"):
            for l_d, l_s in zip(
                jax.tree.leaves(pure_state(getattr(dual, attr))),
                jax.tree.leaves(pure_state(getattr(standalone_lat, attr))),
                strict=True,
            ):
                np.testing.assert_allclose(l_d, l_s, rtol=1e-6, atol=1e-7)

        # First actor update copies prior_latent -> latent heads and prior_action -> action heads,
        # while keeping representation and both priors strictly frozen in stage=actor.
        before_rep = pure_state(dual.representation)
        before_lat_prior = pure_state(dual.prior)
        before_act_prior = pure_state(dual.action_prior)
        act_fix_alpha_before = pure_state(dual.extra_alphas["act_fix"])
        act_fix_alpha_opt_before = pure_state(dual.extra_alpha_optimizers["act_fix"])
        act_m = dual.update(self.b, stage="actor")
        standalone_lat.update(self.b, stage="actor")
        self.assertTrue(bool(act_m["numerics/finite"]))
        self.assertAlmostEqual(float(act_m["actor/kl_train"]), 0.0, places=5)
        self.assertAlmostEqual(float(act_m["heads/lat_fix/actor/kl_train"]), 0.0, places=5)
        self.assertAlmostEqual(float(act_m["heads/act_fix/actor/kl_train"]), 0.0, places=5)
        self.assertAlmostEqual(float(act_m["heads/act_adapt/actor/kl_train"]), 0.0, places=5)
        self.assertTrue(equal(before_rep, pure_state(dual.representation)))
        self.assertTrue(equal(before_lat_prior, pure_state(dual.prior)))
        self.assertTrue(equal(before_act_prior, pure_state(dual.action_prior)))

        # Joint steps keep core representation, latent prior, and primary latent actor
        # identical to the standalone latent run, while action fixed alpha stays locked.
        source = seeded_source(seed=29)[0]
        for _ in range(2):
            batch = source.sample(4)
            jm = dual.update(batch, stage="joint")
            standalone_lat.update(batch, stage="joint")
            self.assertTrue(bool(jm["numerics/finite"]))
            np.testing.assert_allclose(
                float(jm["heads/act_fix/actor/alpha_train"]), 0.3, rtol=1e-7
            )
            diag = jm["actor_diagnostics"]
            self.assertIn("heads/lat_fix/actor/target_to_prior_kl_train", diag)
            self.assertNotIn("heads/act_fix/actor/target_to_prior_kl_train", diag)
            self.assertNotIn("heads/act_adapt/actor/target_to_prior_kl_train", diag)
        self.assertTrue(equal(act_fix_alpha_before, pure_state(dual.extra_alphas["act_fix"])))
        self.assertTrue(
            equal(act_fix_alpha_opt_before, pure_state(dual.extra_alpha_optimizers["act_fix"]))
        )
        for attr in (
            "representation",
            "representation_optimizer",
            "prior",
            "prior_optimizer",
            "actor",
            "actor_optimizer",
            "alpha",
            "alpha_optimizer",
        ):
            for l_d, l_s in zip(
                jax.tree.leaves(pure_state(getattr(dual, attr))),
                jax.tree.leaves(pure_state(getattr(standalone_lat, attr))),
                strict=True,
            ):
                np.testing.assert_allclose(l_d, l_s, rtol=1e-5, atol=1e-6)

        # Verify gQ + alpha * gKL matches the exact objective gradient on an action head.
        act_head = dual.extra_actors["act_fix"]
        act_alpha = dual.extra_alphas["act_fix"]()
        act_prior_dist = jax.lax.stop_gradient(dual.action_prior(s, goals))
        key = jax.random.key(42)
        gq, gbc, kl = actor_term_gradients(
            lambda actor: dual.actor_terms(actor, s, goals, None, act_prior_dist, key, goals)[0],
            lambda actor: mean_kl(actor(s, goals, None), act_prior_dist).mean(),
            act_head,
        )
        total = nnx.grad(
            lambda actor: dual.actor_terms(actor, s, goals, None, act_prior_dist, key, goals)[0]
            + act_alpha * mean_kl(actor(s, goals, None), act_prior_dist).mean()
        )(act_head)
        self.assertGreater(float(kl), 0.0)
        for q_leaf, bc_leaf, ref_leaf in zip(
            jax.tree.leaves(gq), jax.tree.leaves(gbc), jax.tree.leaves(total), strict=True
        ):
            np.testing.assert_allclose(
                q_leaf + act_alpha * bc_leaf, ref_leaf, rtol=1e-5, atol=2e-7
            )

        # Inference across both priors and both spaces, including candidate selection.
        def score(actions):
            rep = dual.representation
            return rep.score(s, rep.latent(s, actions), goals)

        for src in ("prior_latent", "prior_action", "head:lat_fix", "head:act_fix"):
            mean_act = dual.policy(src, "mean", 1)(s, goals)
            self.assertEqual(mean_act.shape, (4, 5, 2))
            best = dual.policy(src, "mean", 3)(s, goals, key)
            self.assertTrue((score(best) >= score(mean_act) - 1e-5).all())
            sampled = dual.policy(src, "sample", 3)(s, goals, key)
            self.assertEqual(sampled.shape, (4, 5, 2))
            if "act" in src:
                self.assertTrue((jnp.abs(mean_act) <= 1.0).all())
                self.assertTrue((jnp.abs(sampled) <= 1.0).all())

        # Checkpoint round-trip continuation preserves dual-space state identically.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "dual_cp"
            save_checkpoint(path, agent=dual, run_state={})
            restored = cvae_agent(dual_cfg, seed=99)
            restore_checkpoint(path, agent=restored)
            next_batch = source.sample(4)
            dual.update(next_batch, stage="joint")
            restored.update(next_batch, stage="joint")
            self.assertTrue(equal(pure_state(dual), pure_state(restored)))

    def test_max_alpha_clamps_dual_update_and_defaults_unbounded(self):
        base_cfg = {
            **self.c,
            "initial_alpha": 1.0,
            "alpha_learning_rate": 0.5,
            "target_kl": 1e-6,
            "extra_actors": [
                {
                    "name": "act_cap",
                    "initial_alpha": 1.0,
                    "alpha_learning_rate": 0.5,
                    "target_kl": 1e-6,
                    "output_space": "action",
                    "max_alpha": 1.15,
                },
                {
                    "name": "act_free",
                    "initial_alpha": 1.0,
                    "alpha_learning_rate": 0.5,
                    "target_kl": 1e-6,
                    "output_space": "action",
                },
            ],
        }
        capped_primary_cfg = {**base_cfg, "max_alpha": 1.2}
        unbounded = cvae_agent(base_cfg, seed=31)
        capped = cvae_agent(capped_primary_cfg, seed=31)

        # Run a few steps so KL > target_kl pushes dual alpha upward.
        out_unbounded = out_capped = None
        for _ in range(4):
            out_unbounded = unbounded.update(self.b, stage="joint")
            out_capped = capped.update(self.b, stage="joint")
        self.assertTrue(bool(out_unbounded["numerics/finite"]))
        self.assertTrue(bool(out_capped["numerics/finite"]))
        self.assertNotIn("actor/alpha_clamped_train", out_unbounded)
        self.assertNotIn("heads/act_free/actor/alpha_clamped_train", out_unbounded)
        self.assertGreater(float(unbounded.alpha()), 1.2)
        self.assertGreater(float(unbounded.extra_alphas["act_free"]()), 1.2)
        np.testing.assert_allclose(float(capped.alpha()), 1.2, rtol=1e-6)
        self.assertEqual(float(out_capped["actor/alpha_clamped_train"]), 1.0)
        np.testing.assert_allclose(
            float(unbounded.extra_alphas["act_cap"]()), 1.15, rtol=1e-6
        )
        self.assertEqual(
            float(out_unbounded["heads/act_cap/actor/alpha_clamped_train"]), 1.0
        )
        # Inherited max_alpha from agent.max_alpha clamps act_free in capped agent.
        np.testing.assert_allclose(
            float(capped.extra_alphas["act_free"]()), 1.2, rtol=1e-6
        )
        self.assertEqual(
            float(out_capped["heads/act_free/actor/alpha_clamped_train"]), 1.0
        )

    def test_dual_space_action_head_overflow_isolated_from_core_and_other_heads(self):
        cfg = {
            **self.c,
            "extra_actors": [
                {
                    "name": "lat_ok",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "latent",
                },
                {
                    "name": "act_bad",
                    "initial_alpha": 1.0,
                    "alpha_learning_rate": 0.0003,
                    "target_kl": 0.1,
                    "output_space": "action",
                },
                {
                    "name": "act_ok",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "action",
                },
            ],
        }
        reference = cvae_agent(cfg, seed=37)
        corrupted = cvae_agent(cfg, seed=37)
        reference.update(self.b, stage="joint")
        corrupted.update(self.b, stage="joint")
        corrupted.extra_alphas["act_bad"].value[...] = jnp.array(jnp.inf, jnp.float32)
        bad_actor_before = pure_state(corrupted.extra_actors["act_bad"])
        bad_opt_before = pure_state(corrupted.extra_actor_optimizers["act_bad"])

        ref_out = reference.update(self.b, stage="joint")
        cor_out = corrupted.update(self.b, stage="joint")
        self.assertTrue(bool(ref_out["numerics/finite"]))
        self.assertTrue(bool(cor_out["numerics/finite"]))
        self.assertEqual(float(cor_out["heads/act_bad/numerics/finite_train"]), 0.0)
        self.assertEqual(
            float(cor_out["heads/act_bad/numerics/rejected_steps_train"]), 1.0
        )
        self.assertEqual(float(cor_out["heads/act_ok/numerics/finite_train"]), 1.0)
        self.assertEqual(float(cor_out["heads/lat_ok/numerics/finite_train"]), 1.0)
        self.assertTrue(
            equal(bad_actor_before, pure_state(corrupted.extra_actors["act_bad"]))
        )
        self.assertTrue(
            equal(
                bad_opt_before,
                pure_state(corrupted.extra_actor_optimizers["act_bad"]),
            )
        )
        for lhs, rhs in (
            (corrupted.representation, reference.representation),
            (corrupted.prior, reference.prior),
            (corrupted.action_prior, reference.action_prior),
            (corrupted.actor, reference.actor),
            (corrupted.extra_actors["lat_ok"], reference.extra_actors["lat_ok"]),
            (corrupted.extra_actors["act_ok"], reference.extra_actors["act_ok"]),
        ):
            self.assertTrue(equal(pure_state(lhs), pure_state(rhs)))

    def test_roundtrip_metrics_match_definition_across_data_priors_and_heads(self):
        cfg = {
            **self.c,
            "extra_actors": [
                {
                    "name": "lat_fix",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "latent",
                },
                {
                    "name": "act_fix",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "action",
                },
            ],
        }
        agent = cvae_agent(cfg, seed=41)
        agent.actor_gradient_interval = 1
        agent.update(self.b, stage="joint")
        agent.update(self.b, stage="joint")
        val = agent.validation_metrics(self.b, jax.random.key(0), {})
        self.assertTrue(all(np.isfinite(float(v)) for v in val.values()), val)
        for prefix in (
            "data",
            "prior",
            "prior_latent",
            "prior_action",
            "actor",
            "heads/lat_fix/actor",
            "heads/act_fix/actor",
        ):
            self.assertIn(f"{prefix}/rt_score_gap_val", val)
            self.assertIn(f"{prefix}/rt_mse_val", val)
            if prefix != "data":
                self.assertIn(f"{prefix}/sample_rt_score_gap_val", val)
                self.assertIn(f"{prefix}/sample_rt_mse_val", val)
        self.assertIn("prior/kl_val", val)
        self.assertIn("prior/nll_val", val)
        self.assertIn("heads/lat_fix/actor/cycle_mse_rel_val", val)
        self.assertNotIn("heads/act_fix/actor/cycle_mse_rel_val", val)
        self.assertIn("heads/lat_fix/actor/target_to_prior_kl_val", val)
        self.assertNotIn("heads/act_fix/actor/target_to_prior_kl_val", val)

        # Verify exact numerical identity against roundtrip_metrics formula.
        s, a, goals = (
            self.b["observations"],
            self.b["action_chunks"],
            self.b["actor_goals"],
        )
        rep = agent.representation
        action_variance = a.reshape(-1, a.shape[-1]).var(0).mean() + 1e-8
        expected_data = roundtrip_metrics(rep, s, a, goals, action_variance)
        np.testing.assert_allclose(
            val["data/rt_score_gap_val"],
            expected_data["rt_score_gap"],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            val["data/rt_mse_val"],
            val["decoder/rec_val"] / action_variance,
            rtol=1e-5,
            atol=1e-6,
        )
        cond = agent.condition(s, goals)
        act_head = agent.extra_actors["act_fix"]
        act_dist = act_head(s, goals, cond)
        act_actions = act_head.execute(rep, s, act_dist[0])
        expected_act = roundtrip_metrics(rep, s, act_actions, goals, action_variance)
        np.testing.assert_allclose(
            val["heads/act_fix/actor/rt_score_gap_val"],
            expected_act["rt_score_gap"],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            val["heads/act_fix/actor/rt_mse_val"],
            expected_act["rt_mse"],
            rtol=1e-5,
            atol=1e-6,
        )
        _, _, sample_key = jax.random.split(jax.random.key(0), 3)
        from craft.models.cvae import sample as sample_dist

        sampled_act_actions = act_head.execute(
            rep, s, sample_dist(act_dist, sample_key)
        )
        expected_sample_act = roundtrip_metrics(
            rep, s, sampled_act_actions, goals, action_variance
        )
        np.testing.assert_allclose(
            val["heads/act_fix/actor/sample_rt_score_gap_val"],
            expected_sample_act["rt_score_gap"],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            val["heads/act_fix/actor/sample_rt_mse_val"],
            expected_sample_act["rt_mse"],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_action_policy_capacity_override_isolates_spaces_and_matches_single(self):
        cfg = {
            **self.c,
            "actor_output": "latent",
            "actor_init": "prior",
            "policy_width": 8,
            "policy_depth": 2,
            "action_policy_width": 12,
            "action_policy_depth": 4,
            "extra_actors": [
                {
                    "name": "lat_fix",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "latent",
                },
                {
                    "name": "act_adapt",
                    "initial_alpha": 1.0,
                    "alpha_learning_rate": 0.0003,
                    "target_kl": 0.5,
                    "output_space": "action",
                },
            ],
        }
        standalone_lat = cvae_agent(
            {**self.c, "actor_output": "latent", "policy_width": 8, "policy_depth": 2},
            seed=43,
        )
        standalone_act = cvae_agent(
            {**self.c, "actor_output": "action", "policy_width": 12, "policy_depth": 4},
            seed=43,
        )
        dual = cvae_agent(cfg, seed=43)

        def param_count(mod):
            return sum(x.size for x in jax.tree.leaves(nnx.state(mod, nnx.Param)))

        # Latent modules keep policy_width/depth; action modules get action_policy_width/depth.
        self.assertEqual(param_count(dual.prior), param_count(standalone_lat.prior))
        self.assertEqual(param_count(dual.actor), param_count(standalone_lat.actor))
        self.assertEqual(
            param_count(dual.extra_actors["lat_fix"]), param_count(standalone_lat.actor)
        )
        self.assertEqual(param_count(dual.action_prior), param_count(standalone_act.prior))
        self.assertEqual(
            param_count(dual.extra_actors["act_adapt"]),
            param_count(standalone_act.actor),
        )
        self.assertGreater(param_count(dual.action_prior), param_count(dual.prior))

        # Copy action_prior init weights from standalone_act to verify bit-exact update parity.
        nnx.update(
            dual.action_prior, nnx.clone(nnx.state(standalone_act.prior, nnx.Param))
        )
        for _ in range(3):
            m_lat = standalone_lat.update(self.b, stage="joint")
            m_act = standalone_act.update(self.b, stage="joint")
            m_dual = dual.update(self.b, stage="joint")
            self.assertTrue(bool(m_lat["numerics/finite"]))
            self.assertTrue(bool(m_act["numerics/finite"]))
            self.assertTrue(bool(m_dual["numerics/finite"]))

        for lhs, rhs in (
            (dual.representation, standalone_lat.representation),
            (dual.prior, standalone_lat.prior),
            (dual.actor, standalone_lat.actor),
            (dual.action_prior, standalone_act.prior),
            (dual.extra_actors["act_adapt"], standalone_act.actor),
            (dual.extra_alphas["act_adapt"], standalone_act.alpha),
        ):
            for l_a, l_b in zip(
                jax.tree.leaves(pure_state(lhs)),
                jax.tree.leaves(pure_state(rhs)),
                strict=True,
            ):
                np.testing.assert_allclose(l_a, l_b, rtol=1e-6, atol=1e-7)

        # Checkpoint save/restore preserves asymmetric dual-space widths cleanly.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "asym_cp"
            save_checkpoint(path, agent=dual, run_state={})
            restored = cvae_agent(cfg, seed=99)
            restore_checkpoint(path, agent=restored)
            dual.update(self.b, stage="joint")
            restored.update(self.b, stage="joint")
            self.assertTrue(equal(pure_state(dual), pure_state(restored)))

    def test_dual_space_overflow_head_sanitizes_validation_metrics_for_json(self):
        cfg = {
            **self.c,
            "extra_actors": [
                {
                    "name": "lat_ok",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "latent",
                },
                {
                    "name": "act_bad",
                    "initial_alpha": 1.0,
                    "alpha_learning_rate": 0.0003,
                    "target_kl": 0.05,
                    "output_space": "action",
                },
                {
                    "name": "act_ok",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "action",
                },
            ],
        }
        base = cvae_agent(cfg, seed=53)
        base.actor_gradient_interval = 1
        base.update(self.b, stage="joint")

        for bad_log_alpha in (90.0, jnp.inf):
            with self.subTest(bad_log_alpha=float(bad_log_alpha)):
                reference = nnx.clone(base)
                corrupted = nnx.clone(base)
                corrupted.extra_alphas["act_bad"].value[...] = jnp.array(
                    bad_log_alpha, jnp.float32
                )
                ref_out = reference.update(self.b, stage="joint")
                cor_out = corrupted.update(self.b, stage="joint")
                self.assertTrue(bool(ref_out["numerics/finite"]))
                self.assertTrue(bool(cor_out["numerics/finite"]))
                self.assertEqual(
                    float(cor_out["heads/act_bad/numerics/finite_train"]), 0.0
                )
                self.assertEqual(
                    float(cor_out["heads/act_bad/numerics/rejected_steps_train"]), 1.0
                )
                # Train metrics and actor diagnostics must serialize strictly without NaN/Inf.
                json.dumps(
                    {
                        k: float(v)
                        for k, v in cor_out.items()
                        if k != "actor_diagnostics"
                    },
                    allow_nan=False,
                )
                json.dumps(
                    {k: float(v) for k, v in cor_out["actor_diagnostics"].items()},
                    allow_nan=False,
                )

                val_key = jax.random.key(11)
                val_ref = reference.validation_metrics(self.b, val_key, {})
                val_cor = corrupted.validation_metrics(self.b, val_key, {})
                json.dumps(
                    {k: float(v) for k, v in val_cor.items()}, allow_nan=False
                )
                self.assertEqual(
                    float(val_cor["heads/act_bad/numerics/finite_val"]), 0.0
                )
                self.assertEqual(
                    float(val_cor["heads/lat_ok/numerics/finite_val"]), 1.0
                )
                self.assertEqual(
                    float(val_cor["heads/act_ok/numerics/finite_val"]), 1.0
                )
                for key, ref_val in val_ref.items():
                    if key.startswith("heads/act_bad/"):
                        continue
                    np.testing.assert_allclose(
                        val_cor[key], ref_val, rtol=1e-6, atol=1e-7
                    )

    def test_dual_space_extra_head_blocks_crossing_exp_overflow_boundary(self):
        cfg = {
            **self.c,
            "extra_actors": [
                {
                    "name": "lat_ok",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "latent",
                },
                {
                    "name": "act_bad",
                    "initial_alpha": 1.0,
                    "alpha_learning_rate": 0.05,
                    "target_kl": 0.05,
                    "output_space": "action",
                },
                {
                    "name": "act_ok",
                    "initial_alpha": 0.3,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                    "output_space": "action",
                },
            ],
        }
        agent = cvae_agent(cfg, seed=59)
        agent.actor_gradient_interval = 1
        # Copy priors into actors once without moving act_bad away from action_prior,
        # so on the test step kl == 0 (pre-update actor/alpha grads stay strictly finite).
        agent._initialize_actor("joint")
        # Warm up only act_bad's alpha_optimizer momentum with a negative gradient
        # (as when KL > target_kl), so the next step pushes log_alpha upward past 88.7228.
        neg_grad = nnx.grad(lambda m: -m.value[...])(agent.extra_alphas["act_bad"])
        agent.extra_alpha_optimizers["act_bad"].update(
            agent.extra_alphas["act_bad"], neg_grad
        )
        agent.extra_alphas["act_bad"].value[...] = jnp.array(88.70, jnp.float32)
        self.assertTrue(bool(jnp.isfinite(agent.extra_alphas["act_bad"]())))

        # Verify pre-update gradient is finite while unguarded Adam step crosses exp=+inf,
        # ensuring this test cannot false-pass via pre-update rejection alone.
        probe_alpha = nnx.clone(agent.extra_alphas["act_bad"])
        probe_opt = nnx.clone(agent.extra_alpha_optimizers["act_bad"])
        step_alpha_grad = nnx.grad(lambda m: m() * jnp.array(0.05, jnp.float32))(
            probe_alpha
        )
        self.assertTrue(bool(jnp.isfinite(step_alpha_grad["value"][...])))
        probe_opt.update(probe_alpha, step_alpha_grad)
        self.assertGreater(float(probe_alpha.value[...]), 88.7228)
        self.assertFalse(bool(jnp.isfinite(probe_alpha())))

        bad_actor_before = pure_state(agent.extra_actors["act_bad"])
        bad_actor_opt_before = pure_state(agent.extra_actor_optimizers["act_bad"])
        bad_alpha_before = pure_state(agent.extra_alphas["act_bad"])
        bad_alpha_opt_before = pure_state(agent.extra_alpha_optimizers["act_bad"])
        ok_actor_before = pure_state(agent.extra_actors["act_ok"])

        out = agent.update(self.b, stage="joint")
        self.assertTrue(bool(out["numerics/finite"]))
        self.assertEqual(float(out["heads/act_bad/numerics/finite_train"]), 0.0)
        self.assertEqual(int(agent.extra_rejected_steps["act_bad"][...]), 1)
        self.assertEqual(float(out["heads/act_ok/numerics/finite_train"]), 1.0)
        self.assertEqual(float(out["heads/lat_ok/numerics/finite_train"]), 1.0)
        self.assertTrue(bool(jnp.isfinite(agent.extra_alphas["act_bad"]())))
        # All four state trees of act_bad rolled back atomically; healthy heads updated.
        self.assertTrue(
            equal(bad_actor_before, pure_state(agent.extra_actors["act_bad"]))
        )
        self.assertTrue(
            equal(
                bad_actor_opt_before,
                pure_state(agent.extra_actor_optimizers["act_bad"]),
            )
        )
        self.assertTrue(
            equal(bad_alpha_before, pure_state(agent.extra_alphas["act_bad"]))
        )
        self.assertTrue(
            equal(
                bad_alpha_opt_before,
                pure_state(agent.extra_alpha_optimizers["act_bad"]),
            )
        )
        self.assertFalse(
            equal(ok_actor_before, pure_state(agent.extra_actors["act_ok"]))
        )

        # Checkpoint save/restore and strict JSON validation serialization both succeed.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "boundary_cp"
            save_checkpoint(path, agent=agent, run_state={})
            restored = cvae_agent(cfg, seed=99)
            restore_checkpoint(path, agent=restored)
            self.assertTrue(equal(pure_state(agent), pure_state(restored)))
        val = agent.validation_metrics(self.b, jax.random.key(0), {})
        json.dumps({k: float(v) for k, v in val.items()}, allow_nan=False)

    def test_primary_head_blocks_crossing_exp_overflow_boundary(self):
        cfg = {
            **self.c,
            "actor_output": "action",
            "initial_alpha": 1.0,
            "alpha_learning_rate": 0.05,
            "target_kl": 0.05,
        }
        agent = cvae_agent(cfg, seed=61)
        agent.actor_gradient_interval = 1
        agent._initialize_actor("joint")
        neg_grad = nnx.grad(lambda m: -m.value[...])(agent.alpha)
        agent.alpha_optimizer.update(agent.alpha, neg_grad)
        agent.alpha.value[...] = jnp.array(88.70, jnp.float32)

        # Confirm pre-update grad is finite while unguarded candidate crosses exp=+inf.
        probe_alpha = nnx.clone(agent.alpha)
        probe_opt = nnx.clone(agent.alpha_optimizer)
        step_grad = nnx.grad(lambda m: m() * jnp.array(0.05, jnp.float32))(probe_alpha)
        self.assertTrue(bool(jnp.isfinite(step_grad["value"][...])))
        probe_opt.update(probe_alpha, step_grad)
        self.assertGreater(float(probe_alpha.value[...]), 88.7228)
        self.assertFalse(bool(jnp.isfinite(probe_alpha())))

        before = pure_state(agent)
        out = agent.update(self.b, stage="joint")
        self.assertFalse(bool(out["numerics/finite"]))
        self.assertTrue(equal(before, pure_state(agent)))
        self.assertTrue(bool(jnp.isfinite(agent.alpha())))
        val = agent.validation_metrics(self.b, jax.random.key(0), {})
        json.dumps({k: float(v) for k, v in val.items()}, allow_nan=False)

    def test_action_nll_and_gradients_are_finite_at_extremes(self):
        actions = jnp.array([-1.0, -0.999, 0.0, 0.999, 1.0], dtype=jnp.float32)
        for mean_val in (-50.0, 0.0, 50.0):
            for log_std_val in (-10.0, 0.0, 2.0):
                with self.subTest(mean=mean_val, log_std=log_std_val):
                    mean = jnp.full_like(actions, mean_val)
                    log_std = jnp.full_like(actions, log_std_val)
                    loss, (dm, ds) = jax.value_and_grad(
                        lambda m, s: action_nll(actions, (m, s)), (0, 1)
                    )(mean, log_std)
                    self.assertTrue(bool(jnp.isfinite(loss)), (mean_val, log_std_val, loss))
                    self.assertTrue(
                        bool(jnp.isfinite(dm).all()), (mean_val, log_std_val, dm)
                    )
                    self.assertTrue(
                        bool(jnp.isfinite(ds).all()), (mean_val, log_std_val, ds)
                    )


class CVAEConfigTests(unittest.TestCase):
    def test_cvae_action_configs_validate(self):
        for path in sorted(Path("configs/cvae_action").glob("*.yaml")):
            with self.subTest(config=path.name):
                config = load_config(path)
                self.assertEqual(config["agent"]["actor_output"], "action")

    def test_legacy_cvae_restore_defaults_to_latent(self):
        saved = load_config(SMOKE)
        del saved["agent"]["actor_output"]
        del saved["agent"]["max_alpha"]
        del saved["agent"]["action_policy_width"]
        del saved["agent"]["action_policy_depth"]
        metadata = {"config": saved, "step": 0}
        check_restore(load_config(SMOKE), metadata, evaluate=False)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_restore(
                load_config(SMOKE, ["agent.actor_output=action"]),
                metadata,
                evaluate=True,
            )
        # Legacy multi-head config without output_space / max_alpha upgrades cleanly.
        legacy_multi = load_config(
            SMOKE,
            [
                "agent.extra_actors=[{name: fixed_1x, initial_alpha: 0.5, alpha_learning_rate: 0.0, target_kl: 0.5}]"
            ],
        )
        stripped = json.loads(json.dumps(legacy_multi))
        del stripped["agent"]["actor_output"]
        del stripped["agent"]["max_alpha"]
        del stripped["agent"]["extra_actors"][0]["output_space"]
        del stripped["agent"]["extra_actors"][0]["max_alpha"]
        check_restore(legacy_multi, {"config": stripped, "step": 0}, evaluate=False)

    def test_invalid_cvae_configs_fail(self):
        for override in (
            "agent.bc_weight=1.0",
            "agent.actor_output=invalid",
            "agent.max_alpha=0",
            "agent.max_alpha=-1",
            "agent.max_alpha=0.5",
            "agent.action_policy_width=0",
            "agent.action_policy_depth=0",
            "agent.action_policy_width=1.5",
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
            "agent.alpha_learning_rate=-0.001",
            "agent.extra_actors=[{name: actor, initial_alpha: 1.0, alpha_learning_rate: 0.0, target_kl: 0.5}]",
            "agent.extra_actors=[{name: prior, initial_alpha: 1.0, alpha_learning_rate: 0.0, target_kl: 0.5}]",
            "agent.extra_actors=[{name: prior_latent, initial_alpha: 1.0, alpha_learning_rate: 0.0, target_kl: 0.5}]",
            "agent.extra_actors=[{name: prior_action, initial_alpha: 1.0, alpha_learning_rate: 0.0, target_kl: 0.5}]",
            "agent.extra_actors=[{name: 'bad/name', initial_alpha: 1.0, alpha_learning_rate: 0.0, target_kl: 0.5}]",
            "agent.extra_actors=[{name: dup, initial_alpha: 1.0, alpha_learning_rate: 0.0, target_kl: 0.5},{name: dup, initial_alpha: 0.5, alpha_learning_rate: 0.0, target_kl: 0.5}]",
            "agent.extra_actors=[{name: neg, initial_alpha: 1.0, alpha_learning_rate: -1.0, target_kl: 0.5}]",
            "agent.extra_actors=[{name: zero_a, initial_alpha: 0.0, alpha_learning_rate: 0.0, target_kl: 0.5}]",
            "agent.extra_actors=[{name: bad_sp, initial_alpha: 1.0, alpha_learning_rate: 0.0, target_kl: 0.5, output_space: decoder}]",
            "agent.extra_actors=[{name: bad_cap, initial_alpha: 1.0, alpha_learning_rate: 0.0, target_kl: 0.5, max_alpha: 0.5}]",
        ):
            with (
                self.subTest(override=override),
                self.assertRaises((ValueError, OmegaConfBaseException)),
            ):
                load_config(SMOKE, [override])
        with self.assertRaises(ValueError):
            load_config(
                SMOKE,
                [
                    "agent.policy_ema=0.99",
                    "agent.extra_actors=[{name: fixed_1x, initial_alpha: 0.5, alpha_learning_rate: 0.0, target_kl: 0.5}]",
                ],
            )
        fixed_cfg = load_config(
            SMOKE,
            [
                "agent.alpha_learning_rate=0.0",
                "agent.extra_actors=[{name: fixed_0.3x, initial_alpha: 0.1, alpha_learning_rate: 0.0, target_kl: 0.5}]",
            ],
        )
        self.assertEqual(fixed_cfg["agent"]["alpha_learning_rate"], 0.0)
        self.assertEqual(len(fixed_cfg["agent"]["extra_actors"]), 1)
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

    def test_multi_head_experiment_resume_and_standalone_equivalence(self):
        with tempfile.TemporaryDirectory() as directory:
            extra = [
                {
                    "name": "fixed_0.3x",
                    "initial_alpha": 0.15,
                    "alpha_learning_rate": 0.0,
                    "target_kl": 0.5,
                },
                {
                    "name": "adapt_0.3x",
                    "initial_alpha": 1.0,
                    "alpha_learning_rate": 0.0003,
                    "target_kl": 0.15,
                },
            ]
            multi_cfg = self.config(directory, "multi")
            multi_cfg["train"].update(
                stages=[{"name": "joint", "steps": 3}],
                log_interval=1,
                save_interval=2,
                log_actor_gradients=True,
                keep_checkpoints=True,
            )
            multi_cfg["agent"]["extra_actors"] = extra
            part = run_experiment(multi_cfg, max_steps=2)
            resumed = run_experiment(
                load_config(part / "config.yaml"),
                checkpoint=part / "checkpoint.msgpack",
            )
            multi_cfg["output_dir"] = str(Path(directory) / "multi_whole")
            whole = run_experiment(multi_cfg)

            a, b = cvae_agent(multi_cfg["agent"]), cvae_agent(multi_cfg["agent"])
            restore_checkpoint(resumed / "checkpoint.msgpack", agent=a)
            restore_checkpoint(whole / "checkpoint.msgpack", agent=b)
            self.assertTrue(equal(pure_state(a), pure_state(b)))

            # Compare against a standalone run matching `fixed_0.3x`.
            single_cfg = self.config(directory, "single_fixed")
            single_cfg["train"].update(
                stages=[{"name": "joint", "steps": 3}],
                log_interval=1,
                save_interval=2,
                log_actor_gradients=True,
                keep_checkpoints=True,
            )
            single_cfg["agent"].update(
                initial_alpha=0.15, alpha_learning_rate=0.0, target_kl=0.5
            )
            single = run_experiment(single_cfg)
            s_agent = cvae_agent(single_cfg["agent"])
            restore_checkpoint(single / "checkpoint.msgpack", agent=s_agent)
            for l_m, l_s in zip(
                jax.tree.leaves(pure_state(b.extra_actors["fixed_0.3x"])),
                jax.tree.leaves(pure_state(s_agent.actor)),
                strict=True,
            ):
                np.testing.assert_allclose(l_m, l_s, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(
                float(b.extra_alphas["fixed_0.3x"]()), 0.15, rtol=1e-7
            )
            rows = [
                json.loads(line)
                for line in (whole / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertIn("heads/fixed_0.3x/balance/grad_norm_q_train", rows[-1])
            self.assertIn("heads/adapt_0.3x/balance/q_bc_cosine_train", rows[-1])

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
