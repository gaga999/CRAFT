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
from craft.config import load_config
from craft.experiments import run_experiment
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
