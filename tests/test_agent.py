"""Numerical, gradient-ownership and state contracts of the FQL agent."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from craft.agents.craft import STAGES, CRAFTAgent
from craft.config import load_config, validate_agent
from craft.data.offline import OfflineDataset, synthetic_dataset
from craft.evaluators.rollout import evaluate_rollouts
from craft.losses.actor import actor_loss, flow_matching_loss
from craft.losses.contrastive import contrastive_loss, pairwise_auc
from craft.losses.reconstruction import reconstruction_mse
from craft.models.flow import project
from craft.models.tokens import MixerBlock
from craft.policies.chunk import actor_output, flow_output
from craft.utils.checkpoint import (
    load_modules,
    pure_state,
    read_checkpoint,
    restore_checkpoint,
    save_checkpoint,
)
from craft.utils.random import make_random_engines


def equal(a, b):
    x, xt = jax.tree.flatten(a)
    y, yt = jax.tree.flatten(b)
    return xt == yt and all(np.array_equal(i, j) for i, j in zip(x, y))


def assert_equivalent_training(test, expected, actual, steps, config, batch):
    """Same updates through different XLA programs (e.g. scanned vs single).

    Rounding differs between programs. Token-mixer output biases have
    analytically zero gradients (a per-token constant cancelled by the next
    LayerNorm), and Adam normalizes their rounding noise into up to one
    learning-rate step per update, so parameters are bounded by lr * steps
    while outputs must agree tightly.
    """
    test.assertEqual(int(expected.step[...]), int(actual.step[...]))
    key = jax.random.key(0)
    want = expected.validation_metrics(batch, key, {})
    got = actual.validation_metrics(batch, key, {})
    for name in want:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-4, atol=1e-5)
    gaps = sorted(
        (
            float(np.max(np.abs(np.asarray(x) - np.asarray(y)), initial=0)),
            jax.tree_util.keystr(path),
        )
        for (path, x), (_, y) in zip(
            jax.tree.flatten_with_path(pure_state(expected))[0],
            jax.tree.flatten_with_path(pure_state(actual))[0],
        )
    )
    bound = steps * max(config["learning_rate"], config["actor_learning_rate"])
    test.assertLess(gaps[-1][0], bound, msg=gaps[-5:])


def seeded_agent(seed, observation_dim, action_dim, config):
    engine, _ = make_random_engines(seed)
    return CRAFTAgent.create(observation_dim, action_dim, config, rngs=engine.jax)


def seeded_source(seed=0, chunk_length=5, observation_dim=6, action_dim=2):
    engine, _ = make_random_engines(seed)
    data = synthetic_dataset(
        rng=engine.numpy("synthetic"),
        observation_dim=observation_dim,
        action_dim=action_dim,
    )
    return OfflineDataset(data, chunk_length, rng=engine.numpy()), engine


def norm(tree):
    return sum(float(jnp.square(x).sum()) for x in jax.tree.leaves(tree))


class FakeEnv:
    action_space = SimpleNamespace(shape=(2,))
    observation_space = SimpleNamespace(shape=(6,))
    spec = SimpleNamespace(max_episode_steps=3)
    task_infos = ({"task_name": "test"},)
    closed = False

    @property
    def unwrapped(self):
        return self

    def reset(self, **kwargs):
        self.steps = 0
        return np.zeros(6, np.float32), {"goal": np.ones(6, np.float32)}

    def step(self, action):
        self.steps += 1
        return (
            np.zeros(6, np.float32),
            0,
            False,
            self.steps == 3,
            {"success": self.steps == 2},
        )

    def close(self):
        self.closed = True


class MixerTests(unittest.TestCase):
    def test_convolution_matches_dense_outputs_and_gradients(self):
        def dense_reference(block, x):
            x = block.local(x)
            y = jnp.swapaxes(block.token_norm(x), -1, -2)
            first, second = block.token_mlp.layers
            y = nnx.gelu(y @ first.kernel[0] + first.bias[...])
            y = y @ second.kernel[0] + second.bias[...]
            return x + jnp.swapaxes(y, -1, -2)

        for tokens, width in ((5, 16), (6, 16), (6, 128)):
            with self.subTest(tokens=tokens, width=width):
                engine, _ = make_random_engines(0)
                block = MixerBlock(width, tokens, True, rngs=engine.jax)
                x = jax.random.normal(engine.task_key(0), (2, tokens, width))
                np.testing.assert_allclose(
                    block(x), dense_reference(block, x), atol=1e-6
                )
                actual = nnx.grad(lambda m, v: jnp.square(m(v)).mean(), argnums=(0, 1))(
                    block, x
                )
                expected = nnx.grad(
                    lambda m, v: jnp.square(dense_reference(m, v)).mean(),
                    argnums=(0, 1),
                )(block, x)
                for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
                    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
                primitives = str(jax.make_jaxpr(block.token_mlp)(x))
                self.assertEqual(primitives.count("conv_general_dilated["), 2)
                self.assertNotIn("transpose[", primitives)


VALIDATION_METRICS = {
    f"{name}_val"
    for name in (
        "critic/loss",
        "critic/top1",
        "critic/logit_positive",
        "critic/logit_negative",
        "critic/action_effect",
        "critic/state_effect",
        "critic/action_to_state_effect",
        "critic/phi_norm",
        "critic/psi_norm",
        "decoder/rec",
        "decoder/rec_first",
        "decoder/rec_noisy",
        "decoder/rec_shuffled",
        "decoder/data_cycle_mse",
        "latent/batch_std",
        "flow/loss",
        "flow/score_gain",
        "flow/action_mse_rel",
        "flow/goal_sensitivity",
        "actor/distill",
        "actor/score_data",
        "actor/score_gain",
        "actor/score_over_flow",
        "actor/noise_sensitivity",
        "actor/exploit_gap",
        "actor/exploit_gap_abs",
        "actor/score_direct",
        "actor/score_executed",
        "actor/action_mse_rel",
        "actor/latent_mse",
        "actor/cycle_mse",
        "actor/goal_sensitivity",
        "balance/crl_to_rec",
        "balance/q_to_distill",
    )
}
# Logged only for actor_output "latent" (they compare z_hat with latents).
LATENT_ONLY_METRICS = {
    f"actor/{name}_val"
    for name in (
        "exploit_gap",
        "exploit_gap_abs",
        "score_direct",
        "score_executed",
        "latent_mse",
        "cycle_mse",
    )
}
TRAIN_METRICS = {
    f"{name}_train"
    for name in (
        "critic/loss",
        "critic/scale",
        "decoder/rec",
        "flow/loss",
        "actor/q_loss",
        "actor/distill",
        "actor/score_gain",
        "balance/grad_norm_representation",
        "balance/grad_norm_flow",
        "balance/grad_norm_actor",
    )
} | {"numerics/finite"}


def variant(config, **changes):
    return seeded_agent(0, 6, 2, {**config, **changes})


def policy_noise(agent, batch_size=4, seed=0):
    return jax.random.normal(jax.random.key(seed), (batch_size, *agent.actor.shape))


def one_step(agent, states, goals, noise):
    """Projected actor output, as executed and scored."""
    raw = actor_output(
        agent.representation, agent.actor, states, goals, noise, agent.actor_inputs
    )
    return project(agent.output_space, raw)


POLICY_KEYS = ("flow", "flow_optimizer", "actor", "actor_optimizer")


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load_config("configs/experiment/smoke.yaml")["agent"]
        cls.initial = seeded_agent(0, 6, 2, cls.c)
        cls.b = seeded_source()[0].sample(4)

    def setUp(self):
        self.a = nnx.clone(self.initial)

    def inputs(self):
        return (
            self.b[k]
            for k in ("observations", "action_chunks", "value_goals", "actor_goals")
        )

    def test_shapes_normalization_and_policy(self):
        rep = self.a.representation
        s, a, g, _ = self.inputs()
        z = rep.latent(s, a)
        self.assertEqual(z.shape, (4, 5, self.c["latent_dim"]))
        np.testing.assert_allclose(z.mean(-1), 0, atol=1e-5)
        np.testing.assert_allclose(jnp.square(z).mean(-1), 1, atol=1e-3)
        key = jax.random.key(3)
        noise = jax.random.normal(key, (4, *self.a.actor.shape))
        z_hat = one_step(self.a, s, g, noise)
        np.testing.assert_allclose(jnp.square(z_hat).mean(-1), 1, atol=1e-3)
        teacher = flow_output(rep, self.a.flow, s, g, noise, (), 10)
        np.testing.assert_allclose(jnp.square(teacher).mean(-1), 1, atol=1e-3)
        for vector in (rep.phi(s, a), rep.goal(g)):
            np.testing.assert_allclose(jnp.linalg.norm(vector, axis=-1), 1, atol=1e-5)
        for kind, output in (("actor", z_hat), ("flow", teacher)):
            policy = self.a.policy(kind)
            actions = policy(s, g, key)
            self.assertEqual(actions.shape, (4, 5, 2))
            self.assertTrue(np.isfinite(actions).all() and (np.abs(actions) <= 1).all())
            self.assertEqual(policy(s[0], g[0], key).shape, (5, 2))
            np.testing.assert_allclose(
                actions, rep.decode(s, output), rtol=1e-5, atol=1e-6
            )
            # Stochastic: the noise key changes the chunk.
            self.assertFalse(np.allclose(actions, policy(s, g, jax.random.key(4))))
        with self.assertRaises(ValueError):
            self.a.policy("prior")
        self.assertFalse(np.allclose(rep.phi(s, a), rep.phi(s, a[:, ::-1].copy())))

    def test_score_matches_siglip_logit_without_bias(self):
        rep = self.a.representation
        rep.log_scale[...] = jnp.log(jnp.array(3.0))
        rep.bias[...] = jnp.array(-2.0)
        s, a, g, _ = self.inputs()
        phi, psi = rep.phi(s, a), rep.goal(g)
        logits = 3 * (phi @ psi.T) - 2
        np.testing.assert_allclose(
            rep.score(s, rep.latent(s, a), g), jnp.diag(logits) + 2, atol=1e-5
        )
        loss = contrastive_loss(rep.logits(phi, psi, pairwise=True), "binary_nce")
        labels = 2 * jnp.eye(4) - 1
        np.testing.assert_allclose(
            loss, -jax.nn.log_sigmoid(labels * logits).sum(-1).mean(), rtol=1e-6
        )
        np.testing.assert_allclose(rep.temperature(), 3.0, rtol=1e-6)
        # AUC: fraction of off-diagonal pairs the true goal outscores.
        wins = sum(
            float(logits[i, i] > logits[i, j])
            for i in range(4)
            for j in range(4)
            if i != j
        )
        np.testing.assert_allclose(pairwise_auc(logits), wins / 12)
        np.testing.assert_allclose(pairwise_auc(jnp.eye(4)), 1.0)
        np.testing.assert_allclose(pairwise_auc(-jnp.eye(4)), 0.0)

    def test_component_gradients_reach_only_their_owners(self):
        rep = self.a.representation
        s, a, g, _ = self.inputs()

        def crl(model):
            phi = model.embed(model.latent(s, a), model.state_features(s))
            return contrastive_loss(
                model.logits(phi, model.goal(g), pairwise=True), "binary_nce"
            )

        def rec(model):
            return reconstruction_mse(model.decode(s, model.latent(s, a)), a)

        crl_grad, rec_grad = nnx.grad(crl)(rep), nnx.grad(rec)(rep)
        self.assertEqual(norm(crl_grad["decoder"]), 0)
        for name in ("state_encoder", "head", "goal_encoder", "log_scale", "bias"):
            self.assertEqual(norm(rec_grad[name]), 0, name)
        for grad in (crl_grad, rec_grad):
            self.assertGreater(norm(grad["backbone"]), 0)
            self.assertGreater(norm(grad["latent_projection"]), 0)

    def test_actor_gradient_passes_through_frozen_representation(self):
        s, a, _, actor_goals = self.inputs()
        rep = self.a.representation
        z_data = rep.latent(s, a)
        before = pure_state(rep)

        noise = policy_noise(self.a)

        def q_only(actor):
            z = project("latent", actor(s, actor_goals, noise))
            return actor_loss(rep.score(s, z, actor_goals), z, z_data, 0.0)[0]

        rep.log_scale[...] = jnp.log(jnp.array(2.0))
        first = nnx.grad(q_only)(self.a.actor)
        rep.log_scale[...] = jnp.log(jnp.array(9.0))
        scaled = nnx.grad(q_only)(self.a.actor)
        self.assertGreater(norm(first), 0)
        # Score normalization removes the learned temperature from the actor step.
        for x, y in zip(jax.tree.leaves(first), jax.tree.leaves(scaled)):
            np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6)
        rep.log_scale[...] = before["log_scale"]
        self.assertTrue(equal(before, pure_state(rep)))

    def test_stage_ownership_and_joint_equals_separate_updates(self):
        before = pure_state(self.initial)
        states = {}
        for stage in ("representation", "actor", "joint"):
            agent = nnx.clone(self.initial)
            metrics = agent.update(self.b, stage=stage)
            self.assertTrue(bool(metrics["numerics/finite"]))
            states[stage] = pure_state(agent)
            self.assertEqual(int(agent.step[...]), 1)
        rep_keys = ("representation", "representation_optimizer")
        actor_keys = POLICY_KEYS
        for key in actor_keys:
            self.assertTrue(equal(before[key], states["representation"][key]))
            self.assertFalse(equal(before[key], states["actor"][key]))
        for key in rep_keys:
            self.assertTrue(equal(before[key], states["actor"][key]))
            self.assertFalse(equal(before[key], states["representation"][key]))
        # Joint = each optimizer's own step from the same pre-update parameters.
        for key in rep_keys:
            self.assertTrue(equal(states["joint"][key], states["representation"][key]))
        # The actor-stage program computes z without a representation backward
        # pass; XLA fusion differs, so allow rounding-level differences. Both
        # stages draw the same flow and actor noise (one key per update).
        for key in actor_keys:
            for x, y in zip(
                jax.tree.leaves(states["joint"][key]),
                jax.tree.leaves(states["actor"][key]),
            ):
                np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7)
        self.assertEqual(int(self.initial.rngs.updates.count[...]), 0)

    def test_teacher_is_detached_and_flow_trains_only_on_flow_matching(self):
        s, a, _, goals = self.inputs()
        rep = self.a.representation
        z = rep.latent(s, a)
        key = jax.random.key(5)

        def through_flow(flow):
            return self.a.actor_terms(self.a.actor, flow, rep, s, goals, z, key)[0]

        self.assertEqual(norm(nnx.grad(through_flow)(self.a.flow)), 0)
        actor_grad = nnx.grad(
            lambda m: self.a.actor_terms(m, self.a.flow, rep, s, goals, z, key)[0]
        )(self.a.actor)
        self.assertGreater(norm(actor_grad), 0)
        # Flow matching: the documented linear path, velocity y - x_0, per-sample t.
        noise_key, time_key = jax.random.split(key)
        x0 = jax.random.normal(noise_key, z.shape)
        t = jax.random.uniform(time_key, (4, 1))
        x_t = (1 - t[:, :, None]) * x0 + t[:, :, None] * z
        expected = jnp.square(self.a.flow(s, goals, x_t, t) - (z - x0)).mean()
        np.testing.assert_allclose(
            self.a.flow_terms(self.a.flow, rep, s, goals, z, key), expected, rtol=1e-6
        )
        flow_grad = nnx.grad(lambda m: self.a.flow_terms(m, rep, s, goals, z, key))(
            self.a.flow
        )
        self.assertGreater(norm(flow_grad), 0)
        with self.assertRaisesRegex(ValueError, "times"):
            self.a.flow(s, goals, z)
        with self.assertRaisesRegex(ValueError, "times"):
            self.a.actor(s, goals, z, t)

    def test_teacher_is_the_projected_euler_solution_with_shared_noise(self):
        s, a, _, goals = self.inputs()
        rep = self.a.representation
        noise = policy_noise(self.a)
        x = noise
        for i in range(10):
            x = x + self.a.flow(s, goals, x, jnp.full((4, 1), i / 10)) / 10
        teacher = self.a.teacher(self.a.flow, rep, s, goals, noise)
        np.testing.assert_allclose(teacher, project("latent", x), rtol=1e-5, atol=1e-5)
        z = rep.latent(s, a)
        key = jax.random.key(6)
        _, info = self.a.actor_terms(self.a.actor, self.a.flow, rep, s, goals, z, key)
        same = jax.random.normal(key, noise.shape)
        expected = jnp.square(
            one_step(self.a, s, goals, same)
            - self.a.teacher(self.a.flow, rep, s, goals, same)
        ).mean()
        np.testing.assert_allclose(info["distill"], expected, rtol=1e-5)

    def test_latent_noise_stays_on_support_and_uses_update_rng_only(self):
        s, a, _, _ = self.inputs()
        z = self.a.representation.latent(s, a)
        key = make_random_engines(2)[1].task_key(0)
        noisy = self.a.perturb(z, key)
        self.assertGreater(self.c["latent_noise"], 0)
        self.assertFalse(np.allclose(noisy, z))
        np.testing.assert_allclose(noisy.mean(-1), 0, atol=1e-5)
        np.testing.assert_allclose(jnp.square(noisy).mean(-1), 1, atol=1e-3)
        self.a.latent_noise = 0.0
        np.testing.assert_array_equal(self.a.perturb(z, key), z)
        # A rejected update rolls the update stream back.
        counts = {}
        for stage in ("representation", "actor", "joint"):
            agent = nnx.clone(self.initial)
            agent.update(self.b, stage=stage)
            counts[stage] = int(agent.rngs.updates.count[...])
        # One update key per step in every stage, split into latent, flow and
        # actor noise.
        self.assertEqual(counts, {"representation": 1, "actor": 1, "joint": 1})
        agent = nnx.clone(self.initial)
        bad = {**self.b, "observations": np.full_like(self.b["observations"], np.nan)}
        agent.update(bad)
        self.assertEqual(int(agent.rngs.updates.count[...]), 0)
        # Head and decoder read the same noisy latent: noise changes both terms,
        # and a fixed key reproduces both exactly.
        quiet = nnx.clone(self.initial)
        quiet.latent_noise = 0.0
        rep = self.initial.representation
        noisy_terms = self.initial.representation_objective(rep, self.b, key)[1][0]
        again = self.initial.representation_objective(rep, self.b, key)[1][0]
        quiet_terms = quiet.representation_objective(rep, self.b, key)[1][0]
        for name in ("critic/loss_train", "decoder/rec_train"):
            self.assertNotEqual(float(noisy_terms[name]), float(quiet_terms[name]))
            self.assertEqual(float(noisy_terms[name]), float(again[name]))

    def test_weight_decay_shrinks_only_kernels_and_scale_is_capped(self):
        rep = self.a.representation
        before = pure_state(rep)
        zero = jax.tree.map(jnp.zeros_like, nnx.state(rep, nnx.Param))
        self.a.representation_optimizer.update(rep, zero)
        after = pure_state(rep)
        changed = {
            jax.tree_util.keystr(p): not np.array_equal(x, y)
            for (p, x), (_, y) in zip(
                jax.tree.flatten_with_path(before)[0],
                jax.tree.flatten_with_path(after)[0],
            )
        }
        self.assertTrue(any(changed.values()))
        for path, moved in changed.items():
            self.assertEqual(moved, path.endswith("['kernel']"), path)
        s, a, g, _ = self.inputs()
        z = rep.latent(s, a)
        rep.log_scale[...] = jnp.log(jnp.array(1000.0))
        capped = rep.score(s, z, g)
        rep.log_scale[...] = jnp.log(jnp.array(self.c["max_scale"]))
        np.testing.assert_allclose(capped, rep.score(s, z, g), rtol=1e-6)
        grad = nnx.grad(
            lambda m: m.logits(m.phi(s, a), m.goal(g), pairwise=True).sum()
        )(rep)
        self.assertNotEqual(float(grad["log_scale"][...]), 0)
        rep.log_scale[...] = jnp.log(jnp.array(1000.0))
        grad = nnx.grad(
            lambda m: m.logits(m.phi(s, a), m.goal(g), pairwise=True).sum()
        )(rep)
        self.assertEqual(float(grad["log_scale"][...]), 0)

    def test_reencoded_guidance_scores_the_executed_chunk(self):
        rep = self.a.representation
        s, _, _, goals = self.inputs()
        noise = policy_noise(self.a)
        z_hat = one_step(self.a, s, goals, noise)
        executed = rep.latent(s, rep.decode(s, z_hat))
        np.testing.assert_allclose(
            self.a.guided_score(rep, s, z_hat, goals),
            rep.score(s, executed, goals),
            rtol=1e-6,
        )
        before = pure_state(rep)
        grads = {}
        for mode in ("reencoded", "latent"):
            self.a.guidance = mode
            grads[mode] = nnx.grad(
                lambda m: self.a.guided_score(
                    rep, s, project("latent", m(s, goals, noise)), goals
                ).mean()
            )(self.a.actor)
            self.assertGreater(norm(grads[mode]), 0)
        self.assertFalse(equal(grads["reencoded"], grads["latent"]))
        self.assertTrue(equal(before, pure_state(rep)))

    def test_updates_are_reproducible_and_validation_read_only(self):
        other = nnx.clone(self.a)
        self.a.update(self.b)
        other.update(self.b)
        self.assertTrue(equal(pure_state(self.a), pure_state(other)))
        before = pure_state(self.a)
        key = make_random_engines(1)[1].task_key(0)
        source = seeded_source()[0]
        horizons = {
            5: source.sample_at_offset(4, 5),
            20: source.sample_at_offset(4, 20),
        }
        first = self.a.validation_metrics(self.b, key, horizons)
        second = self.a.validation_metrics(self.b, key, horizons)
        self.assertTrue(equal(first, second))
        self.assertTrue(equal(before, pure_state(self.a)))
        self.assertTrue(all(np.isfinite(v) for v in first.values()))
        self.assertEqual(
            set(first), VALIDATION_METRICS | {"critic/auc_5_val", "critic/auc_20_val"}
        )
        train = nnx.clone(self.initial).update(self.b)
        self.assertEqual(set(train), TRAIN_METRICS)

    def test_offset_sampler_returns_exact_future_states_or_none(self):
        source = seeded_source()[0]
        before = source.rng.bit_generator.state
        batch = source.sample_at_offset(8, 20, rng=np.random.default_rng(0))
        self.assertEqual(before, source.rng.bit_generator.state)
        obs, nxt = source.data["observations"], source.data["next_observations"]
        for s, goal in zip(batch["observations"], batch["value_goals"]):
            i = int(np.flatnonzero((obs == s).all(1))[0])
            np.testing.assert_array_equal(goal, nxt[i + 19])
            self.assertEqual(i // 32, (i + 19) // 32)  # same synthetic episode
        self.assertIsNone(source.sample_at_offset(8, 33))

    def test_nonfinite_updates_are_rejected_atomically(self):
        before = pure_state(self.a)
        bad = {**self.b, "observations": np.full_like(self.b["observations"], np.nan)}
        for stage in ("representation", "actor", "joint"):
            self.assertFalse(bool(self.a.update(bad, stage=stage)["numerics/finite"]))
            self.assertTrue(equal(before, pure_state(self.a)))
        with self.assertRaises(ValueError):
            self.a.update(self.b, stage="action")

    def test_update_chunk_matches_sequential_updates_and_rejects_atomically(self):
        source = seeded_source()[0]
        batches = [source.sample(4) for _ in range(3)]
        stacked = jax.tree.map(lambda *x: jnp.stack(x), *batches)
        sequential = nnx.clone(self.initial)
        for batch in batches:
            last = sequential.update(batch)
        metrics = self.a.update_chunk(stacked)
        self.assertTrue(bool(metrics["numerics/finite"]))
        self.assertEqual(int(self.a.step[...]), 3)
        assert_equivalent_training(self, sequential, self.a, 3, self.c, batches[0])
        self.assertAlmostEqual(
            float(metrics["critic/loss_train"]),
            float(last["critic/loss_train"]),
            places=4,
        )
        before = pure_state(self.a)
        bad = jax.tree.map(np.array, stacked)
        bad["observations"][1] = np.nan
        self.assertFalse(bool(self.a.update_chunk(bad)["numerics/finite"]))
        self.assertTrue(equal(before, pure_state(self.a)))

    def test_checkpoint_restore_and_module_initialization(self):
        self.a.update(self.b)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cp"
            save_checkpoint(path, agent=self.a, run_state={})
            other = nnx.clone(self.initial)
            restore_checkpoint(path, agent=other)
            self.a.update(self.b)
            other.update(self.b)
            self.assertTrue(equal(pure_state(self.a), pure_state(other)))
            # Initialization copies parameters only; optimizers and step stay fresh.
            fresh = nnx.clone(self.initial)
            load_modules(read_checkpoint(path), agent=fresh, modules=["representation"])
            state = pure_state(fresh)
            saved = read_checkpoint(path)["agent"]
            self.assertTrue(
                equal(
                    state["representation"],
                    jax.tree.map(np.asarray, saved["representation"]),
                )
            )
            for key in ("representation_optimizer", *POLICY_KEYS, "step"):
                self.assertTrue(equal(state[key], pure_state(self.initial)[key]))
            # A shape mismatch in any requested module leaves the agent unchanged.
            wide = seeded_agent(0, 6, 2, {**self.c, "actor_width": 8})
            save_checkpoint(path, agent=wide, run_state={})
            before = pure_state(fresh)
            with self.assertRaisesRegex(ValueError, "module 'flow'"):
                load_modules(
                    read_checkpoint(path),
                    agent=fresh,
                    modules=["representation", "flow"],
                )
            self.assertTrue(equal(before, pure_state(fresh)))


class OptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = load_config("configs/experiment/smoke.yaml")["agent"]
        cls.b = seeded_source()[0].sample(4)

    def test_component_capacity_is_independent(self):
        agent = variant(
            self.c,
            state_encoder_width=24,
            state_encoder_depth=3,
            goal_encoder_width=20,
            goal_encoder_depth=4,
            head_width=12,
            head_depth=2,
            decoder_width=10,
            action_encoder_width=14,
        )
        rep = agent.representation
        self.assertEqual(len(rep.state_encoder.layers), 4)
        self.assertEqual(rep.state_encoder.layers[-1].out_features, 24)
        self.assertEqual(len(rep.goal_encoder.layers), 5)
        self.assertEqual(rep.goal_encoder.layers[0].out_features, 20)
        self.assertEqual(len(rep.head.layers), 3)
        self.assertEqual(rep.head.layers[0].in_features, 5 * 4 + 24)
        self.assertEqual(rep.decoder.position.shape, (1, 6, 10))
        self.assertEqual(rep.backbone.position.shape, (1, 6, 14))
        self.assertTrue(bool(agent.update(self.b)["numerics/finite"]))

    def test_dot_similarity_has_no_temperature_and_uses_raw_norms(self):
        agent = variant(self.c, similarity="dot")
        rep = agent.representation
        self.assertFalse(hasattr(rep, "log_scale"))
        s, a, g = (self.b[k] for k in ("observations", "action_chunks", "value_goals"))
        phi, psi = rep.phi(s, a), rep.goal(g)
        self.assertFalse(np.allclose(jnp.linalg.norm(phi, axis=-1), 1))
        expected = phi @ psi.T / np.sqrt(self.c["embedding_dim"]) + rep.bias[...]
        np.testing.assert_allclose(
            rep.logits(phi, psi, pairwise=True), expected, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            rep.score(s, rep.latent(s, a), g),
            jnp.diag(expected) - rep.bias[...],
            rtol=1e-5,
            atol=1e-5,
        )
        metrics = agent.update(self.b)
        self.assertTrue(bool(metrics["numerics/finite"]))
        self.assertNotIn("critic/scale_train", metrics)

    def test_actor_inputs_are_detached_representation_features(self):
        agent = variant(self.c, actor_inputs=["goal_embedding", "state_embedding"])
        expected = (
            2 * 6
            + self.c["embedding_dim"]
            + self.c["state_encoder_width"]
            + 5 * self.c["latent_dim"]
        )
        self.assertEqual(agent.actor.network.layers[0].in_features, expected)
        self.assertEqual(agent.flow.network.layers[0].in_features, expected + 1)
        before = pure_state(agent.representation)
        self.assertTrue(bool(agent.update(self.b, stage="actor")["numerics/finite"]))
        self.assertTrue(equal(before, pure_state(agent.representation)))
        s, g = self.b["observations"], self.b["value_goals"]
        key = jax.random.key(0)
        for kind in ("actor", "flow"):
            self.assertEqual(agent.policy(kind)(s, g, key).shape, (4, 5, 2))
            self.assertEqual(agent.policy(kind)(s[0], g[0], key).shape, (5, 2))

    def test_distill_weight_scales_only_the_distillation_term(self):
        score = jnp.array([2.0, 0.0, -2.0, 4.0])
        y, teacher = jnp.ones((4, 5, 4)), jnp.zeros((4, 5, 4))
        loss, (q_loss, distill) = actor_loss(score, y, teacher, 3.0)
        np.testing.assert_allclose(q_loss, -1 / 2, rtol=1e-6)
        np.testing.assert_allclose(distill, 1.0)
        np.testing.assert_allclose(loss, q_loss + 3 * distill)
        with self.assertRaisesRegex(ValueError, "shape"):
            actor_loss(score, y, teacher[..., :2], 1.0)
        with self.assertRaisesRegex(ValueError, "shape"):
            flow_matching_loss(lambda x, t: x[..., :2], y, jax.random.key(0))
        ratios = {}
        for weight in (0.0, 1.0, 10.0):
            agent = variant(self.c, distill_weight=weight)
            ratios[weight] = float(
                agent.validation_metrics(self.b, jax.random.key(0), {})[
                    "balance/q_to_distill_val"
                ]
            )
            metrics = agent.update(self.b, stage="actor")
            self.assertTrue(bool(metrics["numerics/finite"]))
        # Zero weight: no distillation gradient (ratio = |grad q| / 1e-8).
        self.assertGreater(ratios[0.0], 1e6)
        np.testing.assert_allclose(ratios[1.0] / ratios[10.0], 10, rtol=1e-4)


class ActorOutputTests(unittest.TestCase):
    """actor_output latent vs action: only the policy's output space differs."""

    @classmethod
    def setUpClass(cls):
        cls.c = load_config("configs/experiment/smoke.yaml")["agent"]
        cls.agents = {m: variant(cls.c, actor_output=m) for m in ("latent", "action")}
        source = seeded_source()[0]
        cls.b = source.sample(4)
        cls.batches = [source.sample(4) for _ in range(3)]

    def setUp(self):
        self.latent, self.action = (
            nnx.clone(self.agents[m]) for m in ("latent", "action")
        )

    def inputs(self):
        return (self.b[k] for k in ("observations", "action_chunks", "actor_goals"))

    def test_output_shapes_and_inference_paths(self):
        s, a, g = self.inputs()
        self.assertEqual(self.latent.actor.shape, (5, self.c["latent_dim"]))
        self.assertEqual(self.action.actor.shape, a.shape[1:])
        key = jax.random.key(1)
        noise = jax.random.normal(key, a.shape)
        # Action outputs are clipped (FQL), not squashed.
        self.action.actor.network.layers[-1].bias[...] += 3.0
        raw = self.action.actor(s, g, noise)
        self.assertTrue((np.abs(raw) > 1).any())
        chunk = one_step(self.action, s, g, noise)
        np.testing.assert_array_equal(chunk, jnp.clip(raw, -1, 1))
        np.testing.assert_allclose(self.action.policy()(s, g, key), chunk, atol=1e-6)
        self.assertEqual(self.action.policy("flow")(s[0], g[0], key).shape, (5, 2))
        # The decoder is on the latent inference path only.
        for mode, agent in (("latent", self.latent), ("action", self.action)):
            for kind in ("actor", "flow"):
                before = agent.policy(kind)(s, g, key)
                agent.representation.decoder.output.bias[...] += 0.5
                after = agent.policy(kind)(s, g, key)
                self.assertEqual(
                    np.allclose(before, after), mode == "action", (mode, kind)
                )
        # Both modes and both policies run through the task evaluator.
        for mode, agent in (("latent", self.latent), ("action", self.action)):
            for kind in ("actor", "flow"):
                metrics = evaluate_rollouts(
                    agent.policy(kind),
                    FakeEnv(),
                    engine=make_random_engines(0)[1],
                    episodes=1,
                    execution_length=2,
                )
                self.assertTrue(all(np.isfinite(v) for v in metrics.values()), mode)

    def test_initialization_differs_only_in_policy_networks(self):
        latent, action = pure_state(self.latent), pure_state(self.action)
        for key in ("representation", "representation_optimizer", "rngs", "step"):
            self.assertTrue(equal(latent[key], action[key]), key)
        for name, extra in (("flow", 1), ("actor", 0)):
            # The flattened input x and the output both have width H * D.
            for state, width in ((latent, 4), (action, 2)):
                layers = state[name]["network"]["layers"]
                self.assertEqual(
                    layers[0]["kernel"].shape, (2 * 6 + 5 * width + extra, 32)
                )
                self.assertEqual(layers[max(layers)]["kernel"].shape, (32, 5 * width))

    def test_flow_target_distillation_and_guidance_use_the_matching_space(self):
        s, a, g = self.inputs()
        rep = self.action.representation
        z = rep.latent(s, a)
        key = jax.random.key(2)
        np.testing.assert_array_equal(self.action.flow_target(z, a), a)
        np.testing.assert_array_equal(self.latent.flow_target(z, a), z)
        noise = jax.random.normal(key, a.shape)
        chunk = one_step(self.action, s, g, noise)
        np.testing.assert_allclose(
            self.action.guided_score(rep, s, chunk, g),
            rep.score(s, rep.latent(s, chunk), g),
            rtol=1e-6,
        )
        # Action teacher: clipped Euler solution; student: unclipped (FQL).
        self.action.flow.network.layers[-1].bias[...] += 3.0
        self.action.actor.network.layers[-1].bias[...] += 3.0
        teacher = self.action.teacher(self.action.flow, rep, s, g, noise)
        self.assertLessEqual(float(jnp.abs(teacher).max()), 1.0)
        raw = self.action.actor(s, g, noise)
        _, info = self.action.actor_terms(
            self.action.actor, self.action.flow, rep, s, g, z, key
        )
        np.testing.assert_allclose(
            info["distill"], jnp.square(raw - teacher).mean(), rtol=1e-5
        )
        self.assertGreater(
            float(info["distill"]),
            float(jnp.square(jnp.clip(raw, -1, 1) - teacher).mean()),
        )

    def test_action_gradients_pass_the_encoder_but_not_the_decoder(self):
        s, a, g = self.inputs()
        key = jax.random.key(3)

        def grad(agent, name, wrt):
            """Gradient of one actor-loss term w.r.t. the actor or representation."""

            def term(model):
                rep = model if wrt == "representation" else agent.representation
                actor = model if wrt == "actor" else agent.actor
                _, info = agent.actor_terms(
                    actor, agent.flow, rep, s, g, rep.latent(s, a), key
                )
                return info["q_loss"] if name == "q" else info["distill"]

            return nnx.grad(term)(getattr(agent, wrt))

        before = pure_state(self.action.representation)
        for name in ("q", "distill"):
            self.assertGreater(norm(grad(self.action, name, "actor")), 0, name)
        q_rep = {
            "latent": grad(self.latent, "q", "representation"),
            "action": grad(self.action, "q", "representation"),
        }
        self.assertEqual(norm(q_rep["action"]["decoder"]), 0)
        self.assertGreater(norm(q_rep["latent"]["decoder"]), 0)
        for part in ("backbone", "latent_projection", "head", "goal_encoder"):
            self.assertGreater(norm(q_rep["action"][part]), 0, part)
        self.assertTrue(equal(before, pure_state(self.action.representation)))

    def test_optimizer_ownership_and_identical_representation_training(self):
        rep_keys = ("representation", "representation_optimizer")
        before = pure_state(self.action)
        for stage in STAGES:
            agent = nnx.clone(self.action)
            self.assertTrue(bool(agent.update(self.b, stage=stage)["numerics/finite"]))
            after = pure_state(agent)
            for key in rep_keys:
                self.assertEqual(
                    equal(before[key], after[key]), stage == "actor", (stage, key)
                )
            for key in POLICY_KEYS:
                self.assertEqual(
                    equal(before[key], after[key]),
                    stage == "representation",
                    (stage, key),
                )
        # Representation updates never read the policy: from the same seed and
        # batches, both modes train the representation and draw update keys
        # identically (up to rounding between the two XLA programs).
        states = {}
        for mode, agent in (("latent", self.latent), ("action", self.action)):
            for batch in self.batches:
                self.assertTrue(bool(agent.update(batch)["numerics/finite"]))
            states[mode] = pure_state(agent)
        for key in (*rep_keys, "rngs", "step"):
            for x, y in zip(
                jax.tree.leaves(states["latent"][key]),
                jax.tree.leaves(states["action"][key]),
            ):
                np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7, err_msg=key)

    def test_metrics_in_action_mode(self):
        before = pure_state(self.action)
        val = self.action.validation_metrics(self.b, jax.random.key(0), {})
        self.assertEqual(set(val), VALIDATION_METRICS - LATENT_ONLY_METRICS)
        self.assertTrue(all(np.isfinite(v) for v in val.values()))
        self.assertTrue(equal(before, pure_state(self.action)))
        self.assertEqual(set(nnx.clone(self.action).update(self.b)), TRAIN_METRICS)

    def test_checkpoints_restore_within_mode_and_share_representation(self):
        self.action.update(self.b)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cp"
            save_checkpoint(path, agent=self.action, run_state={})
            other = nnx.clone(self.agents["action"])
            restore_checkpoint(path, agent=other)
            self.assertTrue(equal(pure_state(self.action), pure_state(other)))
            before = pure_state(self.latent)
            with self.assertRaisesRegex(ValueError, "agent state"):
                restore_checkpoint(path, agent=self.latent)
            self.assertTrue(equal(before, pure_state(self.latent)))
            # The representation is interchangeable between modes.
            load_modules(
                read_checkpoint(path), agent=self.latent, modules=["representation"]
            )
            self.assertTrue(
                equal(
                    pure_state(self.latent)["representation"],
                    pure_state(self.action)["representation"],
                )
            )


class ContrastiveLossTests(unittest.TestCase):
    def test_contrastive_loss_variants_and_symmetric(self):
        logits = jnp.array(
            [
                [2.0, -1.0, 0.5],
                [0.2, 1.5, -0.5],
                [-1.5, 0.3, 1.0],
            ],
            dtype=jnp.float32,
        )
        n = logits.shape[0]
        labels = 2 * jnp.eye(n) - 1
        expected_binary = -jax.nn.log_sigmoid(labels * logits).sum(-1).mean()
        np.testing.assert_allclose(
            contrastive_loss(logits, "binary_nce"), expected_binary, rtol=1e-6
        )

        eye = jnp.eye(n)
        pos = -jax.nn.log_sigmoid(jnp.diag(logits)).mean()
        neg = (-jax.nn.log_sigmoid(-logits) * (1.0 - eye)).sum(-1).mean() / (n - 1)
        expected_balanced = 0.5 * (pos + neg)
        np.testing.assert_allclose(
            contrastive_loss(logits, "balanced_binary_nce"),
            expected_balanced,
            rtol=1e-6,
        )

        expected_infonce = -jnp.diag(jax.nn.log_softmax(logits, axis=-1)).mean()
        expected_infonce_t = -jnp.diag(jax.nn.log_softmax(logits.T, axis=-1)).mean()
        np.testing.assert_allclose(
            contrastive_loss(logits, "infonce"), expected_infonce, rtol=1e-6
        )
        np.testing.assert_allclose(
            contrastive_loss(logits, "infonce", symmetric=True),
            0.5 * (expected_infonce + expected_infonce_t),
            rtol=1e-6,
        )

        with self.assertRaises(ValueError):
            contrastive_loss(logits, "unknown")

    def test_bias_init_and_agent_updates_across_losses(self):
        cfg = load_config("configs/experiment/smoke.yaml")["agent"]
        batch = seeded_source()[0].sample(4)
        expected_bias = {
            "binary_nce": -np.log(255.0),
            "balanced_binary_nce": 0.0,
            "infonce": 0.0,
        }
        for kind, target_bias in expected_bias.items():
            agent = variant(
                cfg, contrastive_loss=kind, contrastive_symmetric=(kind == "infonce")
            )
            np.testing.assert_allclose(
                float(agent.representation.bias[...]), target_bias, atol=1e-6
            )
            train_metrics = agent.update(batch)
            self.assertTrue(bool(train_metrics["numerics/finite"]))
            val_metrics = agent.validation_metrics(batch, jax.random.key(0), {})
            self.assertTrue(np.isfinite(float(val_metrics["balance/crl_to_rec_val"])))
            self.assertEqual(set(val_metrics), VALIDATION_METRICS)

    def test_contrastive_config_validation_and_upgrade(self):
        full_cfg = load_config("configs/experiment/smoke.yaml")
        with self.assertRaises(ValueError):
            validate_agent({**full_cfg["agent"], "contrastive_loss": "softmax"})
        with self.assertRaises(ValueError):
            validate_agent({**full_cfg["agent"], "contrastive_symmetric": 1})
