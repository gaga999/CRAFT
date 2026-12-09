"""Loss-only online Ant swaps: reductions, gradients, owners and real rollouts."""

import json
import tempfile
import unittest
from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from craft.agents.craft import CRAFTAgent
from craft.baselines.crl import CRLNetworks, update_critic_binary_nce
from craft.config import (
    load_online_config,
    online_schedule,
    upgrade_saved_online_config,
)
from craft.envs.jaxgcrl import GoalSpec
from craft.experiments_online import check_online_restore, run_online
from craft.losses.contrastive import contrastive_loss, contrastive_objective
from craft.utils.checkpoint import pure_state
from craft.utils.random import make_random_engines
from craft.vendor.jaxgcrl.agents.crl.crl import Transition
from craft.vendor.jaxgcrl.agents.crl.losses import (
    contrastive_loss_fn,
    pairwise_energy_fn,
    update_actor_and_alpha,
)

CRAFT_SWAP = [
    "agent.chunk_length=1",
    "agent.bc_weight=0",
    "agent.contrastive_loss_fn=bwd_infonce",
    "agent.logsumexp_penalty_coeff=0.1",
    "collection.execution_length=1",
    "evaluation.execution_length=1",
]
CRL_SWAP = [
    "crl.chunk_length=1",
    "crl.contrastive_loss_fn=binary_nce_corrected",
    "crl.logsumexp_penalty_coeff=0",
]
SPEC = GoalSpec(31, 29, (0, 1), 8)


def assert_tree_close(test, actual, expected, **kwargs):
    test.assertEqual(jax.tree.structure(actual), jax.tree.structure(expected))
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(x, y, **kwargs)


class LossReductionTests(unittest.TestCase):
    def test_binary_matches_analytic_gradient_and_corrects_upstream_batch_factor(self):
        for n in (2, 8, 256):
            # Asymmetric, nonuniform logits detect axis and label mistakes.
            x = jax.random.normal(jax.random.key(n), (n, n)) * 3 - 2
            loss, grad = jax.value_and_grad(contrastive_loss)(x)
            legacy, legacy_grad = jax.value_and_grad(
                lambda v: contrastive_loss_fn("binary_nce", v)
            )(x)
            np.testing.assert_allclose(loss, n * legacy, rtol=2e-6)
            np.testing.assert_allclose(grad, n * legacy_grad, atol=1e-7, rtol=3e-6)
            np.testing.assert_allclose(
                grad, (jax.nn.sigmoid(x) - jnp.eye(n)) / n, atol=1e-7
            )

    def test_backward_loss_and_gradient_match_upstream_including_penalty_axes(self):
        for n in (2, 8, 256):
            x = jax.random.normal(jax.random.key(n), (n, n)) * 2

            def reference(v):
                return contrastive_loss_fn("bwd_infonce", v) + 0.1 * jnp.mean(
                    jax.nn.logsumexp(v + 1e-6, axis=1) ** 2
                )

            actual = jax.value_and_grad(
                lambda v: contrastive_objective(v, "bwd_infonce", 0.1)[0]
            )(x)
            expected = jax.value_and_grad(reference)(x)
            assert_tree_close(self, actual, expected, rtol=1e-6, atol=1e-7)
            # Closed-form gradient: column softmax for NCE, row softmax for LSE.
            expected_grad = (jax.nn.softmax(x, axis=0) - jnp.eye(n)) / n
            expected_grad += (
                0.2
                / n
                * jax.nn.logsumexp(x + 1e-6, axis=1)[:, None]
                * jax.nn.softmax(x, axis=1)
            )
            np.testing.assert_allclose(actual[1], expected_grad, atol=2e-7, rtol=1e-5)

    def test_extreme_logits_stay_finite_and_zero_penalty_is_exact(self):
        x = jnp.array([[1000.0, -1000.0], [1000.0, -1000.0]])
        for name, coeff in (("binary_nce", 0), ("bwd_infonce", 0.1)):
            loss, grad = jax.value_and_grad(
                lambda v, name=name, coeff=coeff: contrastive_objective(v, name, coeff)[
                    0
                ]
            )(x)
            self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all())
        loss, terms = contrastive_objective(x, "binary_nce")
        self.assertEqual(float(terms["logsumexp_penalty"]), 0)
        self.assertEqual(float(loss), float(contrastive_loss(x)))


class AblationConfigTests(unittest.TestCase):
    def test_only_requested_settings_change(self):
        for path, overrides, section, changes in (
            (
                "configs/online/ant.yaml",
                CRAFT_SWAP,
                "agent",
                {
                    "chunk_length",
                    "bc_weight",
                    "contrastive_loss_fn",
                    "logsumexp_penalty_coeff",
                },
            ),
            (
                "configs/online/ant_crl.yaml",
                CRL_SWAP,
                "crl",
                {
                    "contrastive_loss_fn",
                    "logsumexp_penalty_coeff",
                },
            ),
        ):
            base = load_online_config(path)
            swap = load_online_config(path, overrides)
            before, after = deepcopy(base), deepcopy(swap)
            for key in changes:
                del before[section][key], after[section][key]
            self.assertEqual(before, after)
            self.assertEqual(swap["seed"], 0)
            self.assertEqual(swap["train"]["total_env_steps"], 10_000_000)
            schedule = online_schedule(swap)
            self.assertEqual(
                schedule["iterations"] * schedule["steps_per_iteration"], 10_031_104
            )
        for override in (
            "agent.contrastive_loss_fn=typo",
            "agent.logsumexp_penalty_coeff=-0.1",
            "agent.logsumexp_penalty_coeff=nan",
            "agent.logsumexp_penalty_coeff=inf",
        ):
            with self.assertRaises(ValueError):
                load_online_config("configs/online/ant.yaml", [override])
        with self.assertRaisesRegex(ValueError, "logsumexp_penalty_coeff=0"):
            load_online_config("configs/online/ant_crl.yaml", CRL_SWAP[:-1])

    def test_legacy_config_upgrade_and_changed_objective_restore_rejection(self):
        config = load_online_config("configs/online/ant.yaml")
        legacy = deepcopy(config)
        for key in ("contrastive_loss_fn", "logsumexp_penalty_coeff"):
            del legacy["agent"][key]
        self.assertEqual(upgrade_saved_online_config(legacy), config)
        saved = {"kind": "online", "config": legacy, "iteration": 0, "env_steps": 0}
        check_online_restore(config, saved, evaluate=False)
        swap = load_online_config("configs/online/ant.yaml", CRAFT_SWAP)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_online_restore(swap, saved, evaluate=False)
        config = load_online_config("configs/online/ant_crl.yaml")
        swap = load_online_config("configs/online/ant_crl.yaml", CRL_SWAP)
        saved["config"] = config
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_online_restore(swap, saved, evaluate=False)


class AgentLossSwapTests(unittest.TestCase):
    def test_craft_swap_preserves_initialization_actor_and_decoder_gradient_ownership(
        self,
    ):
        config = load_online_config("configs/online/smoke.yaml", CRAFT_SWAP)["agent"]

        def agent(loss, coeff):
            engine, _ = make_random_engines(0)
            return CRAFTAgent.create(
                29,
                8,
                {
                    **config,
                    "contrastive_loss_fn": loss,
                    "logsumexp_penalty_coeff": coeff,
                },
                rngs=engine.jax,
                batch_size=8,
                goal_dim=2,
            )

        base, swap = agent("binary_nce", 0), agent("bwd_infonce", 0.1)
        assert_tree_close(self, pure_state(base), pure_state(swap), atol=0, rtol=0)
        keys = jax.random.split(jax.random.key(17), 5)
        batch = {
            "observations": jax.random.normal(keys[0], (8, 29)),
            "action_chunks": jax.random.uniform(
                keys[1], (8, 1, 8), minval=-1, maxval=1
            ),
            "value_goals": jax.random.normal(keys[2], (8, 2)),
            "actor_goals": jax.random.normal(keys[3], (8, 2)),
        }

        def critic_gradient(a):
            def critic(rep):
                s = batch["observations"]
                z = a.perturb(rep.latent(s, batch["action_chunks"]), keys[4])
                return a.critic_objective(
                    rep.logits(
                        rep.embed(z, rep.state_features(s)),
                        rep.goal(batch["value_goals"]),
                        pairwise=True,
                    )
                )[0]

            return nnx.grad(critic)(a.representation)

        for a in (base, swap):
            grad = critic_gradient(a)
            self.assertEqual(float(optax.tree.norm(grad["decoder"])), 0)
            self.assertGreater(float(optax.tree.norm(grad["backbone"])), 0)
            self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(grad)))
        before = nnx.state(base.representation)
        for a in (base, swap):
            self.assertTrue(bool(a.update(batch, stage="actor")["numerics/finite"]))
            assert_tree_close(self, nnx.state(a.representation), before, atol=0, rtol=0)
        assert_tree_close(
            self, nnx.state(base.actor), nnx.state(swap.actor), atol=0, rtol=0
        )
        metrics = swap.validation_metrics(batch, keys[4], {})
        for key in (
            "critic/contrastive_val",
            "critic/logsumexp_penalty_val",
            "balance/grad_norm_contrastive_val",
            "balance/grad_norm_logsumexp_penalty_val",
            "balance/logsumexp_to_contrastive_val",
        ):
            self.assertTrue(np.isfinite(metrics[key]), key)
        np.testing.assert_allclose(
            metrics["critic/loss_val"],
            metrics["critic/contrastive_val"] + metrics["critic/logsumexp_penalty_val"],
        )

    def test_crl_binary_update_matches_corrected_parameter_gradient_and_fixes_owners(
        self,
    ):
        config = load_online_config("configs/online/smoke_crl.yaml", CRL_SWAP)
        networks = CRLNetworks(config, SPEC)
        initial = networks.init_from_key(jax.random.key(0))
        n = 8
        keys = jax.random.split(jax.random.key(3), 4)
        transitions = Transition(
            observation=jax.random.normal(keys[0], (n, 31)),
            action=jax.random.uniform(keys[1], (n, 8), minval=-1, maxval=1),
            reward=jnp.zeros(n),
            discount=jnp.ones(n),
            extras={"future_state": jax.random.normal(keys[2], (n, 29))},
        )
        models = {
            "actor": networks.actor,
            "sa_encoder": networks.sa_encoder,
            "g_encoder": networks.g_encoder,
        }
        context = {
            **vars(networks.crl),
            "state_size": 29,
            "goal_indices": (0, 1),
            "target_entropy": networks.target_entropy,
        }

        def legacy_loss(params):
            sa = networks.sa_encoder.apply(
                params["sa_encoder"],
                jnp.concatenate(
                    [
                        transitions.observation[:, :29],
                        transitions.action,
                    ],
                    axis=-1,
                ),
            )
            g = networks.g_encoder.apply(
                params["g_encoder"], transitions.observation[:, 29:]
            )
            return contrastive_loss_fn("binary_nce", pairwise_energy_fn("norm", sa, g))

        legacy, grad = jax.value_and_grad(legacy_loss)(initial.critic_state.params)
        expected = initial.critic_state.apply_gradients(
            grads=jax.tree.map(lambda x: n * x, grad)
        )
        updated, metrics = update_critic_binary_nce(
            context, models, transitions, initial, keys[3]
        )
        assert_tree_close(self, updated.critic_state, expected, rtol=2e-5, atol=1e-7)
        assert_tree_close(
            self, updated.actor_state, initial.actor_state, atol=0, rtol=0
        )
        assert_tree_close(
            self, updated.alpha_state, initial.alpha_state, atol=0, rtol=0
        )
        np.testing.assert_allclose(metrics["critic_loss"], n * legacy, rtol=1e-6)
        np.testing.assert_allclose(
            metrics["critic_grad_norm"], n * optax.global_norm(grad), rtol=1e-6
        )
        self.assertEqual(float(metrics["logsumexp_penalty"]), 0)
        self.assertGreater(float(metrics["critic_grad_norm"]), 0)
        # The actor+alpha function is unchanged and only owns its two states.
        actor_updated, _ = update_actor_and_alpha(
            context, models, transitions, initial, keys[3]
        )
        assert_tree_close(
            self, actor_updated.critic_state, initial.critic_state, atol=0, rtol=0
        )
        self.assertGreater(
            float(
                optax.global_norm(
                    jax.tree.map(
                        lambda x, y: x - y,
                        actor_updated.actor_state.params,
                        initial.actor_state.params,
                    )
                )
            ),
            0,
        )

    def test_both_ablations_train_and_evaluate_on_real_ant_at_smoke_scale(self):
        common = [
            "env.episode_length=9",
            "replay.capacity=20",
            "replay.prefill_steps=9",
            "collection.unroll_length=4",
            "train.total_env_steps=80",
        ]
        with tempfile.TemporaryDirectory() as directory:
            for path, overrides, loss_key in (
                (
                    "configs/online/smoke.yaml",
                    [*CRAFT_SWAP, "train.updates_per_rollout=2"],
                    "critic/loss_train",
                ),
                (
                    "configs/online/smoke_crl.yaml",
                    [*CRL_SWAP, "replay.batch_size=16"],
                    "crl/critic_loss_train",
                ),
            ):
                config = load_online_config(
                    path, [*common, *overrides, f"output_dir={directory}/run"]
                )
                session = run_online(config)
                rows = [
                    json.loads(line)
                    for line in (session / "metrics.jsonl").read_text().splitlines()
                ]
                final = rows[-1]
                self.assertTrue(np.isfinite(final[loss_key]))
                self.assertIn("evaluation/success", final)
                self.assertEqual(
                    json.loads((session / "status.json").read_text())["status"],
                    "completed",
                )


if __name__ == "__main__":
    unittest.main()
