"""Online runs: replay/goal sampling, collection, ownership, lifecycle, CRL baseline."""

import json
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from omegaconf.errors import OmegaConfBaseException

from craft.agents.craft import CRAFTAgent
from craft.config import (
    load_config,
    load_experiment,
    load_online_config,
    online_schedule,
    upgrade_saved_config,
    upgrade_saved_online_config,
)
from craft.data.replay import ChunkReplay, truncated_geometric
from craft.envs.jaxgcrl import environment_identity, make_env, wrap_training
from craft.experiments_online import CRAFTRun, run_online
from craft.models.representation import normalize_latent, unit
from craft.policies.chunk import act, behavior_chunk, execute_chunks
from craft.trainers.online import OnlineTrainer
from craft.utils.checkpoint import pure_state, read_checkpoint
from craft.utils.random import make_random_engines

SMOKE = "configs/online/smoke.yaml"
SMOKE_CRL = "configs/online/smoke_crl.yaml"


def reference_insert(data, position, update):
    """JaxGCRL TrajectoryUniformSamplingQueue.insert_internal in NumPy."""
    roll = min(0, len(data) - position - len(update))
    if roll:
        data = np.roll(data, roll, axis=0)
    position += roll
    data = data.copy()
    data[position : position + len(update)] = update
    return data, (position + len(update)) % (len(data) + 1)


def replay_with(traj_id, *, chunk_length=3, validation_envs=1, discount=0.9):
    """Replay holding [T, E] trajectory ids; observation[..., 0] = row, [1] = column."""
    t, e = traj_id.shape
    replay = ChunkReplay(
        capacity=t,
        num_envs=e,
        validation_envs=validation_envs,
        chunk_length=chunk_length,
        discount=discount,
        state_dim=3,
        goal_indices=(0, 1),
    )
    rows, cols = np.meshgrid(np.arange(t), np.arange(e), indexing="ij")
    obs = np.stack([rows, cols, traj_id, np.zeros_like(rows)], -1).astype(np.float32)
    actions = np.stack([rows, cols], -1).astype(np.float32)
    state = replay.insert(replay.init(4, 2), obs, actions, traj_id.astype(np.float32))
    return replay, state


def smoke_config(directory, *overrides, path=SMOKE):
    return load_online_config(path, [f"output_dir={directory}/run", *overrides])


def assert_trees_equal(test, a, b):
    left, right = jax.tree.leaves(a), jax.tree.leaves(b)
    test.assertEqual(jax.tree.structure(a), jax.tree.structure(b))
    for x, y in zip(left, right):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


class ReplayTests(unittest.TestCase):
    def test_insert_matches_jaxgcrl_fifo_roll(self):
        replay = ChunkReplay(
            capacity=7,
            num_envs=2,
            validation_envs=0,
            chunk_length=1,
            discount=0.9,
            state_dim=1,
            goal_indices=(0,),
        )
        state = replay.init(1, 1)
        reference, position = np.zeros((7, 2, 1), np.float32), 0
        for start in range(0, 30, 3):
            update = np.arange(start, start + 3, dtype=np.float32)[:, None, None]
            update = np.repeat(update, 2, axis=1)
            state = replay.insert(state, update, update, update[..., 0])
            reference, position = reference_insert(reference, position, update)
            np.testing.assert_array_equal(state.observations, reference)
            self.assertEqual(int(state.size), position)

    def test_anchors_chunks_and_goals_stay_in_one_trajectory(self):
        # Column 0: episodes of 4, 6, 2 (too short for H=3), 8 rows; column 2
        # is the held-out split; the last rows are an unfinished episode.
        ids = np.zeros((20, 3), np.int32)
        ids[:, 0] = np.repeat([1, 2, 3, 4], [4, 6, 2, 8])
        ids[:, 1] = np.repeat([1, 2], [11, 9])
        ids[:, 2] = np.repeat([5, 6, 7], [5, 5, 10])
        replay, state = replay_with(ids)
        end = np.asarray(state.segment_end)
        for e in range(3):
            for t in range(20):
                same = np.flatnonzero(ids[:, e] == ids[t, e])
                self.assertEqual(end[t, e], same.max(), (t, e))
        valid = np.asarray(replay.anchor_mask(state))
        expected = (end - np.arange(20)[:, None]) >= 2  # chunk of 3 inside
        np.testing.assert_array_equal(valid, expected)
        self.assertEqual(
            tuple(int(x) for x in replay.counts(state)),
            (int(expected[:, :2].sum()), int(expected[:, 2].sum())),
        )
        for split, columns in (("train", {0, 1}), ("validation", {2})):
            batch = jax.jit(replay.sample, static_argnums=(2, 3))(
                state, jax.random.key(3), 4096, split
            )
            rows = np.asarray(batch["observations"][:, 0]).astype(int)
            cols = np.asarray(batch["observations"][:, 1]).astype(int)
            self.assertEqual(set(cols), columns)
            self.assertTrue(valid[rows, cols].all())
            chunk = np.asarray(batch["action_chunks"])
            np.testing.assert_array_equal(chunk[..., 0], rows[:, None] + np.arange(3))
            np.testing.assert_array_equal(
                chunk[..., 1], cols[:, None] + 0 * chunk[..., 1]
            )
            for name in ("value_goals", "actor_goals"):
                goal_rows = np.asarray(batch[name][:, 0]).astype(int)
                np.testing.assert_array_equal(batch[name][:, 1], cols)
                self.assertTrue((goal_rows > rows).all(), name)
                self.assertTrue((ids[goal_rows, cols] == ids[rows, cols]).all(), name)
            # The goal never reaches past the last stored row of its episode.
            self.assertTrue(
                (np.asarray(batch["value_goals"][:, 0]) <= end[rows, cols]).all()
            )

    def test_goal_offsets_match_jaxgcrl_discounted_future(self):
        # JaxGCRL flatten_batch: P(goal row j | t) proportional to discount^(j - t)
        # over later rows of the same trajectory.
        discount, n = 0.9, 400000
        limit = jnp.array([1, 3, 12, 60], jnp.int32)
        draws = jax.jit(jax.vmap(truncated_geometric, in_axes=(0, None, None)))(
            jax.random.split(jax.random.key(0), n), limit, discount
        )
        for i, r in enumerate(np.asarray(limit)):
            k = np.arange(1, r + 1)
            pmf = discount**k / (discount**k).sum()
            empirical = np.bincount(np.asarray(draws[:, i]), minlength=r + 1)[1:] / n
            self.assertLess(0.5 * np.abs(empirical - pmf).sum(), 0.005, r)
        ids = np.ones((40, 2), np.int32)
        replay, state = replay_with(ids, chunk_length=2, validation_envs=0)
        batch = replay.sample(state, jax.random.key(1), 50000)
        rows = np.asarray(batch["observations"][:, 0]).astype(int)
        actor = np.asarray(batch["actor_goals"][:, 0]).astype(int) - rows
        remaining = 39 - rows
        # Actor goals: uniform over the remaining states (CRAFT offline), so
        # E[(k - 1/2) / R] = 1/2 for every R.
        np.testing.assert_allclose(np.mean((actor - 0.5) / remaining), 0.5, atol=0.01)
        self.assertTrue(((actor >= 1) & (actor <= remaining)).all())

    def test_exact_offset_batches(self):
        ids = np.repeat([[1], [2]], [30, 30], axis=0).repeat(2, axis=1)
        replay, state = replay_with(ids)
        batch, count = replay.sample_at_offset(state, jax.random.key(0), 512, 7)
        rows = np.asarray(batch["observations"][:, 0]).astype(int)
        self.assertEqual(int(count), 2 * (30 - 7))  # held-out column only
        np.testing.assert_array_equal(np.asarray(batch["value_goals"][:, 0]), rows + 7)
        self.assertTrue((np.asarray(batch["observations"][:, 1]) == 1).all())
        _, count = replay.sample_at_offset(state, jax.random.key(0), 8, 31)
        self.assertEqual(int(count), 0)


class CollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env, cls.spec = make_env("ant", "spring")

    def test_ant_spec_and_identity(self):
        self.assertEqual(
            (self.spec.observation_dim, self.spec.state_dim, self.spec.action_dim),
            (31, 29, 8),
        )
        self.assertEqual(self.spec.goal_indices, (0, 1))
        identity = environment_identity("ant", "spring", 1000, self.spec)
        self.assertEqual(identity["commit"], "06e01a9f68edc738a72f34e35895184387ef1c66")
        with self.assertRaises(ValueError):
            make_env("humanoid", "spring")

    def test_stored_rows_follow_jaxgcrl_trajectory_ids(self):
        env = wrap_training(self.env, 7)
        # brax expects raw uint32[2] keys, as the trainer passes.
        state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), 2))
        first = np.asarray(state.obs)
        step = jax.jit(env.step)
        ids, observations = [], []
        for _ in range(17):
            observations.append(np.asarray(state.obs))
            state = step(state, jnp.zeros((2, 8)))
            ids.append(np.asarray(state.info["traj_id"]))
        ids, observations = np.stack(ids), np.stack(observations)
        # Rows are (pre-step obs, post-step id): one id per 7-step episode.
        np.testing.assert_array_equal(ids[:, 0], np.repeat([1, 2, 3], [7, 7, 3]))
        # Each episode starts from the env's cached first state (brax AutoReset).
        for start in (0, 7, 14):
            np.testing.assert_allclose(observations[start], first, atol=1e-6)

    def test_chunk_execution_replans_on_schedule_and_after_resets(self):
        calls = []

        def plan():
            calls.append(None)
            return jnp.arange(2 * 4, dtype=jnp.float32).reshape(1, 4, 2).repeat(3, 0)

        chunk = jnp.zeros((3, 4, 2))
        position = jnp.full((3,), 2, jnp.int32)
        actions = []
        for i in range(5):
            action, chunk, position = execute_chunks(plan, chunk, position, 2)
            actions.append(np.asarray(action[:, 0]))
            if i == 2:  # env 1 resets after its third action
                position = position.at[1].set(2)
        actions = np.stack(actions)
        np.testing.assert_array_equal(actions[:, 0], [0, 2, 0, 2, 0])
        np.testing.assert_array_equal(actions[:, 1], [0, 2, 0, 0, 2])

    def test_exploration_noise_bounds_support_and_determinism(self):
        engine, _ = make_random_engines(0)
        config = load_config("configs/experiment/smoke.yaml")["agent"]
        agent = CRAFTAgent.create(29, 8, config, rngs=engine.jax, goal_dim=2)
        rep, actor = agent.representation, agent.actor
        s = jax.random.normal(jax.random.key(0), (512, 29))
        g = jax.random.normal(jax.random.key(1), (512, 2))
        key = jax.random.key(2)
        clean = act(rep, actor, s, g, ())
        none = behavior_chunk(rep, actor, s, g, (), key, "none", 0.4)
        np.testing.assert_array_equal(none, clean)
        noisy = behavior_chunk(rep, actor, s, g, (), key, "action", 0.4)
        self.assertLessEqual(float(jnp.abs(noisy).max()), 1.0)
        inner = jnp.abs(clean) < 0.2  # clipping inactive away from the bounds
        self.assertAlmostEqual(float((noisy - clean)[inner].std()), 0.4, delta=0.03)
        latent = behavior_chunk(rep, actor, s, g, (), key, "latent", 0.4)
        self.assertLessEqual(float(jnp.abs(latent).max()), 1.0)
        z = normalize_latent(actor(s, g) + 0.4 * jax.random.normal(key, (512, 5, 4)))
        np.testing.assert_allclose(latent, rep.decode(s, z), atol=1e-6)


class AgentDimensionTests(unittest.TestCase):
    def test_goal_dimension_keeps_offline_initialization_and_shapes(self):
        config = load_config("configs/experiment/smoke.yaml")["agent"]

        def agent(**kwargs):
            engine, _ = make_random_engines(4)
            return CRAFTAgent.create(6, 2, config, rngs=engine.jax, **kwargs)

        default, explicit = agent(), agent(goal_dim=6)
        for x, y in zip(
            jax.tree.leaves(pure_state(default)), jax.tree.leaves(pure_state(explicit))
        ):
            np.testing.assert_array_equal(x, y)
        small = agent(goal_dim=2)
        self.assertEqual(small.representation.goal_encoder.layers[0].kernel.shape[0], 2)
        self.assertEqual(small.actor.network.layers[0].kernel.shape[0], 8)
        s, g = jnp.ones((3, 6)), jnp.ones((3, 2))
        self.assertEqual(
            act(small.representation, small.actor, s, g, ()).shape, (3, 5, 2)
        )
        self.assertEqual(small.representation.goal(g).shape, (3, 8))


class OnlineTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env, cls.spec = make_env("ant", "spring")

    def trainer(self, config):
        engine, _ = make_random_engines(config["seed"])
        agent = CRAFTAgent.create(
            self.spec.state_dim,
            self.spec.action_dim,
            config["agent"],
            rngs=engine.jax,
            batch_size=config["replay"]["batch_size"],
            goal_dim=self.spec.goal_dim,
        )
        replay = ChunkReplay(
            capacity=config["replay"]["capacity"],
            num_envs=config["env"]["num_envs"],
            validation_envs=config["env"]["validation_envs"],
            chunk_length=config["agent"]["chunk_length"],
            discount=config["replay"]["discount"],
            state_dim=self.spec.state_dim,
            goal_indices=self.spec.goal_indices,
        )
        keys = {name: engine.jax_stream(name) for name in CRAFTRun.streams}
        return OnlineTrainer(agent, self.env, self.spec, replay, config, keys=keys)

    def test_iteration_updates_each_owner_and_prefill_updates_none(self):
        with tempfile.TemporaryDirectory() as directory:
            config = smoke_config(directory)
        trainer = self.trainer(config)
        agent = trainer.agent
        schedule = online_schedule(config)
        before = pure_state(agent)
        seen = []
        trainer.run(
            max_env_steps=schedule["prefill_iterations"]
            * schedule["steps_per_iteration"],
            on_iteration=lambda steps, metrics: seen.append(metrics),
        )
        after_prefill = pure_state(agent)
        for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after_prefill)):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(int(trainer.state.replay.size), 40)
        trainer.run(
            max_env_steps=1, on_iteration=lambda steps, metrics: seen.append(metrics)
        )
        after = pure_state(agent)
        self.assertEqual(int(agent.step[...]), config["train"]["updates_per_rollout"])
        changed = {
            jax.tree_util.keystr(path)
            for (path, x), (_, y) in zip(
                jax.tree.flatten_with_path(after_prefill)[0],
                jax.tree.flatten_with_path(after)[0],
            )
            if not np.array_equal(x, y)
        }
        for name in (
            "backbone",
            "latent_projection",
            "state_encoder",
            "head",
            "goal_encoder",
            "decoder",
            "log_scale",
            "bias",
        ):
            self.assertTrue(
                any(f"['representation']['{name}']" in c for c in changed), name
            )
        self.assertTrue(any(c.startswith("['actor']") for c in changed))
        self.assertTrue(any("actor_optimizer" in c for c in changed))
        self.assertTrue(any("representation_optimizer" in c for c in changed))
        metrics = seen[-1]
        for name in (
            "critic/loss_train",
            "decoder/rec_train",
            "actor/q_loss_train",
            "actor/bc_train",
        ):
            self.assertTrue(np.isfinite(float(metrics[name])), name)

    def test_nonfinite_iteration_is_rejected_without_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            config = smoke_config(directory, "train.total_env_steps=200")
        trainer = self.trainer(config)
        trainer.run(max_env_steps=160)
        agent_before = pure_state(trainer.agent)
        state_before = trainer.state
        trainer.agent.representation.log_scale[...] = jnp.nan
        poisoned = pure_state(trainer.agent)
        with self.assertRaises(FloatingPointError):
            trainer.run()
        self.assertIs(trainer.state, state_before)
        for x, y in zip(
            jax.tree.leaves(poisoned), jax.tree.leaves(pure_state(trainer.agent))
        ):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(int(trainer.agent.step[...]), int(agent_before["step"]))


class OnlineLifecycleTests(unittest.TestCase):
    def test_resume_is_deterministic_and_sessions_are_isolated(self):
        with tempfile.TemporaryDirectory() as directory:
            full = run_online(smoke_config(directory))
            config = smoke_config(directory)
            partial = run_online(config, max_env_steps=200)
            self.assertEqual(
                json.loads((partial / "status.json").read_text())["status"], "stopped"
            )
            original = {p: p.read_bytes() for p in partial.rglob("*") if p.is_file()}
            saved = OmegaConfLike.load(partial / "config.yaml")
            resumed = run_online(saved, checkpoint=str(partial / "checkpoint.msgpack"))
            self.assertEqual(resumed.parent, partial / "sessions")
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content, path)
            a = read_checkpoint(full / "checkpoint.msgpack")
            b = read_checkpoint(resumed / "checkpoint.msgpack")
            for part in ("agent", "trainer"):
                left, right = jax.tree.leaves(a[part]), jax.tree.leaves(b[part])
                self.assertEqual(len(left), len(right))
                for x, y in zip(left, right):
                    np.testing.assert_array_equal(x, y)
            run_a, run_b = json.loads(a["run_state"]), json.loads(b["run_state"])
            self.assertEqual(
                [run_a[k] for k in ("iteration", "env_steps", "updates")],
                [run_b[k] for k in ("iteration", "env_steps", "updates")],
            )

            # Same training metrics at every logged step (eval timing differs).
            def train_metrics(path):
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                return {
                    r["step"]: r.get("critic/loss_train")
                    for r in rows
                    if r["step"] > 200
                }

            self.assertEqual(
                train_metrics(full / "metrics.jsonl"),
                train_metrics(resumed / "metrics.jsonl"),
            )
            evaluation = run_online(
                {
                    **OmegaConfLike.load(full / "config.yaml"),
                    "evaluation": {"num_envs": 3, "execution_length": 5},
                },
                checkpoint=str(full / "checkpoint.msgpack"),
                evaluate=True,
            )
            self.assertNotIn(full, evaluation.parents)
            rows = (evaluation / "metrics.jsonl").read_text().splitlines()
            self.assertIn("evaluation/success", json.loads(rows[0]))

    def test_resume_rejects_changes_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            run = run_online(smoke_config(directory), max_env_steps=40)
            saved = OmegaConfLike.load(run / "config.yaml")
            before = sorted(Path(directory).rglob("*"))
            changed = {**saved, "replay": {**saved["replay"], "discount": 0.9}}
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_online(changed, checkpoint=str(run / "checkpoint.msgpack"))
            with self.assertRaisesRegex(ValueError, "not an online|Not an online"):
                offline = Path(directory) / "offline.msgpack"
                payload = read_checkpoint(run / "checkpoint.msgpack")
                state = json.loads(payload["run_state"])
                state["kind"] = "offline"
                from craft.utils.checkpoint import save_checkpoint

                engine, _ = make_random_engines(0)
                agent = CRAFTAgent.create(
                    29, 8, saved["agent"], rngs=engine.jax, batch_size=8, goal_dim=2
                )
                save_checkpoint(offline, agent=agent, run_state=state)
                before.append(offline)
                run_online(saved, checkpoint=str(offline))
            self.assertEqual(sorted(Path(directory).rglob("*")), sorted(before))

    def test_shipped_online_configs_and_validation(self):
        paths = sorted(Path("configs/online").glob("*.yaml"))
        self.assertEqual(
            [p.stem for p in paths], ["ant", "ant_crl", "smoke", "smoke_crl"]
        )
        ant = load_online_config("configs/online/ant.yaml")
        self.assertEqual(ant["agent"]["bc_weight"], 0.1)
        schedule = online_schedule(ant)
        self.assertEqual(schedule["steps_per_iteration"], 512 * 62)
        self.assertEqual(schedule["prefill_iterations"], 17)  # ceil(1000 / 62)
        # JaxGCRL ratio: num_envs * (episode_length - 1) / batch_size updates per rollout.
        self.assertEqual(ant["train"]["updates_per_rollout"], 512 * 999 // 256)
        bad = [
            "collection.execution_length=6",
            "env.validation_envs=4",
            "replay.capacity=5",
            "collection.exploration=latent agent.actor_output=action",
            "replay.discount=1.0",
            "env.name=humanoid",
            "train.total_env_steps=100",
            "collection.exploration_std=-1",
            "env.unknown=1",
            "crl.h_dim=4",
            "method=sac",
        ]
        for override in bad:
            with (
                tempfile.TemporaryDirectory() as directory,
                self.assertRaises((ValueError, OmegaConfBaseException), msg=override),
            ):
                smoke_config(directory, *override.split())

    def test_crl_and_craft_ant_configs_share_the_protocol(self):
        craft = load_online_config("configs/online/ant.yaml")
        crl = load_online_config("configs/online/ant_crl.yaml")
        self.assertEqual((crl["mode"], crl["method"]), ("online", "crl"))
        self.assertEqual(online_schedule(craft), online_schedule(crl))
        self.assertEqual(
            {k: v for k, v in craft["env"].items() if k != "validation_envs"},
            crl["env"],
        )
        for section in ("replay", "logging"):
            self.assertEqual(craft[section], crl[section], section)
        self.assertEqual(
            craft["collection"]["unroll_length"], crl["collection"]["unroll_length"]
        )
        self.assertEqual(
            {k: v for k, v in craft["train"].items() if k != "updates_per_rollout"},
            crl["train"],
        )
        self.assertEqual(craft["evaluation"]["num_envs"], crl["evaluation"]["num_envs"])
        self.assertEqual(craft["seed"], crl["seed"])

    def test_mode_selects_the_runner_and_offline_is_unchanged(self):
        for path in Path("configs").rglob("*.yaml"):
            config = load_experiment(path)
            self.assertEqual(
                config["mode"], "online" if "online" in path.parts else "offline"
            )
        self.assertEqual(load_experiment(SMOKE_CRL)["method"], "crl")
        offline = load_config("configs/experiment/smoke.yaml")
        # A run saved before `mode` existed still resumes offline.
        legacy = {k: v for k, v in offline.items() if k != "mode"}
        self.assertEqual(upgrade_saved_config(legacy)["mode"], "offline")
        for path, override in (
            ("configs/experiment/smoke.yaml", "mode=online"),
            ("configs/experiment/smoke.yaml", "mode=sideways"),
            (SMOKE_CRL, "agent.bc_weight=0"),
            (SMOKE_CRL, "replay.batch_size=7"),  # 4 * 40 % 7 != 0
            (SMOKE_CRL, "replay.prefill_steps=20"),  # no 41-step window
            (SMOKE_CRL, "crl.energy_fn=cos"),
            (SMOKE_CRL, "crl.contrastive_loss_fn=nce"),
        ):
            with self.assertRaises((ValueError, OmegaConfBaseException), msg=override):
                load_experiment(path, [override])


class BCWeightTests(unittest.TestCase):
    """bc_weight = 0 removes only the actor's BC term."""

    def agent(self, bc_weight):
        config = load_online_config(SMOKE)["agent"]
        engine, _ = make_random_engines(0)
        return CRAFTAgent.create(
            29,
            8,
            {**config, "bc_weight": bc_weight},
            rngs=engine.jax,
            batch_size=8,
            goal_dim=2,
        )

    def batch(self, seed):
        rng = np.random.default_rng(seed)
        return {
            "observations": jnp.asarray(rng.normal(size=(8, 29)), jnp.float32),
            "action_chunks": jnp.asarray(rng.uniform(-1, 1, (8, 5, 8)), jnp.float32),
            "value_goals": jnp.asarray(rng.normal(size=(8, 2)), jnp.float32),
            "actor_goals": jnp.asarray(rng.normal(size=(8, 2)), jnp.float32),
        }

    def test_representation_training_is_independent_of_bc_weight(self):
        free, regularized = self.agent(0.0), self.agent(1.0)
        assert_trees_equal(self, pure_state(free), pure_state(regularized))
        for step in range(3):
            m0 = free.update(self.batch(step))
            m1 = regularized.update(self.batch(step))
            for name in ("critic/loss_train", "decoder/rec_train"):
                self.assertEqual(float(m0[name]), float(m1[name]), name)
            self.assertTrue(np.isfinite(float(m0["actor/bc_train"])))
        for part in ("representation", "representation_optimizer"):
            assert_trees_equal(
                self, pure_state(free)[part], pure_state(regularized)[part]
            )
        self.assertFalse(
            all(
                np.array_equal(x, y)
                for x, y in zip(
                    jax.tree.leaves(pure_state(free)["actor"]),
                    jax.tree.leaves(pure_state(regularized)["actor"]),
                )
            )
        )

    def test_zero_weight_actor_gradient_is_the_q_term_and_reconstruction_remains(self):
        agent, batch = self.agent(0.0), self.batch(0)
        s, a = batch["observations"], batch["action_chunks"]
        rep = agent.representation
        z = jax.lax.stop_gradient(rep.latent(s, a))

        def term(name):
            return lambda m: agent.actor_terms(m, rep, s, batch["actor_goals"], z, a)[
                1
            ][name]

        total = nnx.grad(lambda m: agent.actor_objective(m, batch, z)[0])(agent.actor)
        assert_trees_equal(self, total, nnx.grad(term("q_loss"))(agent.actor))
        self.assertGreater(float(optax_norm(nnx.grad(term("bc"))(agent.actor))), 0)
        # Representation objective: CRL and reconstruction both still act.
        grads = nnx.grad(
            lambda m: agent.representation_objective(m, batch, jax.random.key(2))[0]
        )(rep)
        self.assertGreater(float(optax_norm(grads["decoder"])), 0)
        self.assertGreater(float(optax_norm(grads["goal_encoder"])), 0)
        metrics = agent.validation_metrics(batch, jax.random.key(1), {})
        self.assertNotIn("balance/q_to_bc_val", metrics)
        self.assertIn("balance/crl_to_rec_val", metrics)
        self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))
        self.assertIn(
            "balance/q_to_bc_val",
            self.agent(1.0).validation_metrics(batch, jax.random.key(1), {}),
        )


# docs/online.md direct-action actor ablation; with "agent.actor_output=latent"
# appended it is the latent-actor reference run (ant-craft-h1-bc0).
DIRECT_ACTION = [
    "agent.chunk_length=1",
    "agent.bc_weight=0",
    "agent.actor_output=action",
    "agent.guidance=reencoded",
    "collection.execution_length=1",
    "evaluation.execution_length=1",
]


class DirectActionActorTests(unittest.TestCase):
    """Actor(s, g) -> A -> action encoder -> critic, at ant dimensions with H = 1."""

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            cls.config = smoke_config(directory, *DIRECT_ACTION)["agent"]
        engine, _ = make_random_engines(0)
        cls.base = CRAFTAgent.create(
            29, 8, cls.config, rngs=engine.jax, batch_size=8, goal_dim=2
        )
        rng = np.random.default_rng(0)
        cls.b = {
            "observations": jnp.asarray(rng.normal(size=(8, 29)), jnp.float32),
            "action_chunks": jnp.asarray(rng.uniform(-1, 1, (8, 1, 8)), jnp.float32),
            "value_goals": jnp.asarray(rng.normal(size=(8, 2)), jnp.float32),
            "actor_goals": jnp.asarray(rng.normal(size=(8, 2)), jnp.float32),
        }

    def test_ant_run_differs_from_the_latent_reference_only_in_actor_output(self):
        action = load_online_config("configs/online/ant.yaml", DIRECT_ACTION)
        latent = load_online_config(
            "configs/online/ant.yaml", [*DIRECT_ACTION, "agent.actor_output=latent"]
        )
        self.assertEqual(
            {k: v for k, v in action["agent"].items() if k != "actor_output"},
            {k: v for k, v in latent["agent"].items() if k != "actor_output"},
        )
        self.assertEqual(
            {k: v for k, v in action.items() if k != "agent"},
            {k: v for k, v in latent.items() if k != "agent"},
        )
        agent = action["agent"]
        self.assertEqual(
            (agent["contrastive_loss_fn"], agent["logsumexp_penalty_coeff"]),
            ("binary_nce", 0.0),
        )
        self.assertEqual((agent["similarity"], agent["bc_weight"]), ("cosine", 0.0))
        self.assertEqual(action["collection"]["exploration"], "action")
        self.assertEqual(action["train"]["total_env_steps"], 10_000_000)

    def test_actor_gradient_is_the_critic_gradient_through_the_encoder(self):
        agent = nnx.clone(self.base)
        rep, actor = agent.representation, agent.actor
        s, a, g = (self.b[k] for k in ("observations", "action_chunks", "actor_goals"))
        chunk = actor(s, g)
        self.assertEqual(chunk.shape, (8, 1, 8))
        self.assertTrue(bool(jnp.all(jnp.abs(chunk) < 1)))

        def q_of_actions(actions):
            score = rep.score(s, rep.latent(s, actions), g)
            return -score.mean() / jax.lax.stop_gradient(jnp.abs(score).mean() + 1e-6)

        # dQ/dA through the action encoder, pulled back through the actor
        # alone, is the whole actor gradient (bc_weight = 0; no decoder).
        d_actions = jax.grad(q_of_actions)(chunk)
        self.assertGreater(float(jnp.linalg.norm(d_actions)), 0)
        expected = nnx.grad(lambda m: jnp.sum(m(s, g) * d_actions))(actor)
        z = jax.lax.stop_gradient(rep.latent(s, a))
        total = nnx.grad(lambda m: agent.actor_objective(m, self.b, z)[0])(actor)
        for x, y in zip(jax.tree.leaves(total), jax.tree.leaves(expected)):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)
        self.assertGreater(float(optax_norm(total)), 0)
        # The critic path holds the encoder and critic, never the decoder.
        q_rep = nnx.grad(
            lambda m: agent.actor_terms(actor, m, s, g, z, a)[1]["q_loss"]
        )(rep)
        self.assertEqual(float(optax_norm(q_rep["decoder"])), 0)
        for part in ("backbone", "latent_projection", "head", "goal_encoder"):
            self.assertGreater(float(optax_norm(q_rep[part])), 0, part)

    def test_joint_update_is_independent_owner_updates(self):
        """Joint = representation-only update + actor-only update (pre-update weights)."""
        before = pure_state(self.base)
        after = {}
        for stage in ("joint", "representation", "actor"):
            agent = nnx.clone(self.base)
            self.assertTrue(bool(agent.update(self.b, stage=stage)["numerics/finite"]))
            after[stage] = pure_state(agent)
        owners = {
            "representation": ("representation", "representation_optimizer", "rngs"),
            "actor": ("actor", "actor_optimizer"),
        }
        for stage, keys in owners.items():
            for key in keys:
                for x, y in zip(
                    jax.tree.leaves(after["joint"][key]),
                    jax.tree.leaves(after[stage][key]),
                ):
                    np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7, err_msg=key)
        # The actor-only update leaves every representation parameter as it was.
        for key in owners["representation"]:
            assert_trees_equal(self, before[key], after["actor"][key])
        joint = after["joint"]
        self.assertFalse(trees_equal(before["actor"], joint["actor"]))
        # Reconstruction still trains the decoder, unused at inference.
        for part in ("backbone", "head", "decoder"):
            self.assertFalse(
                trees_equal(
                    before["representation"][part], joint["representation"][part]
                ),
                part,
            )


# docs/online.md "No action representation": the direct-action run
# (ant-craft-h1-action-bc0) without the action encoder, decoder,
# reconstruction and latent noise.
NO_ACTION_REPRESENTATION = [
    *DIRECT_ACTION,
    "agent.action_representation=none",
    "agent.reconstruction_weight=0",
    "agent.latent_noise=0",
]


class NoActionRepresentationTests(unittest.TestCase):
    """Actor(s, g) -> A -> encoder([s; A]) -> critic, at ant dimensions with H = 1."""

    @classmethod
    def setUpClass(cls):
        cls.run_config = load_online_config(
            "configs/online/ant.yaml", NO_ACTION_REPRESENTATION
        )
        cls.base = cls.agent()
        rng = np.random.default_rng(0)
        cls.b = {
            "observations": jnp.asarray(rng.normal(size=(8, 29)), jnp.float32),
            "action_chunks": jnp.asarray(rng.uniform(-1, 1, (8, 1, 8)), jnp.float32),
            "value_goals": jnp.asarray(rng.normal(size=(8, 2)), jnp.float32),
            "actor_goals": jnp.asarray(rng.normal(size=(8, 2)), jnp.float32),
        }

    @classmethod
    def agent(cls, *overrides):
        config = load_online_config(
            "configs/online/ant.yaml", [*NO_ACTION_REPRESENTATION, *overrides]
        )["agent"]
        engine, _ = make_random_engines(0)
        return CRAFTAgent.create(
            29, 8, config, rngs=engine.jax, batch_size=8, goal_dim=2
        )

    def test_config_removes_only_the_action_representation(self):
        reference = load_online_config("configs/online/ant.yaml", DIRECT_ACTION)
        config = self.run_config
        removed = {
            "action_representation": ("latent", "none"),
            "reconstruction_weight": (1.0, 0.0),
            "latent_noise": (0.2, 0.0),
        }
        for key, values in removed.items():
            self.assertEqual((reference["agent"][key], config["agent"][key]), values)
        self.assertEqual(
            {k: v for k, v in config["agent"].items() if k not in removed},
            {k: v for k, v in reference["agent"].items() if k not in removed},
        )
        self.assertEqual(
            {k: v for k, v in config.items() if k != "agent"},
            {k: v for k, v in reference.items() if k != "agent"},
        )
        agent = config["agent"]
        self.assertEqual(
            [agent[k] for k in ("similarity", "contrastive_loss_fn", "max_scale")],
            ["cosine", "binary_nce", 30.0],
        )
        self.assertEqual(
            [agent[k] for k in ("chunk_length", "bc_weight", "actor_output")],
            [1, 0.0, "action"],
        )
        self.assertEqual(agent["logsumexp_penalty_coeff"], 0.0)
        self.assertEqual(
            [agent[k] for k in ("learning_rate", "actor_learning_rate")], [3e-4, 3e-4]
        )
        self.assertEqual(
            [agent[k] for k in ("weight_decay", "actor_weight_decay")], [0.01, 0.0]
        )
        self.assertEqual(agent["max_grad_norm"], 10.0)
        collection = config["collection"]
        self.assertEqual(
            [collection[k] for k in ("exploration", "exploration_std")],
            ["action", 0.4],
        )
        self.assertEqual(
            (collection["execution_length"], config["evaluation"]["execution_length"]),
            (1, 1),
        )
        self.assertEqual(
            (config["seed"], config["train"]["total_env_steps"]), (0, 10**7)
        )
        schedule = online_schedule(config)
        self.assertEqual(
            schedule["iterations"] * schedule["steps_per_iteration"], 10_031_104
        )

    def test_validation_rejects_settings_of_removed_parts(self):
        for override in (
            "agent.actor_output=latent",
            "agent.reconstruction_weight=1",
            "agent.latent_noise=0.2",
            "agent.actor_inputs=[state_embedding]",
            "agent.action_representation=raw",
            "agent.state_action_encoder_width=0",
            "agent.state_action_encoder_depth=1.5",
        ):
            with self.assertRaises((ValueError, OmegaConfBaseException), msg=override):
                load_online_config(
                    "configs/online/ant.yaml", [*NO_ACTION_REPRESENTATION, override]
                )
        load_online_config(
            "configs/online/ant.yaml",
            [*NO_ACTION_REPRESENTATION, "agent.actor_inputs=[goal_embedding]"],
        )
        with self.assertRaisesRegex(ValueError, "online-only"):
            load_config(
                "configs/experiment/smoke.yaml",
                [
                    "agent.action_representation=none",
                    "agent.actor_output=action",
                    "agent.reconstruction_weight=0",
                    "agent.latent_noise=0",
                ],
            )
        # Runs saved before the option existed resume as the latent model.
        default = load_online_config("configs/online/ant.yaml")
        legacy = {**default, "agent": dict(default["agent"])}
        for key in (
            "action_representation",
            "state_action_encoder_width",
            "state_action_encoder_depth",
        ):
            del legacy["agent"][key]
        self.assertEqual(upgrade_saved_online_config(legacy), default)

    def test_modules_are_the_raw_pair_encoder_goal_encoder_and_actor(self):
        state = pure_state(self.base)
        rep = state["representation"]
        self.assertEqual(
            set(rep), {"state_action_encoder", "goal_encoder", "log_scale", "bias"}
        )
        layers = rep["state_action_encoder"]["layers"]
        # [s (29); a (8)] -> 2 x 128 (goal-encoder sizes) -> embedding 128.
        self.assertEqual(
            [layers[i]["kernel"].shape for i in range(3)],
            [(37, 128), (128, 128), (128, 128)],
        )
        self.assertEqual(
            state["actor"]["network"]["layers"][3]["kernel"].shape, (256, 8)
        )
        self.assertEqual(self.base.actor.output_space, "action")

    def test_critic_is_cosine_binary_nce_on_the_raw_pair(self):
        agent = nnx.clone(self.base)
        rep = agent.representation
        s, a, g = (self.b[k] for k in ("observations", "action_chunks", "value_goals"))
        phi = unit(rep.state_action_encoder(jnp.concatenate([s, a[:, 0]], -1)))
        psi = unit(rep.goal_encoder(g))
        # Initial temperature 10 and bias -log(B - 1), as in CRAFT.
        logits = 10.0 * phi @ psi.T - np.log(7.0)
        np.testing.assert_allclose(
            rep.logits(rep.phi(s, a), rep.goal(g), pairwise=True),
            logits,
            rtol=1e-5,
            atol=1e-5,
        )
        positive = jnp.eye(8, dtype=bool)
        binary_nce = (
            -jnp.where(
                positive, jax.nn.log_sigmoid(logits), jax.nn.log_sigmoid(-logits)
            )
            .sum(1)
            .mean()
        )
        loss, (metrics, z) = agent.representation_objective(rep, self.b, None)
        np.testing.assert_allclose(loss, binary_nce, rtol=1e-5)
        np.testing.assert_array_equal(z, a)
        self.assertEqual(
            set(metrics),
            {
                "critic/loss_train",
                "critic/contrastive_train",
                "critic/logsumexp_penalty_train",
                "critic/scale_train",
            },
        )
        np.testing.assert_allclose(
            rep.score(s, a, g), jnp.diag(logits) + np.log(7.0), rtol=1e-5, atol=1e-5
        )

    def test_actor_gradient_is_the_critic_gradient_on_the_raw_action(self):
        agent = nnx.clone(self.base)
        rep, actor = agent.representation, agent.actor
        s, a, g = (self.b[k] for k in ("observations", "action_chunks", "actor_goals"))
        chunk = actor(s, g)

        def q_of_actions(actions):
            score = rep.score(s, actions, g)
            return -score.mean() / jax.lax.stop_gradient(jnp.abs(score).mean() + 1e-6)

        d_actions = jax.grad(q_of_actions)(chunk)
        self.assertGreater(float(jnp.linalg.norm(d_actions)), 0)
        expected = nnx.grad(lambda m: jnp.sum(m(s, g) * d_actions))(actor)
        total = nnx.grad(lambda m: agent.actor_objective(m, self.b, a)[0])(actor)
        for x, y in zip(jax.tree.leaves(total), jax.tree.leaves(expected)):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)
        q_rep = nnx.grad(
            lambda m: agent.actor_terms(actor, m, s, g, a, a)[1]["q_loss"]
        )(rep)
        for part in ("state_action_encoder", "goal_encoder"):
            self.assertGreater(float(optax_norm(q_rep[part])), 0, part)

    def test_owners_update_independently_without_update_noise(self):
        before = pure_state(self.base)
        after = {}
        for stage in ("joint", "representation", "actor"):
            agent = nnx.clone(self.base)
            self.assertTrue(bool(agent.update(self.b, stage=stage)["numerics/finite"]))
            after[stage] = pure_state(agent)
            # No latent noise: the update stream is never drawn.
            assert_trees_equal(self, before["rngs"], after[stage]["rngs"])
        owners = {
            "representation": ("representation", "representation_optimizer"),
            "actor": ("actor", "actor_optimizer"),
        }
        for stage, keys in owners.items():
            for key in keys:
                for x, y in zip(
                    jax.tree.leaves(after["joint"][key]),
                    jax.tree.leaves(after[stage][key]),
                ):
                    np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7, err_msg=key)
        for key in owners["representation"]:
            assert_trees_equal(self, before[key], after["actor"][key])
        for key in owners["actor"]:
            assert_trees_equal(self, before[key], after["representation"][key])
        joint = after["joint"]
        self.assertFalse(trees_equal(before["actor"], joint["actor"]))
        for part in ("state_action_encoder", "goal_encoder", "log_scale", "bias"):
            self.assertFalse(
                trees_equal(
                    before["representation"][part], joint["representation"][part]
                ),
                part,
            )

    def test_inference_is_the_actor_action_and_exploration_adds_clipped_noise(self):
        rep, actor = self.base.representation, self.base.actor
        s, g = self.b["observations"], self.b["actor_goals"]
        np.testing.assert_array_equal(act(rep, actor, s, g, ()), actor(s, g))
        key = jax.random.key(3)
        noisy = behavior_chunk(rep, actor, s, g, (), key, "action", 0.4)
        expected = jnp.clip(
            actor(s, g) + 0.4 * jax.random.normal(key, (8, 1, 8)), -1.0, 1.0
        )
        np.testing.assert_allclose(noisy, expected, rtol=1e-6, atol=1e-7)

    def test_validation_metrics_are_finite_and_latent_free(self):
        horizons = {5: self.b}
        for agent in (
            self.base,
            self.agent(
                "agent.contrastive_loss_fn=bwd_infonce",
                "agent.logsumexp_penalty_coeff=0.1",
                "agent.bc_weight=1",
                "agent.actor_inputs=[goal_embedding]",
            ),
        ):
            metrics = agent.validation_metrics(self.b, jax.random.key(1), horizons)
            for name, value in metrics.items():
                self.assertTrue(np.isfinite(value), name)
            for prefix in ("decoder/", "latent/", "balance/crl_to_rec"):
                self.assertFalse(any(k.startswith(prefix) for k in metrics), prefix)
            for name in (
                "critic/loss_val",
                "critic/action_effect_val",
                "critic/auc_5_val",
                "actor/score_gain_val",
                "actor/action_mse_rel_val",
            ):
                self.assertIn(name, metrics)
        self.assertGreater(metrics["balance/grad_norm_logsumexp_penalty_val"], 0)
        self.assertGreater(metrics["balance/q_to_bc_val"], 0)

    def test_real_ant_run_resumes_bit_identically_and_rejects_other_models(self):
        overrides = [
            "agent.chunk_length=1",
            "agent.actor_output=action",
            "agent.action_representation=none",
            "agent.reconstruction_weight=0",
            "agent.latent_noise=0",
            "collection.execution_length=1",
            "evaluation.execution_length=1",
        ]
        with tempfile.TemporaryDirectory() as directory:
            full = run_online(smoke_config(directory, *overrides))
            partial = run_online(smoke_config(directory, *overrides), max_env_steps=200)
            saved = OmegaConfLike.load(partial / "config.yaml")
            resumed = run_online(saved, checkpoint=str(partial / "checkpoint.msgpack"))
            a = read_checkpoint(full / "checkpoint.msgpack")
            b = read_checkpoint(resumed / "checkpoint.msgpack")
            for part in ("agent", "trainer"):
                assert_trees_equal(self, a[part], b[part])
            rows = [
                json.loads(line)
                for line in (full / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertTrue(np.isfinite(rows[-1]["critic/loss_train"]))
            self.assertIn("evaluation/success", rows[-1])
            self.assertNotIn("decoder/rec_train", rows[-1])
            # The same run with the learned action representation restored.
            latent = {
                **saved,
                "agent": {
                    **saved["agent"],
                    "action_representation": "latent",
                    "reconstruction_weight": 1.0,
                    "latent_noise": 0.2,
                },
            }
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_online(latent, checkpoint=str(full / "checkpoint.msgpack"))


def trees_equal(a, b):
    return all(
        np.array_equal(x, y) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b))
    )


def optax_norm(tree):
    import optax

    return optax.tree.norm(tree)


class CRLBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env, cls.spec = make_env("ant", "spring")

    def test_vendored_files_match_upstream_except_listed_import_patches(self):
        import hashlib

        import craft.vendor.jaxgcrl as vendor

        root = Path(vendor.__file__).parent
        for path, digest in vendor.UPSTREAM_SHA256.items():
            text = (root / path).read_bytes().decode()
            for upstream, patched in vendor.PATCHES.get(path, ()):
                self.assertEqual(text.count(patched), 1, (path, patched))
                text = text.replace(patched, upstream)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), digest, path)

    @staticmethod
    def tiny_overrides():
        return [
            "env.episode_length=9",
            "replay.capacity=20",
            "replay.prefill_steps=9",
            "replay.batch_size=16",
            "collection.unroll_length=4",
            "train.total_env_steps=84",
        ]

    def tiny_config(self):
        return load_online_config(SMOKE_CRL, self.tiny_overrides())

    def test_trainer_steps_reproduce_upstream_train_fn(self):
        """Same keys as upstream CRL.train_fn: identical parameters after its
        prefill and one 3-step epoch (with buffer roll-over)."""
        from types import SimpleNamespace

        from craft.baselines.crl import CRLNetworks, CRLTrainer
        from craft.vendor.jaxgcrl.agents.crl.crl import CRL

        config = self.tiny_config()
        networks = CRLNetworks(config, self.spec)
        upstream_crl = networks.crl
        self.assertIsInstance(upstream_crl, CRL)
        with tempfile.TemporaryDirectory() as directory:
            run = SimpleNamespace(
                num_envs=4,
                episode_length=9,
                action_repeat=1,
                total_env_steps=84,
                num_evals=1,
                seed=0,
                num_eval_envs=2,
                visualization_interval=1,
                checkpoint_logdir=directory,
            )
            _, upstream, _ = upstream_crl.train_fn(
                config=run,
                train_env=self.env,
                eval_env=self.env,
                progress_fn=lambda *args, **kwargs: None,
            )
        trainer = CRLTrainer(
            networks,
            self.env,
            config,
            keys={
                name: jax.random.PRNGKey(7)
                for name in ("environment", "parameters", "replay", "collection")
            },
        )
        # upstream train_fn key schedule
        key = jax.random.PRNGKey(0)
        key, buffer_key, _, env_key, actor_key, sa_key, g_key = jax.random.split(key, 7)
        training = networks.init(actor_key, sa_key, g_key)
        env_state = jax.jit(trainer.env.reset)(jax.random.split(env_key, 4))
        buffer = trainer.replay_buffer.init(buffer_key)
        prefill, train = jax.jit(trainer.prefill_step), jax.jit(trainer.training_step)
        key, k = jax.random.split(key)
        for _ in range(3):  # ceil(min_replay_size / unroll_length)
            use, k = jax.random.split(k)
            (training, env_state, buffer), _ = prefill(training, env_state, buffer, use)
        key, k = jax.random.split(key)
        for _ in range(3):  # (84 - 36) // 16 training steps in the one epoch
            k, use = jax.random.split(k)
            (training, env_state, buffer), _, _ = train(
                training, env_state, buffer, use
            )
        self.assertGreater(int(buffer.insert_position), 0)
        self.assertEqual(float(training.gradient_steps), 3 * 4 * 8 // 16)
        mine = (
            training.alpha_state.params,
            training.actor_state.params,
            training.critic_state.params,
        )
        assert_trees_equal(self, upstream, mine)
        initial = networks.init(actor_key, sa_key, g_key).actor_state.params
        self.assertFalse(
            all(
                np.array_equal(x, y)
                for x, y in zip(jax.tree.leaves(initial), jax.tree.leaves(mine[1]))
            )
        )

    def test_evaluator_matches_upstream_actor_evaluator(self):
        import flax.linen as nn
        from brax import envs

        from craft.baselines.crl import CRLNetworks, CRLPlan
        from craft.evaluators.online import OnlineEvaluator, _unroll
        from craft.vendor.jaxgcrl.envs.wrappers import TrajectoryIdWrapper
        from craft.vendor.jaxgcrl.utils.evaluator import ActorEvaluator

        config = self.tiny_config()
        networks = CRLNetworks(config, self.spec)
        training = networks.init_from_key(jax.random.PRNGKey(3))
        actor = networks.actor

        def deterministic_actor_step(training_state, env, env_state, extra_fields):
            # upstream crl.py train_fn closure
            means, _ = actor.apply(training_state.actor_state.params, env_state.obs)
            actions = nn.tanh(means)
            nstate = env.step(env_state, actions)
            return nstate, {x: nstate.info[x] for x in extra_fields}

        eval_env = envs.training.wrap(
            TrajectoryIdWrapper(self.env), episode_length=9, action_repeat=1
        )
        upstream = ActorEvaluator(
            deterministic_actor_step,
            eval_env,
            num_eval_envs=3,
            episode_length=9,
            key=jax.random.PRNGKey(5),
        )
        _, unroll_key = jax.random.split(jax.random.PRNGKey(5))
        theirs = upstream._generate_eval_unroll(training, unroll_key).info[
            "eval_metrics"
        ]
        evaluator = OnlineEvaluator(
            self.env, self.spec, num_envs=3, episode_length=9, execution_length=1
        )
        plan, params = CRLPlan.of(networks), training.actor_state.params
        ours = _unroll(evaluator, plan, params, unroll_key)
        for name in ("success", "success_easy", "dist", "reward"):
            np.testing.assert_array_equal(
                theirs.episode_metrics[name], ours["episode_metrics"][name], name
            )
        np.testing.assert_array_equal(theirs.episode_steps, ours["episode_steps"])
        metrics = evaluator(plan, params, unroll_key)
        self.assertEqual(
            metrics["evaluation/success"],
            float(np.mean(theirs.episode_metrics["success"] > 0)),
        )

    def test_window_chunks_are_executed_actions_of_one_trajectory(self):
        from craft.baselines.crl import valid_first, window_chunks

        # Window of 8 rows, trajectory boundary between rows 4 and 5.
        traj_id = jnp.array([3, 3, 3, 3, 3, 4, 4, 4], jnp.float32)
        actions = jnp.arange(8, dtype=jnp.float32)[:, None] * jnp.ones((1, 2))
        chunks, valid = window_chunks(actions, traj_id, 3)
        self.assertEqual(chunks.shape, (7, 6))
        np.testing.assert_array_equal(chunks[2], [2, 2, 3, 3, 4, 4])
        # t=3,4 cross the boundary; t=6 leaves the window.
        np.testing.assert_array_equal(valid, [1, 1, 1, 0, 0, 1, 0])
        single, all_valid = window_chunks(actions, traj_id, 1)
        np.testing.assert_array_equal(single, actions[:-1])
        self.assertTrue(bool(all_valid.all()))

        rows, count = valid_first(valid)
        self.assertEqual(int(count), 4)
        self.assertTrue(bool(valid[rows].all()))
        self.assertEqual(set(np.asarray(rows)), {0, 1, 2, 5})
        np.testing.assert_array_equal(rows[:4], [0, 1, 2, 5])
        identity, _ = valid_first(jnp.ones(5, bool))
        np.testing.assert_array_equal(identity, np.arange(5))

    def test_chunk_actor_and_critic_train_on_executed_chunks(self):
        from craft.baselines.crl import CRLNetworks, CRLPlan, CRLTrainer

        config = load_online_config(
            SMOKE_CRL, [*self.tiny_overrides(), "crl.chunk_length=3"]
        )
        networks = CRLNetworks(config, self.spec)
        a = self.spec.action_dim
        self.assertEqual(
            (networks.chunk_size, networks.target_entropy), (3 * a, -1.5 * a)
        )
        trainer = CRLTrainer(
            networks,
            self.env,
            config,
            keys={
                name: jax.random.PRNGKey(i)
                for i, name in enumerate(
                    ("environment", "parameters", "replay", "collection")
                )
            },
        )
        initial = trainer.state.training
        params = initial.actor_state.params["params"]
        self.assertEqual(params["Dense_2"]["kernel"].shape[-1], 3 * a)  # mean head
        sa = initial.critic_state.params["sa_encoder"]["params"]["Dense_0"]["kernel"]
        self.assertEqual(sa.shape[0], self.spec.state_dim + 3 * a)
        metrics = []
        trainer.run(on_iteration=lambda steps, m: metrics.append(m))
        final = metrics[-1]
        self.assertEqual(trainer.updates(), 3 * 4 * 8 // 16)  # upstream count
        self.assertTrue(0 < final["crl/chunk_valid_fraction_train"] < 1)
        for name in ("crl/critic_loss_train", "crl/actor_loss_train"):
            self.assertTrue(np.isfinite(final[name]), name)
        for before, after in (
            (initial.actor_state.params, trainer.state.training.actor_state.params),
            (initial.critic_state.params, trainer.state.training.critic_state.params),
        ):
            self.assertFalse(
                all(
                    np.array_equal(x, y)
                    for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after))
                )
            )
        # Evaluation plan: deterministic [E, H, A] chunk; its first action runs.
        plan = CRLPlan.of(networks)
        obs = jnp.ones((2, networks.obs_size))
        chunk = plan(trainer.state.training.actor_state.params, obs)
        means, _ = networks.actor.apply(trainer.state.training.actor_state.params, obs)
        self.assertEqual(chunk.shape, (2, 3, a))
        np.testing.assert_array_equal(chunk[:, 0], jnp.tanh(means[:, :a]))

    def test_chunk_config_validation_and_legacy_runs(self):
        from craft.config import upgrade_saved_online_config
        from craft.experiments_online import check_online_restore

        config = load_online_config(SMOKE_CRL)
        self.assertEqual(config["crl"]["chunk_length"], 1)
        for override in ("crl.chunk_length=0", "crl.chunk_length=41"):
            with self.assertRaises(ValueError, msg=override):
                load_online_config(SMOKE_CRL, [override])
        # A CRL run saved before crl.chunk_length existed was chunk length 1.
        legacy = {**config, "crl": dict(config["crl"])}
        del legacy["crl"]["chunk_length"]
        self.assertEqual(upgrade_saved_online_config(legacy), config)
        saved = {"kind": "online", "config": legacy, "iteration": 0, "env_steps": 0}
        check_online_restore(config, saved, evaluate=True)
        chunked = load_online_config(SMOKE_CRL, ["crl.chunk_length=5"])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_online_restore(chunked, saved, evaluate=True)

    def test_planned_chunk_ablation_runs_end_to_end(self):
        """The docs/online.md chunk and direct-action ablation runs at smoke scale."""
        with tempfile.TemporaryDirectory() as directory:
            for path, overrides, key in (
                (SMOKE, DIRECT_ACTION, "actor/q_loss_train"),
                (
                    SMOKE,
                    [
                        "agent.chunk_length=1",
                        "agent.bc_weight=0",
                        "collection.execution_length=1",
                        "evaluation.execution_length=1",
                    ],
                    "critic/loss_train",
                ),
                (SMOKE_CRL, ["crl.chunk_length=5"], "crl/critic_loss_train"),
            ):
                session = run_online(smoke_config(directory, *overrides, path=path))
                rows = [
                    json.loads(line)
                    for line in (session / "metrics.jsonl").read_text().splitlines()
                ]
                self.assertTrue(np.isfinite(rows[-1][key]), path)
                self.assertIn("evaluation/success", rows[-1])
                status = json.loads((session / "status.json").read_text())
                self.assertEqual(status["status"], "completed")

    def test_crl_run_resumes_deterministically_and_evaluates_outside(self):
        with tempfile.TemporaryDirectory() as directory:
            full = run_online(smoke_config(directory, path=SMOKE_CRL))
            partial = run_online(
                smoke_config(directory, path=SMOKE_CRL), max_env_steps=240
            )
            original = {p: p.read_bytes() for p in partial.rglob("*") if p.is_file()}
            saved = OmegaConfLike.load(partial / "config.yaml")
            resumed = run_online(saved, checkpoint=str(partial / "checkpoint.msgpack"))
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content, path)
            a = read_checkpoint(full / "checkpoint.msgpack")
            b = read_checkpoint(resumed / "checkpoint.msgpack")
            for part in ("agent", "trainer"):
                self.assertEqual(set(a[part]), set(b[part]))
                for name in a[part]:
                    np.testing.assert_array_equal(a[part][name], b[part][name], name)
            state = json.loads(a["run_state"])
            self.assertEqual((state["iteration"], state["updates"]), (8, 60))
            self.assertEqual(
                json.loads((full / "status.json").read_text())["status"], "completed"
            )
            rows = [
                json.loads(line)
                for line in (full / "metrics.jsonl").read_text().splitlines()
            ]
            final = rows[-1]
            for name in ("crl/critic_loss_train", "crl/actor_loss_train"):
                self.assertTrue(np.isfinite(final[name]), name)
            self.assertEqual(final["progress/updates"], 60)
            evaluation = run_online(
                {
                    **OmegaConfLike.load(full / "config.yaml"),
                    "evaluation": {"num_envs": 3},
                },
                checkpoint=str(full / "checkpoint.msgpack"),
                evaluate=True,
            )
            self.assertNotIn(full, evaluation.parents)
            row = json.loads((evaluation / "metrics.jsonl").read_text().splitlines()[0])
            self.assertIn("evaluation/success", row)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run_online(
                    {**saved, "crl": {**saved["crl"], "policy_lr": 0.001}},
                    checkpoint=str(partial / "checkpoint.msgpack"),
                )


class OmegaConfLike:
    """Load a saved session config as the plain dict run_online expects."""

    @staticmethod
    def load(path):
        from omegaconf import OmegaConf

        return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


if __name__ == "__main__":
    unittest.main()
