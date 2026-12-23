"""Exercise queue isolation, checkpoint selection, and interrupted confirmation."""

import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from unittest.mock import patch

from flax import serialization

from craft.utils.checkpoint import FORMAT_VERSION
from scripts import report_cvae_action as report
from scripts import tune_cvae_action as tune


def rollout(step, score):
    return {
        "step": step,
        "evaluation/overall_success": score,
        **{f"evaluation/task{i}/success": score for i in range(1, 6)},
    }


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tune, "ROOT", self.root))

    def queued(self, name="cube_double_noisy"):
        (self.root / name).mkdir()
        job = tune.load(name)
        tune.schedule(job, "baseline", "test")
        return job

    def test_exclusive_owner_three_settings_and_step_cap(self):
        with (
            tune.owner("scene_play"),
            self.assertRaises(BlockingIOError),
            tune.owner("scene_play"),
        ):
            pass
        job = self.queued()
        for action in ("half", "double"):
            with self.assertRaisesRegex(ValueError, "stopped"):
                tune.schedule(job, action, "test")
            job["phase"] = "review"
            tune.schedule(job, action, "test")
        self.assertEqual([g["kl"] for g in job["groups"]], [0.05, 0.025, 0.1])
        job["phase"] = "review"
        with self.assertRaisesRegex(ValueError, "three"):
            tune.schedule(job, "slow", "test")
        job["groups"][-1].update(step=400000, stop="plateau")
        tune.schedule(job, "extend", "test")
        self.assertEqual(job["groups"][-1]["minimum"], 600000)
        self.assertEqual(len(job["groups"]), 3)
        job["phase"] = "review"
        job["groups"][-1].update(step=1000000, stop="1M cap")
        with self.assertRaisesRegex(ValueError, "1M"):
            tune.schedule(job, "extend", "test")

    def test_stopping_rules(self):
        def reason(*hits):
            return tune.stop_reason([(50000 * i, h) for i, h in enumerate(hits, 1)])

        self.assertIsNone(reason(49, 47, 50, 48))
        self.assertIn("96%", reason(1, 48, 48, 50))
        # Best average 30/50 falls to 20/50 (exactly 10 points), then below.
        self.assertIsNone(reason(30, 30, 30, 20, 20, 20))
        self.assertIn("down", reason(30, 30, 30, 19, 20, 20, 20))
        # Two hits per rollout are 4 points of improvement, enough to go on.
        self.assertIsNone(reason(10, 10, 10, 10, 12, 12, 12))
        self.assertIn("200k", reason(10, 10, 10, 10, 11, 12, 12))
        self.assertIn("1M", reason(*range(20)))

    def test_resume_overlap_and_selection(self):
        run = self.root
        resumed = run / "sessions/resume-20261219"
        resumed.mkdir(parents=True)
        for folder, start, scores in (
            (run, 1, [0.9, 0.0, 0.1]),
            (resumed, 3, [0.7, 0.6, 0.5, 0.0]),
        ):
            with (folder / "metrics.jsonl").open("x") as stream:
                for i, score in enumerate(scores, start):
                    stream.write(json.dumps(rollout(50000 * i, score)) + "\n")
                    (folder / f"snapshot-{50000 * i}.msgpack").touch()
        group = {"run": str(run), "setting": "half", "step": 300000}
        candidates = tune.candidates(group)
        self.assertEqual([c["step"] for c in candidates], [50000, 200000])
        self.assertEqual(Path(candidates[1]["snapshot"]).parent, resumed)
        with self.assertRaises(ValueError):
            tune.successes(rollout(50000, 0.123), 10)

    def test_divergence_needs_both_large_alpha_and_overshoot(self):
        group = {"run": str(self.root), "kl": 0.1}
        for alpha, kl, expected in (
            (1e7, 0.2, True),
            (1e7, 0.05, False),
            (9, 1, False),
        ):
            row = {"step": 1000, "actor/alpha_train": alpha, "actor/kl_train": kl}
            (self.root / "metrics.jsonl").write_text(json.dumps(row) + "\n")
            self.assertEqual(bool(tune.diverged(group)), expected)

    def test_recover_before_first_snapshot_preserves_the_group_and_source(self):
        job = self.queued()
        source = self.root / job["name"] / "baseline-first"
        source.mkdir()
        (source / "config.yaml").touch()
        (source / "metrics.jsonl").write_text('{"step": 1000}\n')
        latest = source / "checkpoint.msgpack"
        latest.touch()
        with patch.object(
            tune, "read_checkpoint", return_value={"run_state": '{"step": 1200}'}
        ):
            tune.recover_training(job)
        self.assertEqual(len(job["groups"]), 1)
        self.assertEqual(
            job["groups"][0]["interrupted"], {"path": str(latest), "step": 1200}
        )
        # Missing the metric for a boundary step makes this checkpoint unsuitable.
        with patch.object(
            tune, "read_checkpoint", return_value={"run_state": '{"step": 2000}'}
        ):
            tune.recover_training(job)
        self.assertEqual(job["groups"][0]["aborted"], [str(source)])
        self.assertNotIn("run", job["groups"][0])
        self.assertTrue(latest.exists())

    def test_ties_and_deduplicated_fresh(self):
        selection = [
            {"setting": "half", "hits": 200, "step": 50000},
            {"setting": "baseline", "hits": 200, "step": 200000},
            {"setting": "baseline", "hits": 200, "step": 150000},
        ]
        self.assertEqual(tune.winners(selection), [selection[2]])

    def test_stop_pause_and_failure_settlement(self):
        job = self.queued()
        source = self.root / job["name"] / "baseline-first"
        source.mkdir()
        (source / "config.yaml").touch()
        with (source / "metrics.jsonl").open("x") as stream:
            for step in range(1000, 203001, 1000):
                row = {"step": step}
                if step % 50000 == 0:
                    row = rollout(step, 0.2)
                stream.write(json.dumps(row) + "\n")
        for step in range(50000, 200001, 50000):
            (source / f"snapshot-{step}.msgpack").touch()
        tune.settle(job, {}, -2, None)
        self.assertEqual(job["phase"], "training")
        self.assertTrue(job["groups"][0]["last_snapshot"].endswith("200000.msgpack"))
        tune.settle(job, {}, 1, None)
        self.assertEqual(job["phase"], "failed")
        # The deciding rollout's snapshot can be missing: use the one before.
        (source / "snapshot-200000.msgpack").unlink()
        tune.settle(job, {}, 130, "plateau")
        group = job["groups"][0]
        self.assertEqual((job["phase"], group["step"]), ("review", 150000))
        self.assertEqual(group["success"], [0.2] * 3)
        self.assertEqual(tune.candidates(group)[0]["step"], 50000)

    def test_confirmation_recovery_never_reselects_on_fresh(self):
        job = self.queued()
        job.update(
            phase="selection",
            selection=[],
            fresh=[],
            candidates=[
                {"setting": setting, "step": 50000, "snapshot": setting}
                for setting in ("baseline", "double")
            ],
        )
        path = self.root / job["name"] / "state.json"
        calls = []

        def evaluate(job, c, seed):
            calls.append((c["setting"], seed))
            if seed == 777:
                self.assertEqual(tune.read(path)["locked"][-1]["setting"], "double")
                if len(calls) == 4:
                    raise InterruptedError
            score = 120 if c["setting"] == "baseline" else 140
            return {**c, "hits": score if seed == 12345 else 250 - score}

        with patch.object(tune, "evaluate", evaluate):
            with self.assertRaises(InterruptedError):
                tune.confirm(job, "test")
            resumed = tune.read(path)
            self.assertEqual(len(resumed["fresh"]), 1)
            tune.confirm(resumed, "test")
        self.assertEqual(calls.count(("baseline", 777)), 1)
        self.assertEqual(calls.count(("double", 12345)), 1)
        self.assertEqual(resumed["phase"], "done")
        self.assertEqual(resumed["locked"][-1]["setting"], "double")

    def test_evaluation_runs_on_a_cpu_node_and_returns_the_session(self):
        job = self.queued()
        session = f"runs/{job['name']}/evaluations/x-task1-now"
        remote = f"{tune.EVAL_ROOT}/repo/{session}"
        snapshot = Path("runs/x/snapshot-50000.msgpack")
        command = ["scripts/evaluate.py", "--restore", snapshot]
        launched = []

        def launch(job, command, environment):
            log = self.root / "log"
            log.write_text(f"Session saved to {remote}\n")
            launched.append(command)
            proc = unittest.mock.Mock(wait=lambda: 0)
            return {"log": str(log), "command": command}, proc

        with (
            patch.object(tune, "evaluation_host", return_value="ws8"),
            patch.object(tune, "push") as push,
            patch.object(tune, "launch", launch),
            patch.object(tune.subprocess, "run") as run,
            patch.object(Path, "mkdir"),
        ):
            self.assertEqual(tune.execute(job, {}), {})
            result = tune.execute(job, {1: command})
        push.assert_called_once_with("ws8", [str(snapshot)])
        self.assertEqual(result, {1: Path(session)})
        # Nothing runs locally, and the completion marker is copied last.
        self.assertEqual(launched[0][0], "ssh")
        self.assertIn(
            "JAX_PLATFORMS=cpu taskset -c",
            launched[0][-1].replace(
                f"PYTHONPATH={tune.EVAL_ROOT}/repo/src:{tune.EVAL_ROOT}/repo/.venv/lib/"
                "python3.12/site-packages ",
                "",
            ),
        )
        copies = [c.args[0] for c in run.call_args_list]
        self.assertIn("--exclude=/status.json", copies[0])
        self.assertNotIn("--exclude=/status.json", copies[1])
        self.assertTrue(report.runs_script({"command": launched[0]}, "evaluate"))

    def test_rollout_windows_and_equal_budget_sensitivity(self):
        rows = {}
        for i in range(1, 301):
            row = {"step": i * 1000, "actor/kl_train": float(i)}
            if i % 50 == 0:
                row.update(rollout(row["step"], 0.2 if i <= 150 else 0.4))
            rows[row["step"]] = row
        points = list(report.diagnostics(rows))
        self.assertEqual(points[0]["actor/kl_train"], 45.5)
        self.assertIsNone(points[1]["mean3_pct"])
        self.assertEqual(report.trend(points), "continue")
        group = {"setting": "double", "step": 300000}
        job = {
            "phase": "done",
            "groups": [{"setting": "baseline", "step": 150000}, group],
            "selection": [
                {"setting": "baseline", "step": 50000, "hits": 100},
                {"setting": "double", "step": 300000, "hits": 80},
                {"setting": "double", "step": 250000, "hits": 80},
            ],
        }
        result = report.sensitivity(job, group, points)
        self.assertEqual(result["best_mean3_to_common_pct"], 20)
        self.assertEqual(result["mean3_at_common_pct"], 20)
        self.assertEqual(result["selection_step"], 250000)
        self.assertEqual(result["selection_pct"], 32)

    def test_overlapping_processes_are_counted_once(self):
        intervals = [(0, 100), (10, 30), (50, 120), (150, 210)]
        history = [{"start": start, "end": end} for start, end in intervals]
        self.assertAlmostEqual(report.wall_hours(history), 180 / 3600)

    def test_snapshot_manifest_verifies_the_training_identity(self):
        name = "cube_single_noisy"
        config = tune.options(name, "baseline")[-1]
        group = {"run": str(self.root), "setting": "baseline", "step": 50000}
        info = {
            "step": 50000,
            "config": config,
            "source_sha256": "code",
            "dataset_identity": {"train": "train", "validation": "val"},
            "training_engine": {"seed": 0},
        }
        (self.root / "config.yaml").write_text(json.dumps(config))
        tune.write_json(self.root / "dataset.json", info["dataset_identity"])
        tune.write_json(
            self.root / "metadata.json", {"environment": {"source_sha256": "code"}}
        )
        snapshot = self.root / "snapshot-50000.msgpack"
        payload = {
            "format_version": FORMAT_VERSION,
            "run_state": json.dumps(info),
            "agent": {
                "step": 50000,
                "representation": {"w": 1.0},
                "prior": {"w": 2.0},
                "actor": {"w": 3.0},
                "representation_optimizer": {"count": 50000},
                "prior_optimizer": {"count": 50000},
                "rngs": {"counter": 0},
            },
        }
        snapshot.write_bytes(serialization.msgpack_serialize(payload))
        with self.assertRaisesRegex(ValueError, "Incomplete snapshots"):
            list(report.snapshot_records(name, group, {}))
        records = {50000: str(snapshot)}
        (row,) = report.snapshot_records(name, group, records)
        self.assertEqual(row["sha256"], tune.file_hash(snapshot))
        self.assertNotEqual(row["prior_sha256"], row["actor_sha256"])
        tune.write_json(self.root / "dataset.json", {"train": "another dataset"})
        with self.assertRaisesRegex(ValueError, "Inconsistent checkpoint"):
            list(report.snapshot_records(name, group, records))
