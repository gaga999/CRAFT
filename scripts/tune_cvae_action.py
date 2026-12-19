"""Run a single reviewed segment on one GPU and keep its environment assigned.

Use "next" for the next free environment, then "+100k", "+200k", "half", "double",
"slow" or "confirm" after inspecting the diagnostics. Re-enter with "recover"
after resolving an interruption. Run from the repository root.
"""

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from craft.config import load_config
from craft.utils.checkpoint import read_checkpoint
from craft.utils.runs import file_hash, write_json

ROOT = Path("runs/cvae_action_tuning")
CONFIGS = Path("configs/cvae_action")
# First segment, target KL, output mode, candidates, fixed historical Fresh (%).
PLAN = {
    "cube_single_play": (300000, 0.15, "mean", 1, 96.0),
    "puzzle_3x3_noisy": (400000, 0.50, "sample", 1, 100.0),
    "cube_double_play": (400000, 0.15, "sample", 1, 58.8),
    "puzzle_4x4_noisy": (400000, 0.25, "mean", 8, 72.4),
    "puzzle_4x4_play": (600000, 0.25, "mean", 8, 72.4),
    "cube_triple_play": (800000, 0.15, "sample", 1, 27.6),
    "puzzle_4x6_play": (600000, 0.25, "mean", 8, 30.4),
}
SCHEDULE = [
    "train.stages=[{name: joint, steps: 1000000}]",
    "train.eval_interval=50000",
    "train.save_interval=50000",
    "train.keep_snapshots=true",
]
SETTINGS = {"baseline": 1, "half": 0.5, "double": 2, "slow": 1}
RUNTIME = {
    "JAX_PLATFORMS": "cuda",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    "JAX_COMPILATION_CACHE_DIR": str((ROOT / "jax_cache").resolve()),
    "MUJOCO_GL": "glfw",
    "WANDB_MODE": "offline",
}


def read(path):
    return json.loads(path.read_text())


def options(name, setting):
    _, kl, mode, count, _ = PLAN[name]
    path = CONFIGS / f"{name}.yaml"
    c = load_config(path, SCHEDULE)
    agent = c["agent"]
    expected = {
        "method": "cvae",
        "actor_output": "action",
        "chunk_length": 5,
        "latent_dim": 8,
        "actor_init": "prior",
        "target_kl": kl,
        "actor_learning_rate": 0.0003,
        "prior_learning_rate": 0.0003,
        "alpha_learning_rate": 0.0003,
        "initial_alpha": 1.0,
    }
    if (
        c["seed"] != 0
        or c["data"]["batch_size"] != 1024
        or c["data"]["synthetic"]
        or c["data"]["name"] != name.replace("_", "-") + "-v0"
        or c["data"]["path"]
        or c["init"]["checkpoint"]
        or c["train"]["log_interval"] != 1000
        or any(agent[k] != v for k, v in expected.items())
        or c["evaluation"]
        != {
            "episodes": 10,
            "execution_length": 5,
            "policy": "actor",
            "latent": mode,
            "candidates": count,
            "task_ids": [],
        }
    ):
        raise ValueError(f"Unexpected baseline configuration in {path}")
    overrides = [
        *SCHEDULE,
        f"output_dir={ROOT / name / setting}",
        f"agent.target_kl={kl * SETTINGS[setting]}",
    ]
    if setting == "slow":
        overrides.append("agent.actor_learning_rate=0.0001")
    return path, overrides, load_config(path, overrides)


def claim(gpu, action):
    # Serialize only queue assignment, never a whole experiment.
    with (ROOT / "queue.lock").open("a") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX)
        active, pending = [], []
        for i, name in enumerate(PLAN):
            state = ROOT / name / "state.json"
            if state.exists():
                job = read(state)
                if job["gpu"] == gpu and job["phase"] != "done":
                    active.append(job)
            elif i >= 2 or i == gpu:
                pending.append(name)
        if action != "next":
            if len(active) != 1:
                raise ValueError("Expected an assigned environment")
            return active[0]
        if active or not pending:
            raise ValueError("Finish the assigned environment first or queue exhausted")
        name = pending[0]
        job = {
            "name": name,
            "gpu": gpu,
            "phase": "assigned",
            "groups": [],
            "history": [],
        }
        (ROOT / name).mkdir(exist_ok=False)
        save(job)
        return job


def save(job):
    write_json(ROOT / job["name"] / "state.json", job)


def sessions(run):
    return [run, *sorted((run / "sessions").glob("resume-*"))]


def progress(group):
    rows, snapshots = {}, {}
    for session in sessions(Path(group["run"])):
        metrics = session / "metrics.jsonl"
        if not metrics.exists():
            continue
        for line in metrics.read_text().splitlines(keepends=True):
            if line.endswith("\n"):
                row = json.loads(line)
                if not all(math.isfinite(x) for x in row.values()):
                    raise ValueError(f"Nonfinite metrics in {metrics}")
                rows[row["step"]] = row
        for path in session.glob("snapshot-*.msgpack"):
            snapshots[int(path.stem.split("-")[1])] = str(path)
    return dict(sorted(rows.items())), dict(sorted(snapshots.items()))


def successes(row, episodes):
    """Compare integer hit counts to avoid floating point ties."""
    scores = [
        s
        for k, s in sorted(row.items())
        if k.startswith("evaluation/") and k.endswith("/success")
    ]
    hits = [round(s * episodes) for s in scores]
    if (
        len(hits) != 5
        or any(
            not 0 <= s <= 1 or abs(s * episodes - h) > 1e-7
            for s, h in zip(scores, hits, strict=True)
        )
        or not math.isclose(
            sum(hits) / (5 * episodes), row["evaluation/overall_success"], abs_tol=1e-10
        )
    ):
        raise ValueError(f"Invalid rollout at {row['step']}")
    return sum(hits)


def candidates(group):
    rows, snapshots = progress(group)
    points = [
        (s, successes(r, 10))
        for s, r in rows.items()
        if "evaluation/overall_success" in r
    ]
    if [s for s, _ in points] != list(range(50000, group["step"] + 1, 50000)) or len(
        points
    ) < 3:
        raise ValueError("Missing rollout points")
    windows = (points[i : i + 3] for i in range(len(points) - 2))
    best = max(windows, key=lambda w: sum(v for _, v in w))
    total = sum(v for _, v in best)
    typical = min(best, key=lambda p: abs(3 * p[1] - total))[0]
    peak = max(points, key=lambda p: p[1])[0]
    return [
        {"setting": group["setting"], "step": s, "snapshot": snapshots[s]}
        for s in sorted({typical, peak})
    ]


def winners(selection):
    def order(item):
        return -item["hits"], item["setting"] != "baseline", item["step"]

    baseline = min((s for s in selection if s["setting"] == "baseline"), key=order)
    best = min(selection, key=order)
    return [baseline] if baseline == best else [baseline, best]


def evaluate(job, lock, candidate, seed, *, episodes=50, policy="actor"):
    """Run the five independent task streams concurrently on the assigned GPU."""
    snapshot = Path(candidate["snapshot"])
    config = snapshot.parent / "config.yaml"
    root = ROOT / job["name"] / "evaluations"
    prefix = f"{candidate['setting']}-{candidate['step']}-{seed}"
    if policy == "prior":
        prefix = "prior-" + prefix
    overrides = [f"evaluation.episodes={episodes}", f"evaluation.policy={policy}"]
    sessions_by_task, commands = {}, {}
    for task in range(1, 6):
        destination = root / f"{prefix}-task{task}"
        # Resume after an interruption, including one after the child wrote status.
        completed = [
            p.parent
            for p in root.glob(destination.name + "-*/status.json")
            if read(p)["status"] == "completed"
        ]
        if completed:
            (sessions_by_task[task],) = completed
        else:
            commands[task] = [
                "scripts/evaluate.py",
                "--config",
                config,
                "--restore",
                snapshot,
                "--output-dir",
                destination,
                "--evaluation-seed",
                str(seed),
                *overrides,
                f"evaluation.task_ids=[{task}]",
            ]
    sessions_by_task.update(execute(job, lock, commands, training=False))
    digest = file_hash(snapshot)
    scores = {}
    for task, session in sorted(sessions_by_task.items()):
        metadata = read(session / "metadata.json")
        row = read(session / "metrics.jsonl")
        expected = load_config(config, [*overrides, f"evaluation.task_ids=[{task}]"])
        (key,) = [k for k in row if k.endswith("/success")]
        if (
            metadata["evaluation_seed"] != seed
            or row["step"] != candidate["step"]
            or metadata["source_checkpoint"]["sha256"] != digest
            or load_config(session / "config.yaml") != expected
            or read(session / "status.json")["status"] != "completed"
            or not key.startswith(f"evaluation/task{task}")
            or row[key] != row["evaluation/overall_success"]
        ):
            raise ValueError(f"Evaluation mismatch in {session}")
        scores[key] = row[key]
    row = {
        "step": candidate["step"],
        "evaluation/overall_success": math.fsum(scores.values()) / 5,
        **scores,
    }
    hits = successes(row, episodes)
    n = 5 * episodes
    p = hits / n
    return {
        **candidate,
        "sessions": [os.path.relpath(sessions_by_task[t]) for t in range(1, 6)],
        "seed": seed,
        "hits": hits,
        "se": math.sqrt(p * (1 - p) / n),
        "metrics": row,
    }


def diagnose_prior(job, lock, steps, reason):
    if job["phase"] != "review":
        raise ValueError("Prior diagnostics require an existing, stopped segment")
    group = job["groups"][-1]
    _, snapshots = progress(group)
    if not steps or not set(steps).issubset(snapshots):
        raise ValueError(f"Choose --prior-steps from {list(snapshots)}")
    prior = job.setdefault("prior", [])
    for step in steps:
        candidate = {
            "setting": group["setting"],
            "step": step,
            "snapshot": snapshots[step],
        }
        if any(r["snapshot"] == snapshots[step] for r in prior):
            continue
        result = evaluate(job, lock, candidate, 0, episodes=10, policy="prior")
        prior.append({**result, "reason": reason})
        save(job)
        print(step, result["metrics"])


def confirm(job, lock, reason):
    if job["phase"] == "review":
        groups = job["groups"]
        if len(groups) == 1 and min(groups[0]["success"][-3:]) < 0.96:
            raise ValueError("Baseline requires tuning before confirmation")
        groups[-1]["stop"] = reason
        job.update(
            phase="selection",
            candidates=[c for g in groups for c in candidates(g)],
            selection=[],
            fresh=[],
        )
        save(job)
    if job["phase"] == "selection":
        for c in job["candidates"][len(job["selection"]) :]:
            job["selection"].append(evaluate(job, lock, c, 12345))
            save(job)
        # Persist the choice before the first fresh episode. Never rank on fresh data.
        job["locked"] = [
            {k: item[k] for k in ("setting", "step", "snapshot")}
            for item in winners(job["selection"])
        ]
        job["phase"] = "fresh"
        save(job)
    if job["phase"] != "fresh":
        raise ValueError("Cannot confirm an incomplete group")
    for c in job["locked"][len(job["fresh"]) :]:
        job["fresh"].append(evaluate(job, lock, c, 777))
        save(job)
    job["phase"] = "done"
    save(job)
    print(job["fresh"])


def refresh(job):
    group = job["groups"][-1]
    if not group.get("run"):
        root = ROOT / job["name"]
        runs = [
            path
            for path in root.glob(group["setting"] + "-*/config.yaml")
            if str(path.parent) not in group.get("aborted", [])
        ]
        if not runs:
            return
        (run,) = runs
        group["run"] = str(run.parent)
    rows, snapshots = progress(group)
    group["session"] = str(sessions(Path(group["run"]))[-1])
    group["step"] = max(rows, default=0)
    group["last_snapshot"] = snapshots.get(max(snapshots, default=0))
    group["success"] = [
        successes(row, 10) / 50
        for row in rows.values()
        if "evaluation/overall_success" in row
    ]


def recover_training(job):
    """A graceful interrupt can have a valid checkpoint between snapshots."""
    refresh(job)
    group = job["groups"][-1]
    if "run" not in group:
        return
    rows, snapshots = progress(group)
    step = max(snapshots, default=0)
    group.pop("interrupted", None)
    for session in reversed(sessions(Path(group["run"]))):
        latest = session / "checkpoint.msgpack"
        if not latest.exists():
            continue
        meta = json.loads(read_checkpoint(latest)["run_state"])
        offset = meta["step"]
        if offset <= step:
            break
        # An interrupt inside a callback can precede validation or the rollout.
        if offset % 50000 and list(range(1000, offset + 1, 1000)) == [
            s for s in rows if s <= offset
        ]:
            group["interrupted"] = {"path": str(latest), "step": offset}
            return
        break
    if not step:
        # No usable checkpoint. Keep all evidence, retry this same seed and setting.
        group.setdefault("aborted", []).append(group.pop("run"))
        group.update(step=0, success=[], session=None)


def execute(job, lock, commands, *, training):
    """Run one training segment or task shards of one checkpoint, with separate logs."""
    folder = ROOT / job["name"]
    env = {**RUNTIME, "CUDA_VISIBLE_DEVICES": str(job["gpu"])}
    running, results = {}, {}
    for task, args in commands.items():
        command = [sys.executable, "-u", *map(str, args)]
        log = folder / f"command-{len(job['history']):03}.log"
        entry = {"command": command, "env": env, "start": time.time(), "log": str(log)}
        job["history"].append(entry)
        save(job)
        with log.open("x") as stream:
            proc = subprocess.Popen(
                command,
                env={**os.environ, **env},
                stdout=stream,
                stderr=subprocess.STDOUT,
                pass_fds=(lock.fileno(),),
            )
        running[task] = (entry, proc)
        entry["pid"] = proc.pid
        save(job)
        print(job["name"], proc.pid, log, flush=True)
    while running:
        for task, (entry, proc) in list(running.items()):
            if proc.poll() is not None:
                entry.update(exit=proc.returncode, end=time.time())
                results[task] = entry
                del running[task]
        if training:
            refresh(job)
        save(job)
        if running:
            try:
                next(iter(running.values()))[1].wait(timeout=30 if training else 5)
            except subprocess.TimeoutExpired:
                continue
    sessions_by_task = {}
    for task, entry in results.items():
        log = Path(entry["log"])
        if entry["exit"]:
            raise RuntimeError(f"Exit {entry['exit']}, inspect {log} before recovery")
        line = log.read_text().strip().splitlines()[-1]
        if not line.startswith("Session saved to "):
            raise RuntimeError(f"Missing session in {log}")
        sessions_by_task[task] = Path(line.removeprefix("Session saved to "))
    return sessions_by_task


def schedule(job, action, reason):
    groups = job["groups"]
    if job["phase"] == "assigned" and action in ("next", "recover"):
        action = "baseline"
    elif action == "recover" and job["phase"] == "training":
        recover_training(job)
        return
    elif action == "stop" and job["phase"] == "training":
        # Accept an intentional, graceful interruption immediately after a
        # snapshot. No model or optimizer is changed to force a segment end.
        refresh(job)
        group = groups[-1]
        status = read(Path(group["session"]) / "status.json")
        if (
            status["status"] != "interrupted"
            or group["step"] < 150000
            or group["step"] % 50000
            or not group["step"] <= status["step"] < group["step"] + 1000
            or not group["last_snapshot"]
            or Path(group["last_snapshot"]).stem != f"snapshot-{group['step']}"
        ):
            raise ValueError("Expected a graceful interrupt at a completed snapshot")
        group["interrupted_step"] = status["step"]
        group["target"] = group["step"]
        group["decisions"].append({"target": group["target"], "reason": reason})
        return
    elif job["phase"] != "review":
        raise ValueError("Expected review phase or recovery of a training segment")
    if action in SETTINGS:
        if len(groups) >= 3 or any(g["setting"] == action for g in groups):
            raise ValueError("At most three distinct settings including baseline")
        _, _, c = options(job["name"], action)
        if groups:
            groups[-1]["stop"] = reason
        groups.append(
            {
                "setting": action,
                "target": PLAN[job["name"]][0],
                "kl": c["agent"]["target_kl"],
                "lr": c["agent"]["actor_learning_rate"],
                "step": 0,
                "decisions": [],
            }
        )
    elif action in ("+100k", "+200k"):
        group = groups[-1]
        target = min(1000000, group["step"] + int(action[1:-1]) * 1000)
        if target <= group["step"]:
            raise ValueError("Reached 1M")
        group["target"] = target
    else:
        raise ValueError(f"Unexpected action: {action}")
    group = groups[-1]
    group["decisions"].append({"target": group["target"], "reason": reason})
    job["phase"] = "training"


def train(job, lock):
    group = job["groups"][-1]
    path, overrides, config = options(job["name"], group["setting"])
    start = 0
    restore = []
    if group.get("last_snapshot") or group.get("interrupted"):
        if group.get("interrupted"):
            saved = group.pop("interrupted")
            checkpoint, start = Path(saved["path"]), saved["step"]
        else:
            checkpoint = Path(group["last_snapshot"])
            start = int(checkpoint.stem.split("-")[1])
        path = Path(group["run"]) / "config.yaml"
        if load_config(path) != {**config, "output_dir": str(path.parent.resolve())}:
            raise ValueError("Training configuration changed")
        overrides = []
        restore = ["--restore", checkpoint]
    elif group.get("run"):
        raise ValueError("No saved snapshot yet. Inspect session before restarting.")
    if start < group["target"]:
        execute(
            job,
            lock,
            {
                0: [
                    "scripts/train.py",
                    "--config",
                    path,
                    *restore,
                    "--steps",
                    str(group["target"] - start),
                    *overrides,
                ]
            },
            training=True,
        )
    rows, snapshots = progress(group)
    expected = list(range(50000, group["target"] + 1, 50000))
    if (
        list(snapshots) != expected
        or list(rows) != list(range(1000, group["target"] + 1, 1000))
        or [s for s, r in rows.items() if "evaluation/overall_success" in r] != expected
    ):
        raise RuntimeError("Missing or unexpected training metrics or snapshots")
    job["phase"] = "review"
    save(job)
    print(group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", type=int, choices=(0, 1))
    parser.add_argument(
        "action",
        choices=[
            "next",
            "half",
            "double",
            "slow",
            "+100k",
            "+200k",
            "recover",
            "stop",
            "confirm",
            "prior",
        ],
    )
    parser.add_argument("--reason", required=True)
    parser.add_argument("--prior-steps", type=int, nargs="+")
    args = parser.parse_args()
    if (args.action == "prior") != bool(args.prior_steps):
        parser.error("prior requires --prior-steps, which is only valid for prior")
    for name in PLAN:
        options(name, "baseline")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "jax_cache").mkdir(mode=0o700, exist_ok=True)
    with (ROOT / f"gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = claim(args.gpu, args.action)
        if args.action == "prior":
            diagnose_prior(job, lock, args.prior_steps, args.reason)
            return
        if args.action == "confirm" or (
            args.action == "recover" and job["phase"] in ("selection", "fresh")
        ):
            confirm(job, lock, args.reason)
            return
        schedule(job, args.action, args.reason)
        save(job)
        train(job, lock)


if __name__ == "__main__":
    main()
