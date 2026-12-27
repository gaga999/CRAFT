"""Tune direct-action CVAE policies: train on shared GPUs, evaluate on CPU nodes.

"serve" owns training. It starts baselines in PLAN order and every setting queued
with "half", "double" or "slow", several per GPU but never two compiling at once.
It ends a trial by the stopping rules and pauses before the daily GPU quota is
spent, resuming from the saved state after the reset. ROOT/pool.json maps GPU to
slots, for example {"2": 4}, and may change while serving. Inspect each stopped
trial, then queue another setting, "extend" it, or "confirm" the environment.
"confirm" and "prior" evaluate over ssh on EVAL_HOSTS, never on the training host:
concurrent JAX compilation there exhausts host threads and kills the trainers.
Run from the repository root.
"""

import argparse
import fcntl
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from craft.config import load_config
from craft.utils.checkpoint import read_checkpoint
from craft.utils.runs import file_hash, write_json

ROOT = Path("runs/cvae_action_tuning_11")
CONFIGS = Path("configs/cvae_action")
# Baseline target KL, output mode, candidates, fixed historical latent Fresh (%).
PLAN = {
    "cube_single_noisy": (0.10, "mean", 1, 99.2),
    "cube_double_noisy": (0.05, "mean", 1, 24.8),
    "puzzle_3x3_play": (0.25, "mean", 8, 78.4),
    "scene_noisy": (0.05, "sample", 1, 30.0),
    "scene_play": (0.15, "sample", 1, 46.0),
    "puzzle_4x6_noisy": (0.25, "sample", 1, 24.0),
    "puzzle_4x5_play": (0.25, "mean", 8, 20.0),
    "puzzle_4x5_noisy": (0.25, "mean", 8, 19.2),
    "cube_triple_noisy": (0.05, "mean", 1, 1.6),
    "cube_quadruple_play": (0.15, "sample", 1, None),
    "cube_quadruple_noisy": (0.10, "sample", 1, None),
}
SCHEDULE = [
    "train.stages=[{name: joint, steps: 1000000}]",
    "train.eval_interval=50000",
    "train.save_interval=50000",
    "train.keep_snapshots=true",
    # In-process loading: sampling is identical and host threads stay bounded.
    "data.workers=0",
    "data.prefetch_batches=1",
    "data.device_prefetch=1",
]
# "quad", "oct" and "hex" extend HANDOFF for targets that 2x leaves below the KL floor
# set by the drifting prior, where alpha diverges.
SETTINGS = {
    "baseline": 1,
    "half": 0.5,
    "double": 2,
    "quad": 4,
    "oct": 8,
    "hex": 16,
    "slow": 1,
}
THREADS = {
    k: "1"
    for k in (
        "JAX_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    )
}
RUNTIME = {
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    "JAX_COMPILATION_CACHE_DIR": str((ROOT / "jax_cache").resolve()),
    "MUJOCO_GL": "glfw",
    "WANDB_MODE": "offline",
    **THREADS,
}
# Pause below, and resume above, this remaining daily quota (GPU-seconds).
QUOTA_PAUSE, QUOTA_RESUME = 600, 3600
TRAIN_CORES = range(24)
# CPU nodes without a shared file system. Inputs and sessions are copied with rsync.
EVAL_HOSTS = ("ws8", "ws10")
EVAL_ROOT = f"/var/tmp/{os.environ.get('USER', 'craft')}/craft_eval"
EVAL_CORES = 4  # Per task.


def read(path):
    return json.loads(path.read_text())


def options(name, setting):
    kl, mode, count, _ = PLAN[name]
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
            "weights": "ema",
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


def load(name):
    state = ROOT / name / "state.json"
    if state.exists():
        return read(state)
    return {"name": name, "phase": "assigned", "groups": [], "history": []}


@contextmanager
def owner(name):
    """One writer per environment: the server while training, a command otherwise."""
    (ROOT / name).mkdir(parents=True, exist_ok=True)
    with (ROOT / name / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield load(name)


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
        if "evaluation/overall_success" in r and s <= group["step"]
    ]
    expected = list(range(50000, group["step"] + 1, 50000))
    if not points or [s for s, _ in points] != expected:
        raise ValueError("Missing rollout points")
    # A diverged trial can end before its first full window.
    width = min(3, len(points))
    windows = (points[i : i + width] for i in range(len(points) - width + 1))
    best = max(windows, key=lambda w: sum(v for _, v in w))
    total = sum(v for _, v in best)
    typical = min(best, key=lambda p: abs(width * p[1] - total))[0]
    peak = max(points, key=lambda p: p[1])[0]
    return [
        {"setting": group["setting"], "step": s, "snapshot": snapshots[s]}
        for s in sorted({typical, peak})
    ]


def stop_reason(points):
    """HANDOFF stopping rules on (step, hits of 50) rollouts, or None to continue."""
    hits = [h for _, h in points]
    # Sums over 150 episodes: 15 hits are 10 points and 6 hits are 4 points.
    sums = [sum(hits[i : i + 3]) for i in range(len(hits) - 2)]
    if len(hits) >= 3 and min(hits[-3:]) >= 48:
        return "three consecutive rollouts >=96%"
    if points and points[-1][0] >= 1000000:
        return "1M cap"
    if len(sums) >= 4 and max(sums[:-3]) - max(sums[-3:]) > 15:
        return "best average down >10 points for 100k"
    if len(sums) >= 5 and max(sums) - max(sums[:-4]) < 6:
        return "best average improved <4 points over 200k"
    return None


def diverged(group):
    """The KL floor exceeds its target: alpha grows without bound and removes guidance.

    Guidance never recovered in any observed case, so later updates cannot help.
    """
    rows, _ = progress(group)
    last = rows[max(rows)]
    if last["actor/alpha_train"] > 1e6 and last["actor/kl_train"] > group["kl"]:
        return "alpha >1e6 with KL above target"
    return None


def winners(selection):
    def order(item):
        return -item["hits"], item["setting"] != "baseline", item["step"]

    baseline = min((s for s in selection if s["setting"] == "baseline"), key=order)
    best = min(selection, key=order)
    return [baseline] if baseline == best else [baseline, best]


def evaluate(job, candidate, seed, *, episodes=50, policy="actor"):
    """Run the five independent task streams concurrently on a CPU node."""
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
    sessions_by_task.update(execute(job, commands))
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


def diagnose_prior(job, steps, reason):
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
        result = evaluate(job, candidate, 0, episodes=10, policy="prior")
        prior.append({**result, "reason": reason})
        save(job)
        print(step, result["metrics"])


def confirm(job, reason):
    if job["phase"] == "review":
        groups = job["groups"]
        if len(groups) == 1 and min(groups[0]["success"][-3:]) < 0.96:
            raise ValueError("Baseline requires tuning before confirmation")
        groups[-1]["decision"] = reason
        job.update(
            phase="selection",
            candidates=[c for g in groups for c in candidates(g)],
            selection=[],
            fresh=[],
        )
        save(job)
    if job["phase"] == "selection":
        for c in job["candidates"][len(job["selection"]) :]:
            job["selection"].append(evaluate(job, c, 12345))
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
        job["fresh"].append(evaluate(job, c, 777))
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


def launch(job, command, environment):
    """Start one logged child and record it before returning."""
    command = list(map(str, command))
    log = ROOT / job["name"] / f"command-{len(job['history']):03}.log"
    entry = {
        "command": command,
        "env": environment,
        "start": time.time(),
        "log": str(log),
    }
    with log.open("x") as stream:
        # A separate session keeps terminal interrupts under our control.
        proc = subprocess.Popen(
            command,
            env={**os.environ, **environment},
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    entry["pid"] = proc.pid
    job["history"].append(entry)
    save(job)
    return entry, proc


def ssh(host, *command):
    return ["ssh", "-n", "-o", "BatchMode=yes", host, shlex.join(map(str, command))]


def evaluation_host():
    """The reachable node with the lowest five-minute load."""
    loads = {}
    for host in EVAL_HOSTS:
        out = subprocess.run(
            ssh(host, "cat", "/proc/loadavg"),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if out.returncode == 0:
            loads[host] = float(out.stdout.split()[1])
    if not loads:
        raise RuntimeError(f"No evaluation host reachable among {EVAL_HOSTS}")
    return min(loads, key=loads.get)


def push(host, inputs):
    """Mirror the interpreter, packages, code and inputs below EVAL_ROOT."""
    subprocess.run(ssh(host, "mkdir", "-p", f"{EVAL_ROOT}/python"), check=True)
    copy = ["rsync", "-a", "--exclude=__pycache__"]
    subprocess.run(
        [*copy, f"{sys.base_prefix}/", f"{host}:{EVAL_ROOT}/python/"], check=True
    )
    packages = Path(sys.prefix) / "lib/python3.12/site-packages"
    subprocess.run(
        [
            *copy,
            "--relative",
            *(".git", "src", "scripts", "pyproject.toml", "uv.lock"),
            os.path.relpath(packages),
            *inputs,
            f"{host}:{EVAL_ROOT}/repo/",
        ],
        check=True,
    )


def execute(job, commands):
    """Run the task shards of one checkpoint on a CPU node and copy sessions back."""
    if not commands:
        return {}
    host = evaluation_host()
    # evaluate() passes the config and snapshot as Path objects.
    inputs = {str(a) for c in commands.values() for a in c if isinstance(a, Path)}
    outputs = {a for a in inputs if "/evaluations/" in a}
    push(host, sorted(inputs - outputs))
    repo = f"{EVAL_ROOT}/repo"
    environment = {
        **RUNTIME,
        "JAX_COMPILATION_CACHE_DIR": f"{EVAL_ROOT}/jax_cache",
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": f"{repo}/src:{repo}/.venv/lib/python3.12/site-packages",
    }
    running = {}
    first = EVAL_CORES * 5 * (os.getpid() % 7)
    for i, (task, args) in enumerate(commands.items()):
        low = first + EVAL_CORES * i
        command = ssh(
            host,
            *("env", "-C", repo, *(f"{k}={v}" for k, v in environment.items())),
            *("taskset", "-c", f"{low}-{low + EVAL_CORES - 1}"),
            *(f"{EVAL_ROOT}/python/bin/python3.12", "-u", *args),
        )
        running[task] = launch(job, command, {})
    results = {}
    for task, (entry, proc) in running.items():
        entry.update(exit=proc.wait(), end=time.time())
        results[task] = entry
        save(job)
    sessions_by_task = {}
    for task, entry in results.items():
        log = Path(entry["log"])
        if entry["exit"]:
            raise RuntimeError(f"Exit {entry['exit']}, inspect {log} before retrying")
        # stderr shares the log, so W&B messages can follow the session line.
        prefix = "Session saved to "
        saved = [
            line.removeprefix(prefix)
            for line in log.read_text().splitlines()
            if line.startswith(prefix)
        ]
        if len(saved) != 1 or not saved[0].startswith(repo + "/"):
            raise RuntimeError(f"Missing session in {log}")
        (remote,) = saved
        session = Path(os.path.relpath(remote, repo))
        session.parent.mkdir(parents=True, exist_ok=True)
        # The status file marks completion, so it must arrive after everything else.
        for extra in (["--exclude=/status.json"], []):
            subprocess.run(
                ["rsync", "-a", *extra, f"{host}:{remote}/", f"{session}/"], check=True
            )
        sessions_by_task[task] = session
    return sessions_by_task


def schedule(job, action, reason):
    """Queue a setting, or continue the last one. The server starts it."""
    groups = job["groups"]
    if action == "baseline":
        if job["phase"] != "assigned":
            raise ValueError("Baseline already scheduled")
    elif action == "retry":
        # Only after inspecting the log. Training resumes from the last saved state.
        if job["phase"] != "failed":
            raise ValueError("Nothing failed")
        groups[-1].setdefault("retried", []).append(reason)
        job["phase"] = "training"
        return
    elif action == "accept":
        # End an investigated numerical failure at its last complete rollout.
        if job["phase"] != "failed":
            raise ValueError("Nothing failed")
        finish(job, reason)
        return
    elif job["phase"] != "review":
        raise ValueError("Expected a stopped trial under review")
    if action in SETTINGS:
        if len(groups) >= 3 or any(g["setting"] == action for g in groups):
            raise ValueError("At most three distinct settings including baseline")
        _, _, c = options(job["name"], action)
        if groups:
            groups[-1]["decision"] = reason
        groups.append(
            {
                "setting": action,
                "kl": c["agent"]["target_kl"],
                "lr": c["agent"]["actor_learning_rate"],
                "step": 0,
                "minimum": 0,
                "reason": reason,
            }
        )
    elif action == "extend":
        group = groups[-1]
        if group["step"] >= 1000000:
            raise ValueError("Reached 1M")
        group["minimum"] = group["step"] + 200000
        group.setdefault("extended", []).append([group.pop("stop"), reason])
    else:
        raise ValueError(f"Unexpected action: {action}")
    job["phase"] = "training"


def training_command(job):
    group = job["groups"][-1]
    path, overrides, config = options(job["name"], group["setting"])
    if group.get("interrupted"):
        saved = group.pop("interrupted")
        checkpoint, start = Path(saved["path"]), saved["step"]
    elif group.get("last_snapshot"):
        checkpoint = Path(group["last_snapshot"])
        start = int(checkpoint.stem.split("-")[1])
    elif group.get("run"):
        raise ValueError("No saved snapshot yet. Inspect session before restarting.")
    else:
        return ["scripts/train.py", "--config", path, *overrides]
    path = Path(group["run"]) / "config.yaml"
    if load_config(path) != {**config, "output_dir": str(path.parent.resolve())}:
        raise ValueError("Training configuration changed")
    steps = ["--steps", 1000000 - start]
    return ["scripts/train.py", "--config", path, "--restore", checkpoint, *steps]


def finish(job, stop):
    """Close a trial. Updates after its last rollout stay on disk but are never used."""
    group = job["groups"][-1]
    group["step"] = max(s for s, _ in rollouts(group))
    group["success"] = group["success"][: group["step"] // 50000]
    group["last_snapshot"] = progress(group)[1][group["step"]]
    group["stop"] = stop
    candidates(group)
    job["phase"] = "review"


def settle(job, entry, code, stop):
    """Record a finished training process and decide who acts on it next."""
    entry.update(exit=code, end=time.time())
    refresh(job)
    if stop:
        finish(job, stop)
    elif code in (-signal.SIGINT, 128 + signal.SIGINT, -signal.SIGKILL):
        # A pause, or the quota kill: continue from the last usable state.
        recover_training(job)
    else:
        job["phase"] = "failed"
    save(job)


def quota():
    """Remaining GPU-seconds today, or None when the service does not answer."""
    try:
        out = subprocess.run(
            ["ws-status"], capture_output=True, text=True, timeout=60, check=False
        )
    except subprocess.TimeoutExpired:
        return None
    match = re.search(r"quota remaining: (\d+) secs", out.stdout)
    return int(match[1]) if match else None


def rollouts(group):
    rows, snapshots = progress(group)
    return [
        (s, successes(r, 10))
        for s, r in rows.items()
        if "evaluation/overall_success" in r and s in snapshots
    ]


def report(*message):
    line = " ".join([time.strftime("%m-%d %H:%M:%S"), *map(str, message)])
    with (ROOT / "events.log").open("a") as stream:
        stream.write(line + "\n")


def serve():
    running, paused, closing = {}, False, []
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: closing.append(True))
    for name in PLAN:
        for entry in load(name)["history"]:
            # A concurrent "confirm" only holds ssh clients here, which do not matter.
            if (
                "scripts/train.py" in entry["command"]
                and "exit" not in entry
                and Path(f"/proc/{entry['pid']}").exists()
            ):
                raise RuntimeError(f"Process {entry['pid']} of {name} is still alive")
    while True:
        for name, r in list(running.items()):
            job, code = r["job"], r["proc"].poll()
            if code is not None:
                settle(job, r["entry"], code, "1M cap" if code == 0 else r["stop"])
                r["lock"].__exit__(None, None, None)
                del running[name]
                group = job["groups"][-1]
                report(
                    name,
                    group["setting"],
                    job["phase"],
                    f"exit={code}",
                    group["step"],
                    group.get("stop", ""),
                    group.get("success"),
                )
                paused |= code == -signal.SIGKILL
                continue
            refresh(job)
            save(job)
            group = job["groups"][-1]
            if not group.get("run"):
                continue
            points = rollouts(group)
            if len(points) > r["seen"]:
                r["seen"] = len(points)
                report(name, group["setting"], *points[-1])
                if points[-1][0] >= group["minimum"] and points[-1][0] < 1000000:
                    r["stop"] = stop_reason(points)
                    if not r["stop"]:
                        r["stop"] = diverged(group)
                    if r["stop"]:
                        r["proc"].send_signal(signal.SIGINT)
        left = quota()
        if left is not None:
            low = left < (QUOTA_RESUME if paused else QUOTA_PAUSE)
            if low != paused:
                report("quota", left, "pausing" if low else "resuming")
            paused = low
        pool = {} if paused or closing else read(ROOT / "pool.json")
        for gpu in {r["gpu"] for r in running.values()}:
            mine = [r for r in running.values() if r["gpu"] == gpu]
            for r in mine[pool.get(gpu, 0) :]:
                if not r["stop"] and not r["paused"]:
                    r["paused"] = True
                    r["proc"].send_signal(signal.SIGINT)
        if closing and not running:
            return
        # Compile one at a time: the newest child must log before the next starts.
        compiling = any(not ready(r) for r in running.values())
        used = [r["gpu"] for r in running.values()]
        free = [g for g, n in pool.items() if used.count(g) < n]
        waiting = [n for n in PLAN if n not in running]
        phases = {n: load(n)["phase"] for n in waiting}
        # Finish started environments before opening new ones.
        waiting = [n for n in waiting if phases[n] == "training"] + [
            n for n in waiting if phases[n] == "assigned" and downloaded(n)
        ]
        if free and waiting and not compiling:
            start(waiting[0], free[0], running)
        time.sleep(20)


def downloaded(name):
    folder = Path("data/ogbench")
    stem = name.replace("_", "-") + "-v0"
    return all((folder / f"{stem}{s}.npz").exists() for s in ("", "-val"))


def ready(r):
    session = r["job"]["groups"][-1].get("session")
    if not session or session == r["session"]:
        return False
    metrics = Path(session) / "metrics.jsonl"
    return metrics.exists() and metrics.stat().st_size > 0


def start(name, gpu, running):
    lock = owner(name)
    try:
        job = lock.__enter__()
    except BlockingIOError:
        return  # A review command holds it. Try again on the next pass.
    if job["phase"] == "assigned":
        schedule(job, "baseline", "HANDOFF baseline")
    group = job["groups"][-1]
    if group.get("run"):
        recover_training(job)
    seen = len(rollouts(group)) if group.get("run") else 0
    taken = {r["cores"] for r in running.values()}
    cores = next(c for i in TRAIN_CORES[::2] if (c := f"{i},{i + 1}") not in taken)
    session = group.get("session")
    entry, proc = launch(
        job,
        ["taskset", "-c", cores, sys.executable, "-u", *training_command(job)],
        {**RUNTIME, "JAX_PLATFORMS": "cuda", "CUDA_VISIBLE_DEVICES": gpu},
    )
    running[name] = {
        "job": job,
        "lock": lock,
        "entry": entry,
        "proc": proc,
        "gpu": gpu,
        "cores": cores,
        "session": session,
        "seen": seen,
        "stop": None,
        "paused": False,
    }
    report(name, group["setting"], "start", f"gpu={gpu}", f"from={group['step']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "serve",
            *(k for k in SETTINGS if k != "baseline"),
            "extend",
            "accept",
            "retry",
            "confirm",
            "prior",
        ],
    )
    parser.add_argument("environment", nargs="?", choices=PLAN)
    parser.add_argument("--reason")
    parser.add_argument("--prior-steps", type=int, nargs="+")
    args = parser.parse_args()
    if (args.action == "prior") != bool(args.prior_steps):
        parser.error("prior requires --prior-steps, which is only valid for prior")
    if args.action != "serve" and not (args.environment and args.reason):
        parser.error(f"{args.action} requires an environment and --reason")
    for name in PLAN:
        options(name, "baseline")
    (ROOT / "jax_cache").mkdir(parents=True, mode=0o700, exist_ok=True)
    if args.action == "serve":
        with (ROOT / "serve.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            serve()
        return
    with owner(args.environment) as job:
        if args.action == "prior":
            diagnose_prior(job, args.prior_steps, args.reason)
        elif args.action == "confirm":
            confirm(job, args.reason)
        else:
            schedule(job, args.action, args.reason)
            save(job)


if __name__ == "__main__":
    main()
