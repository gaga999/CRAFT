"""2x2 actor ablation (output space x BC space) on one frozen representation.

    A action/action  B action/latent  C latent/action  D latent/latent

launch: validate every run's resolved config, then train the runs on the given
GPUs (`--jobs-per-gpu` concurrent runs per device, each slot runs its queue in
order, seed-major so every seed completes a full 2x2 early). Run from the
repository root with the environment that has CUDA JAX:

    uv run --extra cuda python scripts/actor_bc_2x2.py launch --gpus 0 1 2 3

Controls reuse the cells through overrides and a --tag: BC only
(`agent.guidance=none`, all four cells) and Q only (`agent.bc_weight=0`, cells
A and D: without BC the BC space is irrelevant).

summarize: per-cell success and diagnostics of finished runs, the paired
(per-seed) effects within each objective, and per-cell objective contrasts.
"""

import argparse
import math
import os
import queue
import subprocess
import sys
import threading
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/ablation/cube_single_noisy_actor_bc.yaml"
PREFIX = "runs/cube_single_noisy-actor_bc_2x2"
VARIANTS = {
    "A": ("action", "action"),
    "B": ("action", "latent"),
    "C": ("latent", "action"),
    "D": ("latent", "latent"),
}
CELL = {spaces: name for name, spaces in VARIANTS.items()}


def run_dir(variant, seed, tag=""):
    return f"{PREFIX}{f'-{tag}' if tag else ''}-{variant}-s{seed}"


def run_overrides(variant, seed, representation, extra, tag=""):
    output, bc = VARIANTS[variant]
    suffix = f"-{tag}" if tag else ""
    name = f"bc2x2{suffix}-{variant}-{output}_out-{bc}_bc-s{seed}"
    overrides = [
        f"seed={seed}",
        f"agent.actor_output={output}",
        f"agent.bc_space={bc}",
        f"output_dir={run_dir(variant, seed, tag)}",
        f"logging.name={name}",
    ]
    if representation is not None:
        overrides.append(f"init.checkpoint={representation}")
    return name, overrides + list(extra)


def objective(agent):
    """Actor objective of a run: q+bc, bc only or q only (+ non-default settings)."""
    guidance = agent.get("guidance", "reencoded")
    label = "bc only" if guidance == "none" else "q+bc"
    if agent["bc_weight"] == 0:
        label = "q only"
    notes = [f"{guidance} guidance"] if guidance not in ("reencoded", "none") else []
    if agent["bc_weight"] not in (0, 1):
        notes.append(f"bc_weight {agent['bc_weight']:g}")
    if agent.get("action_execution", "direct") != "direct":
        notes.append(f"{agent['action_execution']} action execution")
    return f"{label} ({', '.join(notes)})" if notes else label


def run_cell(agent):
    """2x2 cell of a run; without BC only the output space matters (A or D)."""
    output = agent["actor_output"]
    if agent["bc_weight"] == 0:
        return CELL[(output, output)]
    bc = agent.get("bc_space", "output")
    return CELL[(output, output if bc == "output" else bc)]


def check_representation(config):
    """The frozen representation exists and matches the run's settings."""
    import json

    from craft.config import upgrade_saved_config
    from craft.experiments import REPRESENTATION_KEYS
    from craft.utils.checkpoint import read_checkpoint

    path = config["init"]["checkpoint"]
    if path is None or "representation" not in config["init"]["modules"]:
        raise SystemExit(
            "The ablation needs init.checkpoint with modules [representation]"
        )
    if config["init"]["modules"] != ["representation"]:
        raise SystemExit(
            "Copy only the representation: the actor must train from scratch"
        )
    if [s["name"] for s in config["train"]["stages"]] != ["actor"]:
        raise SystemExit(
            "The ablation trains one actor-only stage (frozen representation)"
        )
    source = json.loads(read_checkpoint(path)["run_state"])
    saved = upgrade_saved_config(source["config"])["agent"]
    differs = [k for k in REPRESENTATION_KEYS if saved.get(k) != config["agent"][k]]
    if differs:
        raise SystemExit(f"Representation settings differ from {path}: {differs}")
    return source


def launch(args):
    from craft.config import load_config

    jobs, configs = [], []
    for seed in args.seeds:
        for variant in args.variants:
            name, overrides = run_overrides(
                variant, seed, args.representation, args.overrides, args.tag
            )
            configs.append(load_config(ROOT / args.config, overrides))
            command = [sys.executable, "scripts/train.py", "--config", args.config]
            jobs.append((name, command + overrides))
    for config in configs:
        agent = config["agent"]
        if agent["bc_weight"] == 0 and agent["bc_space"] not in (
            "output",
            agent["actor_output"],
        ):
            raise SystemExit(
                "bc_weight=0 makes the BC space irrelevant: launch only --variants A D"
            )
    sources = {c["init"]["checkpoint"] for c in configs}
    if len(sources) != 1:
        raise SystemExit("All runs must share one representation checkpoint")
    source = check_representation(configs[0])
    print(f"Representation: {sources.pop()} (source step {source['step']})")
    slots = [(gpu, k) for gpu in args.gpus for k in range(args.jobs_per_gpu)]
    for i, (name, command) in enumerate(jobs):
        gpu = slots[i % len(slots)][0]
        print(f"[GPU {gpu}] {name}: {' '.join(command[1:])}")
    if args.dry_run:
        return
    logs = ROOT / "logs" / "actor_bc_2x2"
    logs.mkdir(parents=True, exist_ok=True)
    work = [queue.Queue() for _ in slots]
    for i, job in enumerate(jobs):
        work[i % len(slots)].put(job)
    failures = []

    def worker(slot, tasks):
        gpu = slots[slot][0]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "JAX_PLATFORMS": "cuda"}
        if args.jobs_per_gpu > 1 and "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ:
            env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{0.9 / args.jobs_per_gpu:.3f}"
        while not tasks.empty():
            name, command = tasks.get()
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            log = logs / f"{name}-{stamp}.log"
            print(f"start  [GPU {gpu}] {name} -> {log.relative_to(ROOT)}", flush=True)
            with log.open("x") as stream:
                code = subprocess.run(
                    command,
                    check=False,
                    cwd=ROOT,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                ).returncode
            print(
                f"{'done ' if code == 0 else 'FAILED'} [GPU {gpu}] {name} ({code})",
                flush=True,
            )
            if code != 0:
                failures.append(name)

    threads = [
        threading.Thread(target=worker, args=(i, tasks)) for i, tasks in enumerate(work)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failures:
        raise SystemExit(f"Failed runs (see {logs}): {failures}")


METRICS = (
    "actor/score_gain_val",
    "actor/bc_action_val",
    "actor/bc_latent_val",
    "actor/action_mse_rel_val",
    "balance/grad_norm_q_val",
    "balance/grad_norm_bc_val",
    "balance/q_to_bc_val",
)


def load_runs(prefixes, last, max_step=None):
    """Completed runs under the given prefixes, keyed by (cell, seed, objective).

    success averages the last `last` evaluations at steps <= max_step; the
    diagnostics are those of the last log step <= max_step. The actor learning
    rate is constant, so a longer run cut at max_step equals a shorter run.
    """
    import json

    from omegaconf import OmegaConf

    runs = {}
    for prefix in prefixes:
        prefix = ROOT / prefix  # an absolute prefix replaces ROOT
        for directory in sorted(prefix.parent.glob(f"{prefix.name}*")):
            if not (directory / "config.yaml").is_file():
                continue
            status_file = directory / "status.json"
            status = (
                json.loads(status_file.read_text())
                if status_file.is_file()
                else {"status": "running or killed", "step": "?"}
            )
            if status["status"] != "completed":
                print(
                    f"skip {directory.name}: {status['status']} at step {status['step']}"
                )
                continue
            config = OmegaConf.to_container(OmegaConf.load(directory / "config.yaml"))
            agent = config["agent"]
            key = (run_cell(agent), config["seed"], objective(agent))
            if key in runs:
                raise SystemExit(
                    f"Two completed runs for cell/seed/objective {key}: {runs[key]['dir']}, {directory.name}; narrow --prefix"
                )
            lines = (directory / "metrics.jsonl").read_text().splitlines()
            rows = [json.loads(line) for line in lines]
            rows = [r for r in rows if max_step is None or r["step"] <= max_step]
            evals = [
                (r["step"], r["evaluation/overall_success"])
                for r in rows
                if "evaluation/overall_success" in r
            ]
            logged = [r for r in rows if METRICS[0] in r]
            if len(evals) < last or not logged:
                raise SystemExit(f"{directory.name}: fewer than {last} evaluations")
            runs[key] = {
                "dir": directory.name,
                "bc_weight": agent["bc_weight"],
                "representation": config["init"]["checkpoint"],
                "success": sum(s for _, s in evals[-last:]) / last,
                "steps": (evals[-last][0], evals[-1][0]),
                **{m: logged[-1][m] for m in METRICS if m in logged[-1]},
            }
    representations = {run["representation"] for run in runs.values()}
    if len(representations) > 1:
        raise SystemExit(f"Runs use different representations: {representations}")
    return runs


def mean_se(values):
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)


def effects(runs, kind="q+bc"):
    """Per-seed success contrasts within one objective.

    The 2x2 contrasts over seeds that have all four cells; for "q only" (cells
    A and D) the output-space contrast D - A.
    """
    cells = "AD" if kind.startswith("q only") else "ABCD"
    seeds = sorted(
        s
        for s in {s for _, s, k in runs if k == kind}
        if all((v, s, kind) in runs for v in cells)
    )
    out = defaultdict(list)
    for s in seeds:
        if cells == "AD":
            a, d = (runs[(v, s, kind)]["success"] for v in cells)
            out["latent output D-A"].append(d - a)
            continue
        a, b, c, d = (runs[(v, s, kind)]["success"] for v in cells)
        out["latent output (C+D-A-B)/2"].append((c + d - a - b) / 2)
        out["latent BC (B+D-A-C)/2"].append((b + d - a - c) / 2)
        out["interaction (D-C)-(B-A)"].append((d - c) - (b - a))
    return seeds, dict(out)


OBJECTIVE_CONTRASTS = (
    ("q+bc", "bc only", "critic term (q+bc - bc only)"),
    ("q+bc", "q only", "BC term (q+bc - q only)"),
    ("q only", "bc only", "q only - bc only"),
)


def objective_effects(runs):
    """Per contrast and cell: success difference of two objectives, paired by seed."""
    out = {}
    for first, second, label in OBJECTIVE_CONTRASTS:
        per_cell = {}
        for variant in VARIANTS:
            pairs = [
                runs[(v, s, k)]["success"] - runs[(v, s, second)]["success"]
                for v, s, k in runs
                if v == variant and k == first and (v, s, second) in runs
            ]
            if pairs:
                per_cell[variant] = pairs
        if per_cell:
            out[label] = per_cell
    return out


def print_effect(values, label):
    mean, se = mean_se(values)
    per_seed = ", ".join(f"{v:+.2f}" for v in values)
    print(f"- {label}: {mean:+.3f} ± {se:.3f}  [{per_seed}]")


def summarize(args):
    runs = load_runs(args.prefix, args.last, args.max_step)
    if not runs:
        raise SystemExit(f"No completed runs under {args.prefix}")
    rep = next(iter(runs.values()))["representation"]
    print(f"representation: {rep}")
    cut = "" if args.max_step is None else f" at steps <= {args.max_step}"
    print(
        f"success = mean of the last {args.last} evaluations{cut}; others at the last log step\n"
    )
    print(
        "| cell | output | BC | objective | bc_weight | seeds | eval steps | success | "
        + " | ".join(m.split("/")[1] for m in METRICS)
        + " |"
    )
    print("|---" * (8 + len(METRICS)) + "|")
    kinds = sorted({k for _, _, k in runs})
    for kind in kinds:
        for variant, (output, bc) in VARIANTS.items():
            seeds = sorted(s for v, s, k in runs if v == variant and k == kind)
            if not seeds:
                continue
            bc = "-" if kind.startswith("q only") else bc
            values = [runs[(variant, s, kind)] for s in seeds]
            weights = ",".join(sorted({f"{v['bc_weight']:g}" for v in values}))
            steps = ",".join(sorted({"{}-{}".format(*v["steps"]) for v in values}))
            stats = [mean_se([v["success"] for v in values])] + [
                mean_se([v[m] for v in values]) for m in METRICS
            ]
            cols = " | ".join(f"{m:.3g} ± {se:.2g}" for m, se in stats)
            print(
                f"| {variant} | {output} | {bc} | {kind} | {weights} | {','.join(map(str, seeds))} | {steps} | {cols} |"
            )
    for kind in kinds:
        seeds, contrasts = effects(runs, kind)
        if not seeds:
            print(f"\n[{kind}] no seed has every cell.")
            continue
        print(
            f"\n[{kind}] paired success effects over seeds {seeds} (mean ± SE; per seed):"
        )
        for label, values in contrasts.items():
            print_effect(values, label)
    for label, per_cell in objective_effects(runs).items():
        print(f"\n{label}, per cell (paired by seed):")
        for variant, values in per_cell.items():
            print_effect(values, variant)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("launch", help="validate and train the runs")
    run.add_argument("--gpus", nargs="+", required=True, help="CUDA device indices")
    run.add_argument("--jobs-per-gpu", type=int, default=1)
    run.add_argument("--seeds", type=int, nargs="+", default=[42])
    run.add_argument(
        "--variants", nargs="+", choices=sorted(VARIANTS), default=sorted(VARIANTS)
    )
    run.add_argument(
        "--representation",
        help="checkpoint.msgpack of the pretrained run (default: the config's init.checkpoint)",
    )
    run.add_argument("--config", default=CONFIG)
    run.add_argument(
        "--tag",
        default="",
        help="suffix for run names and output_dir (e.g. bc2 for a bc_weight sweep)",
    )
    run.add_argument(
        "--dry-run", action="store_true", help="validate and print commands only"
    )
    run.add_argument(
        "overrides", nargs="*", help="extra config overrides for every run (after --)"
    )
    report = sub.add_parser("summarize", help="tabulate finished runs")
    report.add_argument(
        "--prefix",
        nargs="+",
        default=[run_dir(v, "") for v in VARIANTS],
        help="output_dir prefixes to combine (default: the untagged A-D runs)",
    )
    report.add_argument(
        "--last", type=int, default=3, help="evaluations averaged per run"
    )
    report.add_argument(
        "--max-step",
        type=int,
        help="ignore logs after this step (compare runs of different lengths)",
    )
    args = parser.parse_args()
    if args.command == "launch":
        if args.jobs_per_gpu < 1 or len(set(args.seeds)) != len(args.seeds):
            raise SystemExit("--jobs-per-gpu must be >= 1 and seeds unique")
        if len(set(args.variants)) != len(args.variants):
            raise SystemExit("Variants must be unique")
        launch(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
