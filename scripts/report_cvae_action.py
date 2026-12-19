"""Inspect the live tuning campaign and export its merged, auditable results."""

import argparse
import csv
import hashlib
import json
import shlex
from pathlib import Path
from statistics import fmean

from flax import serialization
from omegaconf import OmegaConf

from craft.utils.checkpoint import read_checkpoint

if __package__:
    from . import tune_cvae_action as tuning
else:
    import tune_cvae_action as tuning


def diagnostics(rows):
    """Return a trailing ten-log mean and a three-rollout mean at every rollout."""
    history = []
    for step, row in rows.items():
        if "evaluation/overall_success" not in row:
            continue
        hits = tuning.successes(row, 10)
        history.append(2 * hits)
        recent = [rows[s] for s in range(step - 9000, step + 1, 1000)]
        means = {
            k: fmean(r[k] for r in recent)
            for k in row
            if k != "step" and not k.startswith("evaluation/")
        }
        tasks = {
            k: 100 * v
            for k, v in row.items()
            if k.startswith("evaluation/") and k.endswith("/success")
        }
        yield {
            "step": step,
            "success_pct": 2 * hits,
            "mean3_pct": fmean(history[-3:]) if len(history) >= 3 else None,
            **tasks,
            **means,
        }


def trend(points):
    values = [r["success_pct"] for r in points]
    means = [r["mean3_pct"] for r in points[2:]]
    if len(values) < 3:
        return "collecting rollouts"
    if points[-1]["step"] >= 1000000:
        return "1M cap"
    if min(values[-3:]) >= 96:
        return "three scores >=96%"
    if len(means) >= 4 and max(means[:-3]) - max(means[-3:]) > 10:
        return "decline >10 pp for 100k"
    if len(values) < 6:
        return "collecting rollouts"
    delta = (sum(values[-3:]) - sum(values[-6:-3])) / 3
    if delta >= 4:
        return f"growth {delta:+.1f} pp"
    if means[-1] > means[-2] > max(means[:-2]):
        return "consecutive new highs"
    if len(means) >= 5 and max(means) - max(means[:-4]) < 4 - 1e-8:
        return "plateau over 200k"
    return "unclear"


def show(name, group, points, all_points):
    print(name, group["setting"], trend(points))
    keys = [
        "actor/kl_train",
        "actor/alpha_train",
        "actor/score_gain_val",
        "actor/action_mse_rel_val",
        "prior/action_mse_rel_val",
        "prior/nll_val",
        "actor/goal_sensitivity_val",
        "balance/q_to_kl_val",
        "actor/weighted_kl_val",
        "critic/loss_val",
        "decoder/rec_val",
        "latent/kl_val",
    ]
    for row in points if all_points else points[-1:]:
        tasks = [round(v) for k, v in sorted(row.items()) if k.endswith("/success")]
        auc = [
            round(row[k], 3)
            for k in sorted(
                (k for k in row if k.startswith("critic/auc_")),
                key=lambda k: int(k.split("_")[1]),
            )
        ]
        print(
            row["step"],
            tasks,
            row["success_pct"],
            round(row["mean3_pct"], 2) if row["mean3_pct"] is not None else "-",
            " ".join(f"{row[k]:.4g}" for k in keys),
            auc,
        )


def save_config(job):
    """Export the selection winner with a portable prefix and original 1M schedule."""
    name = job["name"]
    best = job["locked"][-1]
    path, overrides, resolved = tuning.options(name, best["setting"])
    source = tuning.load_config(Path(best["snapshot"]).parent / "config.yaml")
    if source != {**resolved, "output_dir": source["output_dir"]}:
        raise ValueError("Winner differs from current configuration")
    config = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(overrides))
    config.output_dir = f"runs/cvae_action_tuned/{name}"
    target = Path("configs/cvae_action_tuned") / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"# Selected at {best['step']} steps. Reproduce with --steps {best['step']}.\n"
        + OmegaConf.to_yaml(config)
    )
    if not target.exists():
        with target.open("x") as stream:
            stream.write(content)
    if tuning.load_config(target) != {
        **resolved,
        "output_dir": str(Path(config.output_dir).resolve()),
    }:
        raise ValueError(f"Conflicting config {target}")


def gpu_hours(history):
    """Wall time of the union of process intervals on this GPU."""
    seconds, last = 0, 0
    for entry in history:
        start, end = entry["start"], entry["end"]
        seconds += max(0, end - max(start, last))
        last = max(last, end)
    return seconds / 3600


def sensitivity(job, group, points):
    """Compare equal training horizons independently of the selection scores."""
    if job["phase"] != "done":
        return {}
    horizon = min(g["step"] for g in job["groups"])
    shared = [r for r in points[2:] if r["step"] <= horizon]
    if not shared or shared[-1]["step"] != horizon:
        raise ValueError(f"Missing shared rollout at {horizon} in {group['run']}")
    selected = min(
        (r for r in job["selection"] if r["setting"] == group["setting"]),
        key=lambda r: (-r["hits"], r["step"]),
    )
    return {
        "common_steps": horizon,
        "mean3_at_common_pct": shared[-1]["mean3_pct"],
        "best_mean3_to_common_pct": max(p["mean3_pct"] for p in shared),
        "selection_step": selected["step"],
        "selection_pct": selected["hits"] * 100 / 250,
    }


def snapshot_records(name, group, snapshots):
    """Validate saved training states and fingerprint shared and tuned components."""
    run = Path(group["run"])
    config = tuning.load_config(run / "config.yaml")
    identity = tuning.read(run / "dataset.json")
    source = tuning.read(run / "metadata.json")["environment"]["source_sha256"]
    if sorted(snapshots) != list(range(50000, group["step"] + 1, 50000)):
        raise ValueError(f"Incomplete snapshots for {run}")
    for step, path in sorted(snapshots.items()):
        payload = read_checkpoint(path)
        state = payload["agent"]
        meta = json.loads(payload["run_state"])
        if (
            int(state["step"]) != step
            or meta["step"] != step
            or meta["config"] != config
            or meta["dataset_identity"] != identity
            or meta["source_sha256"] != source
            or meta["training_engine"]["seed"] != config["seed"]
        ):
            raise ValueError(f"Inconsistent checkpoint at {path}")
        modules = (
            "representation",
            "prior",
            "representation_optimizer",
            "prior_optimizer",
            "actor",
            "rngs",
        )
        sampler = json.dumps(meta["training_engine"], sort_keys=True).encode()
        yield {
            "environment": name,
            "setting": group["setting"],
            "step": step,
            "snapshot": path,
            "sha256": payload["checkpoint_sha256"],
            **{
                f"{key}_sha256": hashlib.sha256(
                    serialization.msgpack_serialize(state[key])
                ).hexdigest()
                for key in modules
            },
            "sampler_sha256": hashlib.sha256(sampler).hexdigest(),
            **{f"{key}_dataset_sha256": value for key, value in identity.items()},
        }


def export(jobs, folder, *, verify_snapshots=False):
    data = {k: [] for k in ("curves", "runs", "evaluations", "comparison", "commands")}
    if verify_snapshots:
        data["checkpoints"] = []
    for job in jobs:
        name = job["name"]
        for group in job["groups"]:
            if not group.get("run"):
                continue
            rows, snapshots = tuning.progress(group)
            points = list(diagnostics(rows))
            if verify_snapshots and job["phase"] == "done":
                data["checkpoints"].extend(snapshot_records(name, group, snapshots))
            base = {
                "environment": name,
                "setting": group["setting"],
                "target_kl": group["kl"],
                "actor_lr": group["lr"],
            }
            for p in points:
                data["curves"].append(
                    {**base, **p, "snapshot": snapshots.get(p["step"])}
                )
            if "stop" in group:
                data["runs"].append(
                    {
                        **base,
                        "steps": group["step"],
                        "stop": group["stop"],
                        "peak_pct": max(p["success_pct"] for p in points),
                        "best_mean3_pct": max(p["mean3_pct"] for p in points[2:]),
                        **sensitivity(job, group, points),
                        "candidates": " ".join(
                            str(c["step"]) for c in tuning.candidates(group)
                        ),
                        "run": group["run"],
                    }
                )
        for entry in job["history"]:
            data["commands"].append(
                {
                    "environment": name,
                    "gpu": job["gpu"],
                    "start_unix": entry["start"],
                    "seconds": entry["end"] - entry["start"]
                    if "end" in entry
                    else None,
                    "exit": entry.get("exit"),
                    "log": entry["log"],
                    "command": shlex.join(
                        [
                            "env",
                            *(f"{k}={v}" for k, v in entry["env"].items()),
                            *entry["command"],
                        ]
                    ),
                }
            )
        for phase in ("prior", "selection", "fresh"):
            episodes = 10 if phase == "prior" else 50
            for result in job.get(phase, []):
                row = result["metrics"]
                if tuning.successes(row, episodes) != result["hits"]:
                    raise ValueError("Inconsistent evaluation")
                data["evaluations"].append(
                    {
                        "environment": name,
                        "phase": phase,
                        "episodes_per_task": episodes,
                        **{
                            k: result[k]
                            for k in (
                                "setting",
                                "step",
                                "seed",
                                "snapshot",
                                "sessions",
                                "hits",
                            )
                        },
                        "success_pct": result["hits"] * 100 / (5 * episodes),
                        "se_pp": result["se"] * 100,
                        **{
                            k: 100 * v for k, v in row.items() if k.endswith("/success")
                        },
                    }
                )
        if job["phase"] == "done":
            save_config(job)
            baseline, selected = job["fresh"][0], job["fresh"][-1]
            best = next(g for g in job["groups"] if g["setting"] == selected["setting"])
            latent = tuning.PLAN[name][-1]
            b, t = baseline["hits"] * 100 / 250, selected["hits"] * 100 / 250
            data["comparison"].append(
                {
                    "environment": name,
                    "latent_pct": latent,
                    "baseline_pct": b,
                    "baseline_se_pp": baseline["se"] * 100,
                    "tuned_pct": t,
                    "tuned_se_pp": selected["se"] * 100,
                    "gain_pp": round(t - b, 1),
                    "gap_pp": round(t - latent, 1),
                    "best_kl": best["kl"],
                    "best_lr": best["lr"],
                    "best_step": selected["step"],
                    "baseline_step": baseline["step"],
                    "train_gpu_hours": gpu_hours(
                        h for h in job["history"] if "scripts/train.py" in h["command"]
                    ),
                    "eval_gpu_hours": gpu_hours(
                        h
                        for h in job["history"]
                        if "scripts/evaluate.py" in h["command"]
                    ),
                    "gpu_hours": gpu_hours(job["history"]),
                }
            )
    folder.mkdir(parents=True, exist_ok=True)
    for key, rows in data.items():
        if rows:
            columns = list(dict.fromkeys(k for row in rows for k in row))
            with (folder / f"{key}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, columns)
                writer.writeheader()
                writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--verify-snapshots",
        action="store_true",
        help="Validate and fingerprint all snapshots for finished environments during export",
    )
    args = parser.parse_args()
    if args.verify_snapshots and not args.export:
        parser.error("--verify-snapshots requires --export")
    jobs = [
        tuning.read(tuning.ROOT / name / "state.json")
        for name in tuning.PLAN
        if (tuning.ROOT / name / "state.json").exists()
    ]
    print(
        "step tasks% overall% mean3% KL alpha gain actorMSE priorMSE NLL sensitivity Q/KL weightedKL critic rec latentKL AUC(short to long)"
    )
    for job in jobs:
        if job["phase"] == "done" and not args.all:
            continue
        for group in job["groups"] if args.all else job["groups"][-1:]:
            if group.get("run"):
                show(
                    job["name"],
                    group,
                    list(diagnostics(tuning.progress(group)[0])),
                    args.all,
                )
    if args.export:
        export(jobs, args.export, verify_snapshots=args.verify_snapshots)


if __name__ == "__main__":
    main()
