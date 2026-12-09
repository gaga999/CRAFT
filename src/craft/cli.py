"""Thin configuration/command entry point: `craft --config <yaml>`.

The YAML `mode` selects the runner: `offline` (default; OGBench datasets,
craft.experiments) or `online` (JaxGCRL environments, craft.experiments_online,
with `method: craft | crl`).
"""

import argparse

from omegaconf import OmegaConf

from craft.config import load_experiment, validate_experiment


def run(evaluate=False):
    parser = argparse.ArgumentParser(
        description="CRAFT: offline (OGBench) or online (JaxGCRL) runs, selected by the config's mode"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--restore", help="Checkpoint to resume (or to --evaluate)")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        default=evaluate,
        help="Evaluate --restore into a new session outside its run",
    )
    parser.add_argument(
        "--steps",
        type=int,
        help="Maximum additional work for this invocation: updates (offline) or "
        "environment steps, rounded up to whole rollouts (online)",
    )
    parser.add_argument(
        "--output-dir", help="Fresh output directory for standalone evaluation"
    )
    parser.add_argument("--allow-code-change", action="store_true")
    parser.add_argument(
        "--name", help="W&B run display name (same as logging.name=...)"
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config = load_experiment(args.config, args.overrides)
    if args.name is not None:
        # Set after parsing so names like "0.1" or "a=b" stay literal strings.
        config["logging"]["name"] = args.name
        validate_experiment(config)
    online = config["mode"] == "online"
    if args.dry_run:
        print(OmegaConf.to_yaml(config))
        if online:
            from craft.config import online_schedule

            print(OmegaConf.to_yaml({"schedule": online_schedule(config)}))
        return
    options = {
        "checkpoint": args.restore,
        "evaluate": args.evaluate,
        "destination": args.output_dir,
        "allow_code_change": args.allow_code_change,
    }
    if online:
        from craft.experiments_online import run_online

        session = run_online(config, max_env_steps=args.steps, **options)
    else:
        from craft.experiments import run_experiment

        session = run_experiment(config, max_steps=args.steps, **options)
    print(f"Session saved to {session}")


def train_main():
    run()


def evaluate_main():
    run(evaluate=True)
