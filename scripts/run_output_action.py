"""Run configs/cvae_action or configs/craft_action, with one training process per selected GPU."""

import argparse
import os
import signal
import subprocess
import sys
from collections import deque
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic, sleep

from craft.config import load_config


def run_queue(configs, gpus, log_dir):
    pending = deque(configs)
    running = {}
    failed = []
    try:
        while pending or running:
            for gpu, (process, config, started) in list(running.items()):
                status = process.poll()
                if status is None:
                    continue
                del running[gpu]
                elapsed = monotonic() - started
                print(f"GPU {gpu}  {config.stem}  exit={status}  wall={elapsed:.1f}s")
                if status:
                    failed.append(config.stem)

            for gpu in gpus:
                if gpu in running or not pending:
                    continue
                config = pending.popleft()
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": gpu,
                    "JAX_PLATFORMS": "cuda",
                    "WANDB_MODE": os.environ.get("WANDB_MODE", "offline"),
                }
                log_path = log_dir / f"{config.stem}.log"
                print(f"GPU {gpu}  {config.stem}  log={log_path}", flush=True)
                with log_path.open("x") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "scripts/train.py",
                            "--config",
                            str(config),
                        ],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                running[gpu] = (process, config, monotonic())

            if running:
                sleep(1)
    finally:
        # Let the CRAFT trainer handle SIGINT and save its interrupted checkpoint.
        for process, _, _ in running.values():
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        for process, _, _ in running.values():
            process.wait()

    if failed:
        print(f"Failed runs: {', '.join(failed)}. Logs: {log_dir}", file=sys.stderr)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpus",
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"),
        help="comma-separated GPU IDs, such as 0 or 0,1",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="validate configs and print queue order"
    )
    parser.add_argument("--method", choices=("craft", "cvae"), default="craft")
    args = parser.parse_args()
    folder = "cvae_action" if args.method == "cvae" else "craft_action"
    gpus = [gpu.strip() for gpu in args.gpus.split(",")]
    if not all(gpus) or len(set(gpus)) != len(gpus) or "-1" in gpus:
        parser.error("--gpus requires distinct GPU IDs")

    os.chdir(Path(__file__).resolve().parent.parent)
    queue = []
    for path in sorted((Path("configs") / folder).glob("*.yaml")):
        config = load_config(path)
        if (config["agent"]["method"], config["agent"].get("actor_output")) != (
            args.method,
            "action",
        ):
            parser.error(f"{path} must use {args.method} with actor_output=action")
        steps = sum(stage["steps"] for stage in config["train"]["stages"])
        queue.append((steps, path))
    if not queue:
        parser.error(f"no configs found under configs/{folder}")
    queue.sort(key=lambda job: -job[0])

    if args.dry_run:
        print(f"GPU IDs: {', '.join(gpus)} (one run per GPU)")
        print(f"W&B mode: {os.environ.get('WANDB_MODE', 'offline')}")
        for steps, path in queue:
            print(f"{steps:>9,} steps  {path}")
        return 0

    log_root = Path("runs") / (
        "cvae_action" if args.method == "cvae" else "output_action_1m"
    )
    log_root.mkdir(parents=True, exist_ok=True)
    log_dir = Path(mkdtemp(prefix="launcher-", dir=log_root))
    try:
        return run_queue([path for _, path in queue], gpus, log_dir)
    except KeyboardInterrupt:
        print(f"Queue interrupted. Logs: {log_dir}", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
