"""Keep the best confirmed checkpoint of every task in runs/best/<task>/.

    python scripts/update_best.py            # promote better candidates
    python scripts/update_best.py --table    # only print the current table

Candidates are `runs/final/<task>[_tag]/` directories holding a snapshot and the
`evaluations.jsonl` written by `scripts/evaluate_snapshots.py --seed S` with
episode seeds unseen during tuning. A candidate replaces the stored checkpoint
only when its confirmed success is higher. Each task directory holds
`checkpoint.msgpack`, a matching `config.yaml` (its evaluation section is the
best execution variant; usable with `scripts/evaluate.py`) and `result.json`.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

from omegaconf import OmegaConf

from craft.config import load_config, upgrade_saved_config
from craft.utils.checkpoint import read_checkpoint
from craft.utils.runs import file_hash, write_json

# Best method of Table 1 in "Three Steps at a Time" (arXiv 2608.30640), percent.
TABLE1 = {
    "cube_single_play": 81,
    "cube_single_noisy": 99,
    "cube_double_play": 40,
    "cube_double_noisy": 25,
    "cube_triple_play": 12,
    "cube_triple_noisy": 9,
    "cube_quadruple_play": 0,
    "cube_quadruple_noisy": 0,
    "puzzle_3x3_play": 95,
    "puzzle_3x3_noisy": 94,
    "puzzle_4x4_play": 62,
    "puzzle_4x4_noisy": 42,
    "puzzle_4x5_play": 19,
    "puzzle_4x5_noisy": 19,
    "puzzle_4x6_play": 16,
    "puzzle_4x6_noisy": 18,
    "scene_play": 54,
    "scene_noisy": 30,
}


def evaluation_settings(variant, episodes):
    weights, candidates, execution = variant.split(":")
    return {
        "episodes": episodes,
        "execution_length": int(execution),
        "latent": "sample" if weights.endswith("+sample") else "mean",
        "candidates": int(candidates),
    }


def candidates(root, task):
    for path in sorted(root.glob(f"{task}*")):
        rows = path / "evaluations.jsonl"
        if rows.is_file():
            rows = [json.loads(line) for line in rows.read_text().splitlines()]
            yield path, max(rows, key=lambda row: row["success"])


def promote(source, row, target):
    snapshot = next(source.glob("snapshot-*.msgpack"))
    config = upgrade_saved_config(
        json.loads(read_checkpoint(snapshot)["run_state"])["config"]
    )
    config["evaluation"].update(evaluation_settings(row["variant"], row["episodes"]))
    target.mkdir(parents=True, exist_ok=True)
    # The checkpoint is replaced atomically, then described.
    shutil.copy2(snapshot, target / ".checkpoint.tmp")
    os.replace(target / ".checkpoint.tmp", target / "checkpoint.msgpack")
    OmegaConf.save(config, target / "config.yaml")
    write_json(
        target / "result.json",
        {
            **row,
            "run": config["output_dir"],
            "candidate": source.name,
            "checkpoint_sha256": file_hash(target / "checkpoint.msgpack"),
        },
    )


def config_difference(task, saved):
    """Shipped agent/data settings that differ from the stored checkpoint's."""
    shipped = load_config(f"configs/experiment/{task}.yaml")
    ignored = {"workers", "prefetch_batches", "device_prefetch", "directory"}
    # Averaged weights are stored but not evaluated by any promoted variant.
    ignored.add("policy_ema")
    return {
        key: (shipped[section][key], saved[section][key])
        for section in ("agent", "data")
        for key in shipped[section]
        if key not in ignored and shipped[section][key] != saved[section][key]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("runs/final"))
    parser.add_argument("--best", type=Path, default=Path("runs/best"))
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    print(f"{'task':22s} {'ours':>5s} {'table1':>6s}  step  execution")
    for task, reference in TABLE1.items():
        target = args.best / task
        result = target / "result.json"
        current = json.loads(result.read_text()) if result.is_file() else None
        found = [] if args.table else list(candidates(args.candidates, task))
        note = ""
        if found:
            source, row = max(found, key=lambda item: item[1]["success"])
            if current is None or row["success"] > current["success"]:
                promote(source, row, target)
                current, note = json.loads(result.read_text()), "  updated"
        if current is None:
            print(f"{task:22s}     - {reference:6d}")
            continue
        print(
            f"{task:22s} {100 * current['success']:5.1f} {reference:6d}  "
            f"{current['step'] // 1000}k  {current['variant']}{note}"
        )
        saved = upgrade_saved_config(
            OmegaConf.to_container(OmegaConf.load(target / "config.yaml"))
        )
        difference = config_difference(task, saved)
        if difference:
            print(f"    shipped config differs (shipped, stored): {difference}")


if __name__ == "__main__":
    main()
