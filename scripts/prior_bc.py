"""Train one CRAFT representation, then three deterministic actors on it."""

import argparse
from copy import deepcopy
from pathlib import Path

from craft.config import load_config, validate_config
from craft.experiments import action_prior_metadata, run_experiment
from craft.utils.checkpoint import read_checkpoint
from craft.utils.runs import file_hash

CONFIG = "configs/ablation/cube_double_play_prior_bc.yaml"
PRIOR = "runs/prior_ablation/cube_double_play-20261220T014028Z-00b6d517/snapshot-450000.msgpack"
ARMS = {
    "A": ("data", 1.0),
    "B": ("prior_mean", 1.0),
    "C": ("prior_variance", 0.009),
}


def actor_configs(base, prior):
    configs = {}
    for arm, (target, weight) in ARMS.items():
        config = deepcopy(base)
        config["output_dir"] += f"-{arm}-s{base['seed']}"
        config["agent"].update(bc_target=target, bc_weight=weight)
        config["train"].update(
            stages=[{"name": "actor", "steps": 300000}], eval_interval=50000
        )
        if target != "data":
            config["init"]["prior_checkpoint"] = str(prior)
        validate_config(config)
        configs[arm] = config
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=Path(PRIOR))
    parser.add_argument(
        "--representation", type=Path, help="Reuse an existing CRAFT checkpoint"
    )
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    args = parser.parse_args()
    base = load_config(CONFIG)
    configs = actor_configs(base, args.prior.resolve())
    if any(arm != "A" for arm in args.arms):
        prior = action_prior_metadata(read_checkpoint(args.prior), configs["B"])
    representation = args.representation
    if representation is None:
        base["output_dir"] += "-representation"
        representation = run_experiment(base) / "checkpoint.msgpack"
    representation_hash = file_hash(representation)
    print(f"Shared CRAFT checkpoint {representation}", flush=True)
    for arm in args.arms:
        config = configs[arm]
        if file_hash(representation) != representation_hash or (
            arm != "A" and file_hash(args.prior) != prior["sha256"]
        ):
            raise ValueError("A shared checkpoint changed during the comparison")
        config["init"]["checkpoint"] = str(representation.resolve())
        session = run_experiment(config)
        print(f"{arm} saved to {session}", flush=True)


if __name__ == "__main__":
    main()
