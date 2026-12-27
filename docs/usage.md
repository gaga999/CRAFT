# Usage

## GPU (NVIDIA Linux)

```bash
uv sync --locked --extra cuda
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda \
  uv run --extra cuda craft --config configs/experiment/cube_single_noisy.yaml
```

`CUDA_VISIBLE_DEVICES` selects the GPU (one run uses one device). JAX
preallocates 75% of GPU memory at startup; to share a GPU between runs, prefix
one of these [memory options](https://docs.jax.dev/en/latest/gpu_memory_allocation.html):

| Variable | Effect |
| --- | --- |
| `XLA_PYTHON_CLIENT_MEM_FRACTION=.25` | preallocate this fraction instead of `.75` |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | no preallocation; grow on demand (may fragment) |
| `XLA_PYTHON_CLIENT_ALLOCATOR=platform` | allocate/free exactly as needed; slow, for debugging |

```bash
CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_MEM_FRACTION=.25 \
  uv run --extra cuda craft --config configs/experiment/puzzle_3x3_noisy.yaml
```

## Stages and initialization

`train.stages` is a list of `representation` (encoder, heads, decoder),
`actor` (actor only, representation fixed) and `joint` (both, each with its own
objective from pre-update parameters). Task configs use one `joint` stage;
`smoke.yaml` runs all three in order as an example.

`init.checkpoint` starts a NEW run from another run's parameters:

```bash
uv run craft --config configs/experiment/cube_single_noisy.yaml \
  init.checkpoint=runs/<source-run>/checkpoint.msgpack "init.modules=[representation]" \
  "train.stages=[{name: actor, steps: 300000}]"
```

Only the listed modules' parameters are copied; optimizers, step and the data
sampler start fresh. The source must come from the same dataset and dimensions,
and its path, SHA-256, modules and step are recorded in `metadata.json`.
`actor` is only copied between runs with the same `actor_output`.

For `method: cvae`, `representation` also trains the prior. With `actor_init: prior`
the actor copies the prior before its first update. `init.modules` may also list
`prior`; modules never transfer between methods.

## Outputs and resume

`output_dir` is a **prefix**, e.g. `runs/cube_single_noisy-<UTC>-<UUID>`. The
resolved path is printed and saved in config/checkpoint. Use the printed
directory to resume or evaluate:

```bash
RUN_DIR="runs/your-printed-run-directory"
uv run craft --config "$RUN_DIR/config.yaml" --restore "$RUN_DIR/checkpoint.msgpack"
uv run python scripts/evaluate.py --config "$RUN_DIR/config.yaml" \
  --restore "$RUN_DIR/checkpoint.msgpack" --evaluation-seed 777 evaluation.episodes=20
```

`--evaluation-seed` sets the episode and policy RNGs for standalone rollouts.
It defaults to the training seed. The evaluation session records the effective
seed in `metadata.json` and keeps the original training seed in `config.yaml`.

Resume creates a new session under the original run; evaluation writes outside
it. Original metadata/metrics remain immutable. Checkpoint **v6** stores every
agent module and optimizer (CVAE: also prior, alpha and the actor-copied flag),
RNG, sampler and schedule state; older checkpoints are
rejected. Code changes on resume require `--allow-code-change`. Data prefetch
settings may change on resume. Ctrl-C saves the latest accepted update.

## Sweeps and best checkpoints

```bash
# jobs.txt: one `<name> <config> [key=value ...]` per line; runs are vmapped.
CUDA_VISIBLE_DEVICES=0 uv run --extra cuda python scripts/sweep.py jobs.txt \
  --out runs/sweep/r1 --steps 300000            # add --resume to continue
JAX_PLATFORMS=cpu uv run python scripts/evaluate_snapshots.py runs/sweep/r1 \
  --variants raw:1:5,raw+sample:1:5,raw:8:5@puzzle
uv run python scripts/update_best.py --table    # promoted runs vs Table 1
uv run python scripts/evaluate.py --config runs/best/scene_noisy/config.yaml \
  --restore runs/best/scene_noisy/checkpoint.msgpack
```

`update_best.py` promotes the best confirmed candidate of each task from `runs/final`
to `runs/best/<task>`; both are local run data.

## Diagnosis

`scripts/diagnose.py` separates execution failures from planning failures by giving
the policy oracle single-step goals.

## Actor BC 2x2 ablation

A small check that crosses `actor_output` (action | latent) with `bc_space`
(action | latent). All four cells (A-D) share one frozen pretrained
representation and train a fresh actor each
([config](../configs/ablation/cube_single_noisy_actor_bc.yaml),
[design](method.md#actor-bc-2x2-ablation)).

```bash
uv run --extra cuda python scripts/actor_bc_2x2.py launch --gpus 0 1 2 3
uv run python scripts/actor_bc_2x2.py summarize
```

Pass extra overrides after `--`, and use `--tag` to give each sweep its own
run names, e.g. BC only: `--tag bconly -- agent.guidance=none`. Run
`scripts/actor_bc_2x2.py {launch,summarize} --help` for the other flags.

Follow-ups (one seed, one run per command; see
[design](method.md#actor-bc-2x2-ablation)): BC-weight sweeps for cells A and B,
and the encoder-decoder round trip for cell B.

```bash
L="uv run --extra cuda python scripts/actor_bc_2x2.py launch --gpus 0"
$L --variants A --tag bcw3 -- agent.bc_weight=3.0     # also bcw10, bcw30
$L --variants B --tag bcw0.3 -- agent.bc_weight=0.3   # also bcw3, bcw10
$L --variants B --tag recon -- agent.action_execution=reconstructed
```

## Throughput

Each NNX transform call costs milliseconds of host-side graph traversal, which
can exceed this model's device time. Training therefore scans up to
gcd(log, eval, save intervals) ≤ 100 updates per dispatch as a pure function
of the split state; a nonfinite step rejects the whole chunk on the host, so
no per-step state copy is kept. Evaluation snapshots the policy once into a
`jax.jit` of explicit state, cached per graph so rollouts never rehash it. `time/data_wait_seconds` and
`time/update_seconds` are per-step averages over the chunk.

Datasets stay in host RAM in OGBench's compact layout; `data.workers` threads
prepare up to `data.prefetch_batches` CPU batches and `data.device_prefetch`
update calls of device batches (each up to 100 batches). Set `data.workers=0` for synchronous preparation.
