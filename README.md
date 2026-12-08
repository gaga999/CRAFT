# CRAFT FQL-policy POC

**Contrastive Representation for Action Flow and Temporal Abstraction**

A Flax NNX proof of concept that generates action chunks in a CRL-shaped
latent space. The CRL state-action encoder produces a per-action latent that
both feeds the contrastive head and decodes back to the chunk. The policy is
[flow Q-learning](https://arxiv.org/abs/2502.02538) (FQL) in that latent: a BC
flow models the data latents, and a one-step actor is distilled from it while
being guided by the critic score. Standard vector-state,
continuous-action OGBench is supported. This is an experimental method, not a
validated learning result.

## Run

```bash
uv sync --locked
# Each invocation appends a UTC timestamp and UUID to output_dir automatically.
CUDA_VISIBLE_DEVICES=0 uv run craft --config configs/experiment/puzzle_3x3_noisy.yaml
uv run craft --config configs/experiment/smoke.yaml   # plumbing check
uv run python -m unittest discover -s tests -v
uv run ruff check .
```

`--steps N` limits additional updates without changing the saved schedule.
`--dry-run` validates/prints settings. OGBench downloads data on first use.
Shipped real-task configs log to W&B (`WANDB_MODE=offline` for local runs,
`logging.backend=console` to disable).
The W&B display name defaults to the session directory name; set it with
`--name` or `logging.name` to find ablations by name:

```bash
uv run craft --config configs/experiment/cube_double_play.yaml --name fql-alpha3 agent.distill_weight=3.0
```

### GPU (NVIDIA Linux)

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

| Config | Dataset | Role | Steps |
| --- | --- | --- | --- |
| `smoke.yaml` | synthetic | plumbing only | 3 |
| `pointmaze_medium.yaml` | `pointmaze-medium-navigate-v0` | easy sanity task | 300k |
| `cube_single_noisy.yaml` | `cube-single-noisy-v0` | main task | 1M |
| `puzzle_3x3_noisy.yaml` | `puzzle-3x3-noisy-v0` | puzzle task | 1M |
| `cube_double_play.yaml` | `cube-double-play-v0` | hard task | 1M |
| `antmaze_{medium,large,giant}_navigate.yaml` | `antmaze-*-navigate-v0` | long-horizon locomotion (CRL-favourable) | 1M |
| `humanoidmaze_{medium,large,giant}_navigate.yaml` | `humanoidmaze-*-navigate-v0` | high-dimensional locomotion (CRL-favourable) | 1M |
| `antsoccer_arena_navigate.yaml` | `antsoccer-arena-navigate-v0` | two-phase locomotion (reach ball, carry it) | 1M |

Settings and their evidence are in [method details](docs/method.md); the
locomotion settings and what to sweep if a run fails are in
[locomotion configs](docs/method.md#locomotion-configs).

## Architecture

```text
(s, a_1..a_H) -> token Mixer -> action tokens -> Linear -> LayerNorm -> z [H, Z]
s -> state encoder -> e_s;   phi = head([flatten(z); e_s]);   psi = goal_encoder(g)
z~ = LN(z + sigma*eps)   (one sample, read by BOTH the head and the decoder)
critic logit: cosine  t * unit(phi).unit(psi) + b, t <= max_scale
              dot     phi.psi / sqrt(D) + b      (no normalization, no temperature)
reconstruction: decoder(s, z~) -> A
FQL policy (c = [sg psi(g), sg e_s(s)] per actor_inputs; eps, x_0 ~ N(0, I) [H, Z])
flow:    v(s, g, c, x_t, t),  x_t = (1-t) x_0 + t y,  y = sg(z);  loss mean |v - (y - x_0)|^2
teacher: LN(Euler_{flow_steps}(v, eps))                      (no gradient)
actor:   z_hat = LN(mu(s, g, c, eps)) -> decoder -> A_hat
actor loss: -score(s, E(s, A_hat), g) / sg(mean|score|) + distill_weight * mean |z_hat - teacher|^2
actor_output: action   (ablation; representation and decoder training unchanged)
y = A [H, A]; teacher = clip(Euler(...)); A_hat = clip(mu); distillation on unclipped mu (FQL)
inference: decoder(s, LN(mu(s, g, c, eps))), eps ~ N(0, I) from the evaluation key
```

`score` is the logit without `b`, computed with the true state. With the default
`guidance: reencoded` the actor is scored on the latent of the chunk it would
execute; `guidance: latent` scores `z_hat` directly (exploitable, kept as an
ablation). Representation (CRL + `reconstruction_weight` x reconstruction,
AdamW with `weight_decay` on weight matrices), flow and actor
(`actor_learning_rate`, `actor_weight_decay`) have separate optimizers; the
actor differentiates through fixed representation weights, and both policy
networks read detached representation features. See [contracts](docs/interfaces.md) and [method decisions](docs/method.md).

### Options

| Key | Values | Effect |
| --- | --- | --- |
| `<component>_width`, `<component>_depth` | component: `action_encoder`, `state_encoder`, `goal_encoder`, `head`, `decoder` | Capacity per component (`decoder_width`; `action_encoder_depth` is Mixer blocks; others are MLP hidden layers). Defaults reproduce the earlier shared-width model |
| `similarity` | `cosine` (default), `dot` | Critic logit form; `max_scale` applies to `cosine` only |
| `contrastive_loss` | `balanced_binary_nce` (default), `binary_nce`, `infonce` | Critic objective. Balanced: `0.5 * (mean positive + mean negative)` sigmoid loss, bias initialized at 0. `binary_nce` sums the B-1 negatives per anchor (bias `-log(B-1)`); runs saved before this option load as `binary_nce` |
| `contrastive_symmetric` | `false` (default), `true` | Also apply the loss over goals (logits transposed) and average |
| `actor_inputs` | subset of `goal_embedding`, `state_embedding` | Extra detached flow/actor inputs `psi(g)` and `e_s(s)` |
| `actor_output` | `latent` (default), `action` | Flow and actor work on `z` for the decoder, or on the action chunk directly (requires `guidance: reencoded`). See [actor-output ablation](#actor-output-ablation) |
| `actor_width`, `actor_depth` | 512, 4 | Size of the flow and of the actor (each; FQL default) |
| `distill_weight` | float >= 0 (1; 3 for antsoccer) | FQL `alpha`: distillation weight against the normalized Q term |
| `flow_steps` | int (10) | Euler steps of the teacher and of the flow policy (FQL default) |
| `evaluation.policy` | `actor` (default), `flow` | Evaluate the one-step actor, or the BC flow it distills (a BC baseline from the same run) |

## Stages and initialization

`train.stages` is a list of `representation` (encoder, heads, decoder),
`actor` (flow and actor, representation fixed) and `joint` (all, each with its
own objective from pre-update parameters). Task configs train everything from
scratch in one `joint` stage, without any checkpoint;
`smoke.yaml` runs all three in order as an example.

`init.checkpoint` starts a NEW run from another run's parameters:

```bash
uv run craft --config configs/experiment/cube_single_noisy.yaml \
  init.checkpoint=runs/<source-run>/checkpoint.msgpack "init.modules=[representation]" \
  "train.stages=[{name: actor, steps: 300000}]"
```

`init.modules` is a subset of `representation`, `flow`, `actor`. Only the
listed modules' parameters are copied; optimizers, step and the data sampler
start fresh. The source must come from the same dataset and dimensions, and its
path, SHA-256, modules and step are recorded in `metadata.json`. `flow` and
`actor` are only copied between runs with the same `actor_output` and
`actor_inputs`. A v6 checkpoint (the `zgen` deterministic actor) can initialize
`representation` only, which gives the cleanest comparison: both policies on
one frozen representation.

## Actor-output ablation

`agent.actor_output=action` changes only the space of the flow and the actor
(Q-chunking-style FQL on the action chunk). Representation training never reads the actor, so with the same seed
both modes initialize and train the representation identically (up to XLA
rounding). Confounds that remain are listed in
[method details](docs/method.md#actor-output-ablation).

```bash
# Paired joint runs (repeat per seed).
for output in latent action; do
  CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda uv run --extra cuda craft \
    --config configs/experiment/cube_single_noisy.yaml \
    --name actor-$output-s0 seed=0 agent.actor_output=$output \
    output_dir=runs/cube_single_noisy-actor_$output-s0
done
# Strict control: both actors on ONE frozen representation.
REP="runs/<joint-run>/checkpoint.msgpack"
for output in latent action; do
  CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda uv run --extra cuda craft \
    --config configs/experiment/cube_single_noisy.yaml \
    --name frozen-actor-$output agent.actor_output=$output \
    output_dir=runs/cube_single_noisy-frozen_actor_$output \
    init.checkpoint="$REP" "init.modules=[representation]" \
    "train.stages=[{name: actor, steps: 300000}]"
done
```

Compare `evaluation/overall_success`, `actor/score_gain_val`,
`actor/action_mse_rel_val`, `actor/goal_sensitivity_val` and
`balance/q_to_distill_val`; `flow/loss_*` and `actor/distill_*` are in latent
units for one mode and action units for the other.

## Metrics

Names are `<component>/<name>_<split>`: each W&B section is one component, and
`_train` (training batch, noisy latents) sits next to `_val` (official
validation split, clean latents, computed at each log step).

| Component | Metric | Diagnoses | Problem when |
| --- | --- | --- | --- |
| critic | `loss_train` / `loss_val` | Generalization | gap widens: overfitting |
| | `scale_train` (cosine) | Temperature | pinned at `max_scale` |
| | `top1_val`, `logit_positive_val`, `logit_negative_val` | Ranking and calibration on the training goal distribution | positives drift down while train improves |
| | `auc_<k>_val` (k = 5, 20, 50, 100, 200, 500, 1000) | Effective horizon: true state k steps ahead vs other samples' goals | near 0.5 at the distances tasks need |
| | `action_effect_val`, `state_effect_val`, `action_to_state_effect_val` | Change of `phi` when actions or states are swapped | action effect near 0: critic ignores actions |
| | `phi_norm_val`, `psi_norm_val` | Unnormalized embedding norms (confidence under `dot`) | growing without bound |
| decoder | `rec_train` / `rec_val`, `rec_first_val` | Reconstruction (whole chunk, executed first step) | high |
| | `rec_noisy_val` | Robustness at the training noise level | far above `rec_val` |
| | `rec_shuffled_val` | Decoder uses `z` | close to `rec_val` |
| latent | `batch_std_val` | Spread of `z` across samples | near 0: collapse |
| flow | `loss_train` / `loss_val` | Flow matching (BC) | gap widens or no decrease |
| | `score_gain_val`, `action_mse_rel_val`, `goal_sensitivity_val` | The BC teacher, as the actor rows below | goal sensitivity near 0: goal-blind BC |
| actor | `q_loss_train`, `distill_train` / `distill_val` | Loss terms; distance from the teacher (same noise) | distill growing: actor left the teacher |
| | `score_gain_train`, `score_gain_val` | Executed chunk vs dataset chunk under the critic | <= 0: guidance gives nothing |
| | `score_over_flow_val` | Actor vs its teacher under the critic (same noise) | <= 0: guidance adds nothing to BC |
| | `score_data_val` | Level of dataset scores | reference for the two above |
| | `exploit_gap_val` (latent output) | Latent scored above its executed chunk | large: latent exploitation |
| | `action_mse_rel_val` | Actor-vs-data action MSE / data action variance | > 1: out of distribution |
| | `latent_mse_val`, `cycle_mse_val` (latent output) | Distance from data latents; off the encoder's image | cycle large: decoder input unlike training |
| | `goal_sensitivity_val` | Action change when goals are swapped / data variance | near 0: actor ignores the goal |
| | `noise_sensitivity_val` | Action change between two noise draws / data variance | near 0: deterministic actor |
| balance | `grad_norm_{representation,flow,actor}_train` | Pre-clip gradient norms | spikes or clipping |
| | `crl_to_rec_val`, `q_to_distill_val` | Gradient ratio of each two-term objective (distillation weighted) | one term dominates |
| evaluation | `<task>/success`, `overall_success` | Task success | |

`time/` holds per-step data wait and update time.

## Throughput

Each NNX transform call costs milliseconds of host-side graph traversal, which
can exceed this model's device time. Training therefore scans up to
gcd(log, eval, save intervals) ≤ 100 updates per dispatch as a pure function
of the split state; a nonfinite step rejects the whole chunk on the host, so
no per-step state copy is kept. Evaluation snapshots the policy once into a
`jax.jit` of explicit state. `time/data_wait_seconds` and
`time/update_seconds` are per-step averages over the chunk.

Datasets stay in host RAM in OGBench's compact layout; `data.workers` threads
prepare up to `data.prefetch_batches` CPU batches and `data.device_prefetch`
device batches. Set `data.workers=0` for synchronous preparation.

## Outputs and resume

`output_dir` is a **prefix**, e.g. `runs/cube_single_noisy-<UTC>-<UUID>`. The
resolved path is printed and saved in config/checkpoint. Use the printed
directory to resume or evaluate:

```bash
RUN_DIR="runs/your-printed-run-directory"
uv run craft --config "$RUN_DIR/config.yaml" --restore "$RUN_DIR/checkpoint.msgpack"
uv run python scripts/evaluate.py --config "$RUN_DIR/config.yaml" \
  --restore "$RUN_DIR/checkpoint.msgpack" evaluation.episodes=20
```

Resume creates a new session under the original run; evaluation writes outside
it. Original metadata/metrics remain immutable. Checkpoint **v7** stores the
representation, flow, actor, their optimizers, RNG, sampler and schedule state;
older checkpoints are rejected (v6 can only initialize a representation).
`scripts/evaluate.py ... evaluation.policy=flow` evaluates the BC flow. Code changes on resume require `--allow-code-change`. Data prefetch
settings may change on resume. Ctrl-C saves the latest accepted update.

| Directory/file (under `src/craft/`) | Responsibility |
| --- | --- |
| `models/tokens.py`, `models/representation.py`, `models/flow.py` | Token Mixer, representation, decoder; FQL flow and one-step actor |
| `agents/craft.py`, `losses/` | Gradient ownership, stages, optimizers, diagnostics |
| `policies/`, `evaluators/` | Inference composition and task rollouts |
| `config.py`, `experiments.py`, `cli.py` | Strict settings, assembly, initialization, entry points |
| `data/`, `envs/`, `trainers/`, `utils/` | Sampling, OGBench, scheduling, RNG/session/checkpoint services |
