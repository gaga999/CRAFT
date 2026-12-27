# CRAFT latent-actor POC

**Contrastive Representation for Action Flow and Temporal Abstraction**

A Flax NNX proof of concept that generates action chunks in a CRL-shaped
latent space. The CRL state-action encoder produces a per-action latent that
both feeds the contrastive head and decodes back to the chunk; an actor
generates that latent and is guided by the critic score. Standard vector-state,
continuous-action OGBench is supported. This is an experimental method, not a
validated learning result.

## Run

> `configs/experiment` uses the [latent CVAE](#cvae-baseline).
> See [actor-output ablation](#actor-output-ablation) for paired action
> configs. CRAFT-only overrides such as `agent.bc_weighting` require
> `method: craft`.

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
uv run craft --config configs/output_action/cube_double_play.yaml --name awbc-actor agent.bc_weighting=advantage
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
| `cube_single_noisy.yaml` | `cube-single-noisy-v0` | main task | 300k |
| `puzzle_3x3_noisy.yaml` | `puzzle-3x3-noisy-v0` | puzzle task | 300k |
| `cube_double_play.yaml` | `cube-double-play-v0` | hard task | 300k |
| `{cube_single,cube_double,scene,puzzle_3x3,puzzle_4x4}_{play,noisy}.yaml` | matching `*-{play,noisy}-v0` | manipulation | 100k-600k |
| `{cube_triple,cube_quadruple,puzzle_4x5,puzzle_4x6}_{play,noisy}.yaml` | matching `*-{play,noisy}-v0` (1000-step episodes) | long-horizon manipulation | 400k-600k |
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
actor: (s, g[, sg psi(g), sg e_s(s)]) -> MLP -> LayerNorm -> z_hat -> decoder -> A_hat
actor loss: -score(s, E(s, A_hat), g) / sg(mean|score|) + bc_weight * mean_i w_i |z_hat_i - sg(z_i)|^2
actor_output: action   (ablation; representation and decoder training unchanged)
actor: (s, g[, sg psi(g), sg e_s(s)]) -> MLP -> tanh -> A_hat [H, A]
actor loss: -score(s, E(s, A_hat), g) / sg(mean|score|) + bc_weight * mean_i w_i |A_hat_i - A_i|^2
bc_space: BC in the other space instead: |D(s, z_hat) - A|^2 or |E(s, A_hat) - sg(z)|^2
```

`score` is the logit without `b`, computed with the true state. With the default
`guidance: reencoded` the actor is scored on the latent of the chunk it would
execute; `guidance: latent` scores `z_hat` directly (exploitable, kept as an
ablation). Representation weights (CRL + `reconstruction_weight` x
reconstruction, AdamW with `weight_decay` on weight matrices) and actor weights
(`actor_weight_decay`) have separate optimizers; the actor differentiates
through fixed representation weights and reads detached representation
features. See [contracts](docs/interfaces.md) and [method decisions](docs/method.md).

### Options

| Key | Values | Effect |
| --- | --- | --- |
| `<component>_width`, `<component>_depth` | component: `action_encoder`, `state_encoder`, `goal_encoder`, `head`, `decoder`, `actor` | Capacity per component (`decoder_width`; `action_encoder_depth` is Mixer blocks; others are MLP hidden layers). Defaults reproduce the earlier shared-width model |
| `similarity` | `cosine` (default), `dot` | Critic logit form; `max_scale` applies to `cosine` only |
| `contrastive_loss` | `balanced_binary_nce` (default), `binary_nce`, `infonce` | Critic objective. Balanced: `0.5 * (mean positive + mean negative)` sigmoid loss, bias initialized at 0. `binary_nce` sums the B-1 negatives per anchor (bias `-log(B-1)`); runs saved before this option load as `binary_nce` |
| `contrastive_symmetric` | `false` (default), `true` | Also apply the loss over goals (logits transposed) and average |
| `actor_inputs` | subset of `goal_embedding`, `state_embedding` | Extra detached actor inputs `psi(g)` and `e_s(s)` |
| `guidance` | `reencoded` (default), `latent`, `none` | Critic term: score of the re-encoded executed chunk, of `z_hat` itself (exploitable ablation), or none (BC only; the score is a metric under stop-gradient; needs `bc_weighting: none`) |
| `actor_output` | `latent` (default), `action` | Actor generates `z_hat` for the decoder, or the tanh action chunk directly (BC on dataset chunks; not with `guidance: latent`). See [actor-output ablation](#actor-output-ablation) |
| `bc_space` | `output` (default), `action`, `latent` | BC on the executed chunk vs the dataset chunk (`action`), or on the actor latent (`z_hat`, or `E(s, A_hat)` for the action output) vs the dataset latent (`latent`); `output` is the actor's own space. See [BC-space ablation](#actor-bc-2x2-ablation) |
| `action_execution` | `direct` (default), `reconstructed` | Action output only: execute `A_hat`, or its reconstruction `D(s, E(s, A_hat))` in training (critic score `E(s, D(s, E(s, A_hat)))`, action-space BC) and evaluation alike; latent BC stays on `E(s, A_hat)`. See [round-trip analysis](analysis/action_roundtrip/report.md) |
| `bc_normalization` | `none` (default), `variance` | Divide BC by the batch data variance of its target space, so `bc_weight` means the same in both spaces |
| `bc_weighting` | `none` (default), `advantage` | Per-sample BC weight `w = min(exp(advantage_beta * A), advantage_max_weight)`, `A = (score(s, z_data, g) - baseline) / sg(mean abs score)` |
| `advantage_baseline` | `actor` (default), `batch` | `actor`: the actor's own guided score per sample. `batch`: the batch-mean dataset score, which mixes states and goals and so also favours easy goals |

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

## Actor-output ablation

Pair each latent CVAE in `configs/experiment` with the same filename in
[`configs/cvae_action`](configs/cvae_action). These seven pairs share data,
training budgets, per-dimension KL targets and evaluation settings.
Eight latent configs (noisy double cube, scene, 3x3 play and several larger puzzles) were
retuned after these pairs were run, so those pairs now also differ in budget or goal options. The
direct actor matches the latent actor plus decoder within 0.22% by parameter
count for single-candidate inference. The prior shares the actor architecture,
so training capacity also changes. Ranking multiple candidates uses the critic.

```bash
# One pair. Each command starts a separate run.
.venv/bin/python scripts/train.py --config configs/experiment/puzzle_3x3_noisy.yaml
.venv/bin/python scripts/train.py --config configs/cvae_action/puzzle_3x3_noisy.yaml

# Validate the seven direct-action runs. Remove --dry-run to train.
.venv/bin/python scripts/run_output_action.py --method cvae --gpus 0,1 --dry-run
```

With `agent.method=cvae`, `agent.actor_output=action` puts both the actor and
the BC prior in pre-tanh action coordinates. The default remains `latent`.
Only the representation can be transferred across output spaces. Train the
new prior before or alongside the actor. Compare rollout success, action
MSE, score gain, `actor/kl_train` and `balance/q_to_kl_val`. See
[likelihood and evaluation](docs/method.md#direct-action-cvae).

The [selected direct-action configs](configs/cvae_action_tuned) keep the 1M
schedule used in the separate tuning study. Use the `--steps` value in each
file's header to reproduce its selected checkpoint. See the
[fresh scores and reproduction commands](docs/cvae_action_tuning.md).
Chunks of 10, 25 and 50 actions are compared in the
[chunk-length ablation](docs/action_chunk_length_ablation.md), with one config
per task in [`configs/action_chunk_length`](configs/action_chunk_length).

The earlier `configs/output_action` runs use `method: craft`, a deterministic
actor and action MSE. The launcher selects them by default.

For `method: craft`, also compare `balance/q_to_bc_val`; `actor/bc_action_*` and
`actor/bc_latent_*` are both logged in every mode. The strict control, both actors on
one frozen representation, is the [2x2 ablation](#actor-bc-2x2-ablation) (cells A and D).

## Actor BC 2x2 ablation

A small check that crosses `actor_output` (action | latent) with `bc_space`
(action | latent). All four cells (A-D) share one frozen pretrained
representation and train a fresh actor each
([config](configs/ablation/cube_single_noisy_actor_bc.yaml),
[design](docs/method.md#actor-bc-2x2-ablation)).

```bash
uv run --extra cuda python scripts/actor_bc_2x2.py launch --gpus 0 1 2 3
uv run python scripts/actor_bc_2x2.py summarize
```

Pass extra overrides after `--`, and use `--tag` to give each sweep its own
run names, e.g. BC only: `--tag bconly -- agent.guidance=none`. Run
`scripts/actor_bc_2x2.py {launch,summarize} --help` for the other flags.

Follow-ups (one seed, one run per command; see
[design](docs/method.md#actor-bc-2x2-ablation)): BC-weight sweeps for cells A and B,
and the encoder-decoder round trip for cell B
([analysis](analysis/action_roundtrip/report.md)).

```bash
L="uv run --extra cuda python scripts/actor_bc_2x2.py launch --gpus 0"
$L --variants A --tag bcw3 -- agent.bc_weight=3.0     # also bcw10, bcw30
$L --variants B --tag bcw0.3 -- agent.bc_weight=0.3   # also bcw3, bcw10
$L --variants B --tag recon -- agent.action_execution=reconstructed
```

## CVAE baseline

`agent.method: cvae` ([agents/cvae.py](src/craft/agents/cvae.py)) is a
goal-conditioned CVAE on the same CRL representation, with a BC prior and a
separately guided actor (SPiRL-style). The latent manipulation configs are tuned per task
([findings](docs/method.md#manipulation-tuning)); the others keep their CRAFT
representation, data and schedule settings.

```text
posterior q(z|s,A): CRL backbone -> (mu_q, log std_q) per token   (never sees g)
critic:   phi = head([mu_q; e_s]),  psi = goal_encoder(g)
decoder:  D(s, z),  z ~ q
prior p(z|s,g):  BC policy, trained only by KL(sg q || p)
actor pi(z|s,g): -score(s, mu_q(s, D(s, z~pi)), g) / sg(mean|score|) + sg(alpha) KL(pi || sg p)
alpha:           dual update toward target_kl;   inference: D(s, mean of pi)
representation:  CRL + reconstruction_weight * rec + kl_weight * KL(q || N(0, I))
```

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda uv run --extra cuda craft \
  --config configs/experiment/cube_single_noisy.yaml
# The BC prior is a baseline in itself; sampled latents test execution noise.
uv run python scripts/evaluate.py --config "$RUN_DIR/config.yaml" \
  --restore "$RUN_DIR/checkpoint.msgpack" evaluation.policy=prior
uv run python scripts/evaluate.py --config "$RUN_DIR/config.yaml" \
  --restore "$RUN_DIR/checkpoint.msgpack" evaluation.latent=sample
```

CVAE-only options (defaults keep the plain baseline):

| Key | Effect |
| --- | --- |
| `data.far_fraction`, `data.far_discount` | Share of critic goals drawn with a longer horizon |
| `data.actor_near_fraction`, `data.actor_near_discount` | Share of prior/actor goals drawn geometrically near the state |
| `data.anchors_per_episode` | Anchors per sampled episode; > 1 adds same-episode negatives |
| `agent.critic_ensemble` | Critic heads; guidance reads their minimum |
| `agent.mixed_precision`, `agent.decoder_batch_size` | Cheaper steps: bfloat16 token blocks; decoder passes on a batch prefix |
| `agent.policy_ema` | Evaluate averaged weights |
| `evaluation.latent`, `evaluation.candidates` | Execute the mean or a sample; best of N latents under the critic |

### Sweeps and best checkpoints

```bash
# jobs.txt: one `<name> <config> [key=value ...]` per line; runs are vmapped.
CUDA_VISIBLE_DEVICES=0 uv run --extra cuda python scripts/sweep.py jobs.txt \
  --out runs/sweep/r1 --steps 300000            # add --resume to continue
JAX_PLATFORMS=cpu uv run python scripts/evaluate_snapshots.py runs/sweep/r1 \
  --variants raw:1:5,raw+sample:1:5,raw:8:5@puzzle
uv run python scripts/update_best.py --table    # runs/best/<task> vs Table 1
uv run python scripts/evaluate.py --config runs/best/scene_noisy/config.yaml \
  --restore runs/best/scene_noisy/checkpoint.msgpack
```

Stages: `representation` (with the prior), `actor`, `joint`. With
`actor_init: prior` the actor copies the prior before its first update.
`init.modules` may also list `prior`; modules never transfer between methods.
Decisions and sources: [method details](docs/method.md#cvae-baseline).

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
| actor | `q_loss_train`, `bc_train` | Loss terms (BC after weighting, in the `actor_output` space) | |
| | `score_gain_train`, `score_gain_val` | Executed chunk vs dataset chunk under the critic | <= 0: guidance gives nothing |
| | `score_data_val` | Level of dataset scores | reference for the two above |
| | `exploit_gap_val` (latent output) | Latent scored above its executed chunk | large: latent exploitation |
| | `action_mse_rel_val` | Actor-vs-data action MSE / data action variance | > 1: out of distribution |
| | `bc_action_*`, `bc_latent_*` | Raw MSE of the executed chunk vs data chunk, and of the actor latent vs data latent (both in every mode) | |
| | `latent_mse_val`, `cycle_mse_val` (latent output) | Distance from data latents; off the encoder's image | cycle large: decoder input unlike training |
| | `goal_sensitivity_val` | Action change when goals are swapped / data variance | near 0: actor ignores the goal |
| | `advantage_train`, `weight_mean_*`, `weight_clipped_*` (advantage BC) | Weight distribution | most weights clipped or all near 1 |
| balance | `grad_norm_representation_train`, `grad_norm_actor_train` | Pre-clip gradient norms | spikes or clipping |
| | `grad_norm_q_val`, `grad_norm_bc_val` | Actor gradient norm of the critic term and of the weighted BC term | |
| | `crl_to_rec_val`, `q_to_bc_val` | Gradient ratio of each optimizer's two terms | one term dominates |
| evaluation | `<task>/success`, `overall_success` | Task success | |

CVAE runs log the critic metrics above (`loss`, `scale_train`, `auc_<k>_val`,
`action_to_state_effect_val`) and these instead of the CRAFT decoder, latent,
actor and balance rows:

| Component | Metric | Diagnoses | Problem when |
| --- | --- | --- | --- |
| decoder | `rec_train` (sampled z) / `rec_val` (mean) | Reconstruction | high |
| | `rec_to_shuffled_val` | rec / rec with batch-shuffled latents | near 1: decoder ignores `z` |
| latent | `kl_train`, `kl_val` | KL(q &#124;&#124; N(0, I)) per dimension: the rate | near 0: posterior collapse; several nats: deterministic AE |
| | `active_fraction_val` | Share of dimensions whose spread across samples exceeds the posterior noise | low: collapse |
| | `mu_rms_val`, `posterior_std_val` | Latent scale and posterior noise | std far below the spread of `mu`: deterministic AE, holes between codes |
| prior | `kl_train`, `kl_val` | KL(q &#124;&#124; p) per dimension: BC fit (val: generalization) | high: the prior cannot predict the codes |
| | `score_gain_val`, `action_mse_rel_val`, `goal_sensitivity_val` | BC policy (decoded mean) vs data: critic gain, distance / data variance, action change when goals swap | goal sensitivity near 0: goal-blind BC |
| actor | `q_loss_train`, `kl_train`, `alpha_train` | Guidance term; KL(pi &#124;&#124; p) per dimension vs `target_kl`; dual variable. `target_kl / prior/kl_train` is the ratio to the data's KL (0.5 measured best) | KL far from target with alpha at an extreme |
| | `score_gain_train`, `score_gain_val` | Actor vs data under the critic | not above `prior/score_gain_val`: guidance gives nothing |
| | `action_mse_rel_val`, `goal_sensitivity_val` | As for the prior | action MSE > 1: off the data |
| | `cycle_mse_rel_val` | Re-encoding error of the actor mean / spread of `mu`, over active dimensions | large: decoder input unlike training |
| | `sample_score_drop_val` | Score of the mean minus a sampled latent | large: success relies on the mode |
| | `std_ratio_val` | std of pi / std of the prior | near 0: actor collapsed to a point |
| balance | `grad_norm_{representation,prior,actor}_train` | Pre-clip gradient norms | spikes or clipping |
| | `crl_to_rec_val`, `crl_to_kl_val` | Gradient ratios on the shared encoder | one term dominates |
| | `q_to_kl_val` | Guidance vs alpha-weighted KL on the actor | one term dominates |

`time/` holds per-step data wait and update time.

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
The chunk-length ablations of the [latent](docs/chunk_length_ablation.md#reproduction) and
[direct-action](docs/action_chunk_length_ablation.md#reproduction) CVAE have one config per
task in [`configs/chunk_length`](configs/chunk_length) and
[`configs/action_chunk_length`](configs/action_chunk_length).

Resume creates a new session under the original run; evaluation writes outside
it. Original metadata/metrics remain immutable. Checkpoint **v6** stores every
agent module and optimizer (CVAE: also prior, alpha and the actor-copied flag),
RNG, sampler and schedule state; older checkpoints are
rejected. Code changes on resume require `--allow-code-change`. Data prefetch
settings may change on resume. Ctrl-C saves the latest accepted update.

| Directory/file (under `src/craft/`) | Responsibility |
| --- | --- |
| `models/tokens.py`, `models/representation.py`, `models/cvae.py` | Token Mixer, representation, decoder, actors; CVAE posterior/prior/actor |
| `agents/craft.py`, `agents/cvae.py`, `agents/common.py`, `losses/` | Gradient ownership, stages, optimizers, diagnostics; shared finite-commit updates |
| `policies/`, `evaluators/` | Inference composition and task rollouts |
| `config.py`, `experiments.py`, `cli.py` | Strict settings, assembly, initialization, entry points |
| `data/`, `envs/`, `trainers/`, `utils/` | Sampling, OGBench, scheduling, RNG/session/checkpoint services |
