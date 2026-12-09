# Online runs on JaxGCRL: CRAFT and the CRL baseline

`mode: online` runs on [JaxGCRL](https://github.com/MichalBortkiewicz/JaxGCRL)
environments at commit `06e01a9`. Two methods are available:

- **`method: craft`** trains the unchanged CRAFT agent (`agents/craft.py`) from
  a replay buffer that its own policy fills.
- **`method: crl`** runs JaxGCRL's CRL as the baseline.

Both run on the same environment, schedule, evaluator, random streams and
checkpoint lifecycle. This document covers what was reused, what had to
change, how the comparison is made fair, and where each default comes from.
Nothing here is a learning result.

## Commands

```bash
uv sync --locked --extra cuda
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
# Planned comparison: seed 0, 10M environment steps each, run one after another.
for bc in 0 0.1 1.0; do
  uv run --extra cuda craft --config configs/online/ant.yaml --name ant-craft-bc$bc-s0 \
    seed=0 agent.bc_weight=$bc output_dir=runs/online/ant-craft-bc$bc
done
uv run --extra cuda craft --config configs/online/ant_crl.yaml --name ant-crl-s0 \
  seed=0 output_dir=runs/online/ant-crl
# Chunk-length swap (see "Action chunks in CRL"): CRAFT with single actions,
# CRL with 5-action chunks; both replan every step.
uv run --extra cuda craft --config configs/online/ant.yaml --name ant-craft-h1-bc0-s0 \
  seed=0 agent.chunk_length=1 agent.bc_weight=0 agent.guidance=reencoded \
  collection.execution_length=1 evaluation.execution_length=1 \
  output_dir=runs/online/ant-craft-h1-bc0
uv run --extra cuda craft --config configs/online/ant_crl.yaml --name ant-crl-h5-s0 \
  seed=0 crl.chunk_length=5 output_dir=runs/online/ant-crl-h5
```

`output_dir` is a prefix: each run prints its directory
(`runs/online/ant-crl-<UTC>-<UUID>`). With `RUN=<that directory>`:

| Task | Command (`uv run --extra cuda craft ...`) |
| --- | --- |
| Resume from the last save (every 1M steps, Ctrl-C, end) | `--config $RUN/config.yaml --restore $RUN/checkpoint.msgpack` |
| Resume a resumed run | the same, with `$RUN/sessions/<session>/checkpoint.msgpack` |
| Evaluate a checkpoint (new directory outside the run) | `--config $RUN/config.yaml --restore $RUN/checkpoint.msgpack --evaluate` |
| CPU plumbing check | `--config configs/online/smoke.yaml` or `smoke_crl.yaml` |
| Print settings and the derived schedule | `--config ... --dry-run` |

`--steps N` limits a run to N more environment steps, rounded up to whole
rollouts. The shipped ant configs log to W&B project `craft-online`. Set
`WANDB_MODE=offline` or `logging.backend=console` if you're not logged in.

### Single-action loss ablations

Run these from the repository root after the CUDA setup above. They retain
the respective Ant config's architecture, actor loss, exploration, optimizers,
and schedule. Only the critic objective and the requested H=1 / CRAFT BC=0
settings change. CRL always executes one action and replans at every step in
both collection and evaluation; it has no execution-length setting.

```bash
uv run --extra cuda craft --config configs/online/ant.yaml --name ant-craft-h1-bwd-infonce-bc0-s0 \
  seed=0 train.total_env_steps=10000000 \
  agent.chunk_length=1 agent.bc_weight=0 \
  agent.contrastive_loss_fn=bwd_infonce agent.logsumexp_penalty_coeff=0.1 \
  collection.execution_length=1 evaluation.execution_length=1 \
  output_dir=runs/online/ant-craft-h1-bwd-infonce-bc0

uv run --extra cuda craft --config configs/online/ant_crl.yaml --name ant-crl-h1-binary-nce-s0 \
  seed=0 train.total_env_steps=10000000 crl.chunk_length=1 \
  crl.contrastive_loss_fn=binary_nce_corrected crl.logsumexp_penalty_coeff=0 \
  output_dir=runs/online/ant-crl-h1-binary-nce
```

Append `--dry-run` to print the resolved configuration without initializing a
run. The unchanged rollout schedule rounds 10M up to 10,031,104 environment
steps (316 rollouts, including 17 prefill rollouts).

### Direct-action actor ablation

This run asks whether optimizing the actor in latent space causes CRAFT's
failure to learn. The actor emits the action itself, `Actor(s, g) → A →
encoder → critic`. The reference keeps the decoder in the loop: `Actor(s, g)
→ z → decoder → A → encoder → critic`. The reference is the H=1 latent run
from the chunk-length swap (`ant-craft-h1-bc0`). The only difference between
the two resolved configs is `agent.actor_output` (tested).

```bash
uv run --extra cuda craft --config configs/online/ant.yaml --name ant-craft-h1-action-bc0-s0 \
  seed=0 train.total_env_steps=10000000 \
  agent.chunk_length=1 agent.bc_weight=0 agent.actor_output=action agent.guidance=reencoded \
  collection.execution_length=1 evaluation.execution_length=1 \
  output_dir=runs/online/ant-craft-h1-action-bc0
```

- Both runs keep binary NCE, cosine similarity, reconstruction, latent noise,
  both optimizers, action-noise exploration (std 0.4) and uniform prefill.
- The actor loss is `-score(s, E(s, A_hat), g) / sg(mean|score|)`. Its
  gradient is the critic's dQ/dA through the action encoder, pulled back
  through the actor alone. The decoder is not on this path.
- Only the actor optimizer applies that gradient. A joint update equals an
  independent representation update plus an actor update on pre-update
  weights. The decoder is still trained by reconstruction but is unused at
  inference. See `DirectActionActorTests` in `tests/test_online.py`.
- Confound: the actor's last layer and initial outputs differ. At ant widths,
  the initial executed actions average |A| ≈ 0.58, partly tanh-saturated (as
  for a default-initialized CRL/TD3 actor). For the latent actor they average
  ≈ 0.09, because the decoder output starts near 0. Early-training
  differences may reflect this rather than the output space.

For logits `L[i,j] = score(s_i,a_i,g_j)` and batch size B:

| Objective | Reduction |
| --- | --- |
| Corrected Binary NCE | `mean_i sum_j softplus((1 - 2*I[i,j]) * L[i,j])` |
| Backward InfoNCE | `mean_j (logsumexp_i L[i,j] - L[j,j])` |
| Weighted LogSumExp penalty | `0.1 * mean_i (logsumexp_j (L[i,j] + 1e-6))**2` |

InfoNCE and its penalty follow the [pinned JaxGCRL code](https://github.com/MichalBortkiewicz/JaxGCRL/blob/06e01a9f68edc738a72f34e35895184387ef1c66/jaxgcrl/agents/crl/losses.py),
including its different normalization axes. The [paper](https://arxiv.org/abs/2408.11052)
compares several objectives with a 0.1 penalty; this ablation deliberately
removes that penalty on the binary side. No loss matching or learning-rate
rescaling is applied. At B=256 the corrected binary loss AND gradients are
256 times upstream's all-pairs-mean `binary_nce`; the separate selector
`binary_nce_corrected` preserves the meaning of existing saved configurations.

CRAFT keeps its cosine scale (initially 10, capped at 30) and learned bias
(initially `-log(B-1)`); CRL keeps `energy_fn=norm`, i.e.
`-sqrt(sum((phi-psi)**2) + 1e-6)`, with no added bias or temperature. Its
nonpositive logit range is retained as part of the requested architecture.
The losses have intrinsically different gradients; matching their magnitudes
would introduce another intervention, particularly against CRAFT's unchanged
reconstruction term.

CRAFT logs the contrastive and weighted penalty losses separately and, on
held-out diagnostics, their gradient norms and ratio on the shared action
encoder. Its existing critic/reconstruction ratio uses the complete selected
critic objective. CRL's corrected binary update logs its critic gradient norm
before Adam, plus its loss and zero penalty. Numerical and update-ownership
regressions are in `tests/test_loss_ablations.py`; smoke budgets there are
plumbing checks, not evidence of learning.

### No action representation

`agent.action_representation=none` asks whether CRAFT needs its learned
action representation at all. The actor emits actions and the critic encodes
the raw pair, `Actor(s, g) → A → encoder([s; A]) → critic`, as in CRL's
`sa_encoder`. The action encoder (Mixer backbone, latent projection, state
encoder, head), the decoder, reconstruction and latent noise are removed. The
reference is the direct-action run (`ant-craft-h1-action-bc0`). The resolved
configs differ only in `action_representation`, `reconstruction_weight` and
`latent_noise` (tested). Validation rejects `actor_output=latent`, nonzero
reconstruction or latent noise, and the `state_embedding` actor input.

```bash
uv run --extra cuda craft --config configs/online/ant.yaml --name ant-craft-h1-norep-bc0-s0 \
  seed=0 train.total_env_steps=10000000 \
  agent.action_representation=none agent.actor_output=action \
  agent.reconstruction_weight=0 agent.latent_noise=0 \
  agent.chunk_length=1 agent.bc_weight=0 \
  collection.execution_length=1 evaluation.execution_length=1 \
  output_dir=runs/online/ant-craft-h1-norep-bc0
```

| Piece | Setting |
| --- | --- |
| `phi` | `unit(MLP([s; a_1..a_H]))`, GELU + LayerNorm, `state_action_encoder_width`/`_depth` = 128/2 → `embedding_dim` 128 |
| `psi`, logit, objective | unchanged: goal encoder, cosine `t·cos + b` (t₀ = 10, t ≤ 30, b₀ = −log(B−1)), binary NCE |
| Actor | unchanged direct-action actor and loss `-score(s, A_hat, g) / sg(mean\|score\|)`; the critic's dQ/dA is the whole actor gradient at `bc_weight=0` |
| Optimizers, exploration, goals, schedule | unchanged (AdamW 3e-4, weight decay 0.01 on the critic; std 0.4 clipped action noise; uniform prefill) |

- The encoder sizes mirror CRAFT's goal encoder. In CRL both encoders also
  share one architecture. This is an unvalidated design choice.
- Confound: the critic's state-action side shrinks from ≈590k parameters to
  38k. CRL's own `sa_encoder` (2 × 256 → 64) has ≈92k. Set
  `agent.state_action_encoder_width=256` for CRL's width. Initial actions
  match the reference (|A| ≈ 0.56).
- No `decoder/*`, `latent/*` or `balance/crl_to_rec` metrics are logged. The
  logsumexp gradient ratio reads the state-action encoder. See
  `NoActionRepresentationTests` in `tests/test_online.py`.

## Reuse of JaxGCRL

The `jaxgcrl` package cannot be installed beside CRAFT:

- it pins `jax==0.4.25`, `numpy<2` and `mujoco==3.2.7`;
- `import jaxgcrl` needs `brax.v1`, which brax 0.14 removed.

Instead, the needed upstream files are vendored in `src/craft/vendor/jaxgcrl/`
(Apache-2.0), with the upstream layout. Each file keeps upstream's bytes,
except four import lines in `agents/crl/crl.py` (the `jaxgcrl.` import paths,
and the `brax.v1` import used only in type hints). A test reverses those
patches and checks every file against the upstream SHA-256.

brax 0.14.2 and `mujoco-mjx==4.0.0` are core dependencies. The mjx pin matches
the locked MuJoCo, so no offline package version changes.

One compatibility fix lives in the adapter, not the vendored code. `make_env`
replaces the env's `goal_indices` device array with a host NumPy copy of the
same values. CRL passes `tuple(env.goal_indices)` as a static jit argument:
jax 0.4.25 accepted that, but current JAX makes it an unhashable tracer. The
environment itself never reads `goal_indices`.

| JaxGCRL piece | Use here |
| --- | --- |
| `envs/ant.py`, `assets/ant.xml`, `TrajectoryIdWrapper` | both methods |
| `envs.training.wrap` (episode, auto-reset), `EvalWrapper` | both, called as JaxGCRL does (`envs/jaxgcrl.py`) |
| obs = `[state (29), goal (2)]`; `goal_indices = [0, 1]` | CRAFT: state `obs[:29]`; goal `obs[29:]` in rollouts, or a later `obs[goal_indices]` in training |
| `TrajectoryUniformSamplingQueue` | CRL as is. CRAFT `ChunkReplay.insert` reproduces its FIFO layout and roll (tested) |
| `flatten_batch` goal: same trajectory, P(j) ∝ γ^(j−t), j > t | CRL as is. CRAFT draws the same distribution in closed form |
| `crl.py` `training_step`, `prefill_replay_buffer` schedule | both (`config.online_schedule`) |
| CRL `Actor`, `Encoder`, `update_actor_and_alpha`, `update_critic`, `CRL` | CRL as is; corrected Binary NCE uses an adapter critic update |
| `ActorEvaluator`: deterministic actor, fresh resets, summed metrics | `evaluators/online.py`, shared; matches upstream exactly for a CRL actor (tested) |

brax's `AutoResetWrapper` resets each training env to its *first* state, so
every training episode of an env has the same start and commanded target.
This is inherited JaxGCRL behaviour; hindsight goals make the commanded
target irrelevant to updates. Evaluation resets with fresh keys.

## CRL baseline

Upstream `CRL.train_fn` defines its collection and update steps as closures
inside one function and ties them to `num_evals` epochs. It has no resume,
and with `train.sh` it stops at 8.48M env steps: 17 prefill rollouts plus
50 × 5 training rollouts. It then fails its own `assert total_steps >=
total_env_steps`.

`baselines/crl.py` restates those closures line for line (`actor_step`,
`get_experience`, `update_networks`, `training_step`) around the vendored
objects. CRL can therefore use CRAFT's schedule and lifecycle. Given
upstream's key schedule, the restated prefill and training steps reproduce
upstream `train_fn`'s parameters bit for bit; the test covers buffer
roll-over.

Additions outside the algorithm:

- collection metrics;
- a finiteness check before committing an iteration;
- `crl/*` metrics averaged per rollout instead of per epoch.

### Action chunks in CRL

`crl.chunk_length` H is an extension of CRL; H = 1 is upstream CRL and
reproduces `train_fn` bit for bit (tested). For H > 1, only the action
interface changes:

| Piece | H > 1 | Reason |
| --- | --- | --- |
| Actor | upstream `Actor` with `action_size` = H·A: one tanh-Gaussian over the chunk | same network and parameterization |
| Critic | upstream `sa_encoder` on `[s_t, a_t..a_{t+H-1}]` | evaluates whole chunks |
| Losses | upstream `update_actor_and_alpha`, `update_critic`, unchanged | objectives preserved |
| Target entropy | −0.5 · H·A (upstream −0.5 · `action_size`) | −0.5 nats per actor output dimension, so the executed first action keeps upstream's entropy target. Not validated against keeping the total at −0.5 · A |
| Collection, prefill | sample a chunk from the stochastic actor; execute its first action; replan every step | upstream exploration, closed loop |
| Evaluation | first action of tanh(mean) | upstream deterministic actor |
| Critic data | the executed actions a_t..a_{t+H-1} from replay | as CRAFT: behaviour chunks |
| Goals | upstream `flatten_batch`: same trajectory, P(j) ∝ γ^(j−t), j > t | unchanged |
| Anchors | window rows whose chunk stays in one trajectory and in the window; the rest (1 − `crl/chunk_valid_fraction_train`; about 2(H−1) of 999 rows per window with one episode boundary) are replaced by repeats of valid anchors | keeps upstream's 1,998 updates per rollout; no chunk crosses an episode |

Upstream's `disable_entropy_actor` and `train_step_multiplier` are omitted
because `crl.py` never reads them. The baseline keeps upstream's Flax Linen
and `TrainState` code, an intentional exception to CRAFT's NNX convention: a
port would no longer be the original implementation.

## Comparison protocol

`configs/online/ant.yaml` (CRAFT) and `ant_crl.yaml` (CRL) share the protocol
below; a test fails if the two configs drift apart.

| Setting | Both methods | Source |
| --- | --- | --- |
| Environment | vendored ant, brax `spring`, 1000-step episodes, 512 envs | JaxGCRL `train.sh` |
| Training resets | same keys per seed (`environment` stream) | — |
| Budget | 17 prefill + 299 training rollouts of 512 × 62 = 10,031,104 env steps | `train.sh` 10M |
| Replay | 10,000 rows per env, prefill 1,000 rows, batch 256, γ = 0.99 | `train.sh` |
| Updates | 1,998 per rollout: 0.063 updates and 16.1 samples per env step | CRL `training_step` |
| Evaluation | 256 episodes, deterministic policy, at the first rollout past each 200k steps and at the end (51 points) | `ActorEvaluator`, `RunConfig` |
| Evaluation goals | identical reset keys at each evaluation step | — |

The methods differ in the following ways.

| Difference | CRAFT | CRL | Status |
| --- | --- | --- | --- |
| Model | action-chunk encoder (H = 5) + decoder, cosine critic, latent actor | per-action critic, tanh-Gaussian actor | the comparison |
| Objectives | CRL InfoNCE + reconstruction; actor −Q + `bc_weight` · BC | backward InfoNCE + logsumexp penalty 0.1; SAC-style actor with learned entropy | method |
| Optimizer | AdamW (weight decay 0.01), gradient clip 10 | Adam, no clipping | method defaults |
| Exploration | deterministic actor + Gaussian action noise (std 0.4, clipped) | sampled from the stochastic actor | unavoidable: CRAFT's actor is deterministic |
| Prefill data | uniform random actions | initial stochastic actor | design choice: CRAFT's initial decoder outputs ≈ 0 |
| Data used for updates | 496 envs (16 held out for `_val` diagnostics) | all 512 envs | conservative against CRAFT (3% less data) |
| Batch construction | 1,998 independent uniform batches over chunk-valid anchors | one window per env, every transition once, shuffled | sampling detail of each method |
| Actor goals | uniform future of the trajectory | the critic's γ-weighted future goals | CRAFT objective |
| Execution | 5-step chunk, replanned every step (`execution_length: 1`) | one action per step | both closed-loop at evaluation |

## Changes in online CRAFT

| Change | Why | Consequence |
| --- | --- | --- |
| `goal_dim` for the goal encoder and actor input | JaxGCRL goals are an x-y projection; OGBench goals are full observations | Default `None` = `observation_dim`; offline initialization is bit-identical (tested) |
| Exploration noise (`collection.exploration`) | The CRAFT actor is deterministic. JaxGCRL's CRL explores with its stochastic SAC-style actor, which CRAFT lacks | Replay chunks hold the executed, noisy actions. BC and reconstruction target behaviour data, as they target dataset actions offline |
| Uniform prefill (`collection.prefill_policy`) | At initialization the decoder outputs ≈ 0 (output std 0.01) | 17 rollouts of iid U(−1, 1) actions before the first update |
| Chunk-valid anchors | An H-step chunk must stay in one trajectory | Anchors are uniform over rows whose chunk and at least one later state lie in their trajectory |
| Goals from the whole stored trajectory | JaxGCRL truncates each anchor's future at the end of a random 1000-row window | Same γ-weighted form over all later stored states of the trajectory |
| Held-out validation envs (`env.validation_envs`) | Online runs have no validation split | The last 16 of 512 envs are collected, never trained on, and feed every `*_val` diagnostic |
| `joint` stage only | A policy must collect from the first update on | The other stages are offline-only. Gradient ownership is unchanged (tests) |

Unchanged from offline CRAFT:

- the objectives (`critic/`, `decoder/`, `actor/`);
- the noisy latents shared by head and decoder, and re-encoded guidance;
- BC on replay latents with uniform-future actor goals;
- both AdamW optimizers and the finite-update barrier;
- inference `decode(s, actor(s, g))`.

### `bc_weight`

`bc_weight` multiplies only the actor's BC term. Representation learning
(InfoNCE + reconstruction) never reads it or the actor. Tests confirm two
things:

- With the same seed and batches, `bc_weight = 0` and `1` produce
  bit-identical representation parameters, optimizer state and
  critic/reconstruction losses.
- At `bc_weight = 0`, the actor gradient equals the gradient of the
  normalized Q term alone, while the decoder and goal encoder still receive
  gradients.

`actor/bc_train` (unweighted) is still logged as a distance from replay
latents. `balance/q_to_bc_val` is undefined without a BC term, so it is
omitted at 0.

Online, BC pulls the actor toward replay behaviour: random prefill first,
then its own noisy past policy. `0.1` is the online default. The three-run
comparison asks whether CRAFT needs that regularizer at all.

## Defaults

| Setting | Value | Source / status |
| --- | --- | --- |
| Shared settings | see the comparison protocol | JaxGCRL `train.sh` |
| `crl.chunk_length` | 1 | upstream CRL; 5 in the chunk-length swap |
| `crl.*` | lr 3e-4 (all three), 2 × 256 swish, skip 4, repr 64, no LayerNorm, `bwd_infonce`, `norm` energy, logsumexp 0.1 | `CRL` defaults; `train.sh` selects `bwd_infonce` |
| `train.updates_per_rollout` (CRAFT) | 1998 = 512 · 999 / 256 | CRL's ratio |
| `agent.bc_weight` | 0.1 | online default; 0 and 1.0 are compared |
| `collection.exploration`, `exploration_std` | `action`, 0.4 | JaxGCRL TD3 `exploration_noise` (deterministic actor, same env); unvalidated for CRAFT |
| `chunk_length`, `execution_length` | 5, 1 (collection and evaluation) | CRAFT default length; closed-loop replanning is the conservative choice; unvalidated |
| `latent_dim` | 10 | 8 free dimensions per token for 8-D torques, by analogy with Z = 8 for 5-D arm actions; unvalidated |
| Other `agent.*` | `cube_single_noisy` values | offline CRAFT |

## Metrics

All are logged against **environment steps**, and both methods share
`evaluation/*`, `collection/*`, `progress/*` and `time/*`. CRAFT logs the
offline metrics (README): `_train` is the mean over a rollout's updates and
`_val` comes from the held-out envs. CRL logs upstream's training metrics as
`crl/<name>_train`: `critic_loss`, `categorical_accuracy`, `logits_pos`,
`logits_neg`, `logsumexp`, `actor_loss`, `entropy`, `alpha_loss`,
`log_alpha`.

| Metric | Meaning |
| --- | --- |
| `evaluation/success` | fraction of evaluation episodes that came within 0.5 m (JaxGCRL `episode_success_any`) |
| `evaluation/episode_success`, `time_at_goal` | steps at the goal (JaxGCRL `eval/episode_success`), and as a fraction of 1000 |
| `evaluation/dist_mean`, `dist_min`, `dist_final` | goal distance over active steps (10 m at the start) |
| `evaluation/success_easy`, `episode_length` | within 2 m; active steps (lower means the ant flipped) |
| `collection/dist_mean`, `success`, `action_abs_mean` | the behaviour policy's own rollouts |
| `progress/env_steps`, `updates`, `replay_rows`, `phase_train` | schedule and buffer state (CRAFT adds `train_anchors`, `validation_anchors`) |
| `time/iteration_seconds`, `env_steps_per_second` | wall clock per rollout, including its updates |

## Measured plumbing (not learning)

One RTX 5080 Laptop GPU, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `--steps
634880` (17 prefill + 3 training rollouts), otherwise idle:

| | CRAFT (`ant.yaml`, `bc_weight=0`) | CRL (`ant_crl.yaml`) |
| --- | --- | --- |
| Whole probe, including compilation | 73 s | 24 s |
| Later training rollouts (31,744 steps + 1,998 updates) | 5.7 s | 0.4 s |
| Estimated 10M-step run (299 rollouts + 51 evaluations) | about 30–40 min | a few minutes |
| Device memory (nvidia-smi, above idle) | ~4.5 GB | ~4.5 GB |
| Checkpoint (mostly the replay buffer) | 0.9 GB | 0.9 GB |

Under heavy sharing (another job at ~97% GPU utilization), CRAFT rollouts
took 26–36 s and the first compile 314 s.

Both probes kept every value finite, and evaluation success was 0 for both,
as expected this early.

- **CRAFT, after 6k updates:**
  - critic loss fell from 4.70 to 4.63 (train), ≈5.0–5.2 val;
  - `auc_100_val` ≈0.85–0.89;
  - `rec_val` 0.005 vs 0.62 with shuffled latents;
  - `latent/batch_std_val` 0.99;
  - `score_gain_val` +0.56 → +0.65.
- **CRL, after 6k updates:**
  - `crl/critic_loss_train` 3.07 → 2.86;
  - categorical accuracy ≈0.27.

## Lifecycle

Checkpoints use format v6. The `agent` entry holds the learner: the CRAFT
agent, or CRL's upstream `TrainingState`. The `trainer` entry holds env
states, the replay buffer, CRAFT's current plans, the keys and the
iteration/env-step counters. Together that is the complete state.

Resume is bit-identical to an uninterrupted run on CPU, for both methods
(tested). Saves happen at `save_interval`, on Ctrl-C and at the end. Resume
and evaluation follow the offline rules: the same config, an environment
identity that covers the vendored env hashes, and `--allow-code-change` when
the code differs.

## Not yet established

- Whether CRAFT learns `ant`, and how `bc_weight` affects it. Execution
  length and exploration settings are unvalidated.
- Whether latent-space actor optimization causes the failure. The
  direct-action run against `ant-craft-h1-bc0` is one seed and has an
  initialization confound (see the direct-action ablation).
- Whether the learned action representation helps or hurts. The
  no-representation run against `ant-craft-h1-action-bc0` is one seed and
  also changes critic capacity.
- The effect of chunk length. With the shipped runs (CRAFT H = 5 at
  `bc_weight=0`, CRL H = 1), the swap gives each method at both H and the
  two methods at matched H, one seed each.
- One seed per method gives no variance estimate. Differences smaller than
  JaxGCRL's seed spread are not evidence.
- Other JaxGCRL environments: the adapter accepts the `state_dim`/
  `goal_indices` convention, but only `ant` is registered.
