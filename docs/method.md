# Method decisions

Each choice states its source or the measurement that selected it; anything else is
an unvalidated design choice. The first sections describe the shared representation
and the deterministic `craft` actor; the main method is the [CVAE](#cvae-baseline).

## Representation

| Choice | Decision | Source / rationale |
| --- | --- | --- |
| Critic score | `exp(t) * unit(phi) . unit(psi) + b`, learned `t`, `b` | [SigLIP](https://github.com/google-research/big_vision/blob/main/big_vision/trainers/proj/image_text/siglip.py). Bias absorbs the 1:(B-1) base rate; the sphere gives an angular metric and bounded guidance. |
| Critic loss | `balanced_binary_nce` (default): `0.5 * (mean_i softplus(-l_ii) + mean_{i!=j} softplus(l_ij))` | Selected by the project's runs over `binary_nce` and `infonce` (team measurement, not recorded in this repository). Weighs positives and negatives equally, so the critic is not dominated by B-1 easy negatives. The CVAE cube/scene configs use `binary_nce` ([manipulation tuning](#manipulation-tuning)). |
| Initialization | `t = 10`; `b = 0` (balanced, InfoNCE) or `-log(B-1)` (`binary_nce`) | Optimal offset for a balanced objective is 0; for binary NCE it is the 1:(B-1) base rate. |
| Temperature cap | `t = min(exp(log_scale), max_scale)`, `max_scale = 30` | Measured below: a growing `t` made the critic overconfident. CLIP caps its scale for the same reason (at 100). |
| Weight decay | AdamW, `weight_decay = 0.01` on weight matrices only (`kernel`); none on biases, LayerNorm, positions, `t`, `b`; actor 0 | Train/validation CRL gap below. Unvalidated value; sweep 1e-3 / 1e-2. Decoupled decay acts as lr x wd per step. |
| Loss reduction | balanced: means over positives and over negatives; `binary_nce`: sum pairs per anchor, mean over anchors (SigLIP) | Its negative term is 2(B-1) times smaller than in `binary_nce` and its positive term 2 times, which shifts the CRL/reconstruction balance; see below. Reference coefficients are not transferable. |
| Goals | geometric future (`discount`) for CRL; uniform future in trajectory for the actor | Reference CRL+AC (`value_geom_sample=True`, `actor_geom_sample=False`). |
| Encoder | token Mixer over `[s, a_1..a_H]`; action tokens -> `Linear(W, Z)` -> parameter-free LayerNorm | Tokens share per-step weights for long chunks. Normalization fixes the latent support (a (Z-2)-sphere of radius sqrt(Z) per token), replacing a KL prior. |
| Head | `MLP([flatten(z); e_s])`, one hidden layer | Nonlinear but shallow so `z` keeps CRL geometry. Flatten is position-aware for fixed H. |
| State path | separate state encoder, also an additive skip into every decoder token | The actor score uses the true state, so the actor cannot fake state content; reconstruction must still use `z`. |
| Reconstruction | MSE of `decoder(s, z~)`, `z~ = normalize(z + sigma * eps)`, gradient into encoder | Keeps action detail that CRL's many-to-one objective may discard. Input noise makes the decoder smooth near the encoder's image, where imperfect actor latents land, replacing the decoder-smoothing effect a VAE's sampling had ([RAE](https://arxiv.org/abs/1903.12436)). Re-normalizing keeps noisy inputs on the latent support. |
| Noisy CRL | the head reads the SAME `z~` as the decoder | Trains the head on a neighbourhood of the encoder's image instead of only on it, where the 1M-step runs showed it extrapolating; also regularizes the critic. Validation CRL metrics use clean `z`. |

`reconstruction_weight = 1.0`: on `cube-single-noisy-v0` (joint, batch 256),
validation CRL/reconstruction gradient norms on the shared encoder were 1.6-5.2
at 1k-4k steps, and reconstruction MSE stayed near 0.01 versus 0.82-0.92 with
shuffled latents. Long-run balance is not yet measured.

With `balanced_binary_nce` (batch 1024, first 600 steps on `cube-single-noisy-v0`,
one seed) `balance/crl_to_rec_val` was 0.4-0.7, against 0.8-2.7 for
`binary_nce`; validation AUC at 20-200 steps was the same within 0.02 and
reconstruction MSE was lower (0.005 vs 0.014). `reconstruction_weight` stays 1
because the loss comparison that selected the balanced loss used it; if
`critic/auc_<k>_val` stalls while reconstruction keeps improving, try 0.25,
which restores the earlier ratio.

`latent_noise = 0.2`: actor latents in the `bc_weight` test below had cycle MSE
0.04 per dimension, i.e. an off-image error of RMS about 0.2. Larger noise makes
the decoder average neighbouring chunks (it learns `E[A | noisy z]`) and pulls
actor latents back toward data, weakening guidance. A decoder trained WITHOUT
noise (same 4k-step checkpoint) is sharply sensitive: validation MSE 0.0097 clean,
0.048 / 0.149 / 0.371 at sigma 0.1 / 0.2 / 0.4, 0.85 with shuffled latents.
Trained with noise (1M-step cube run), validation MSE was 0.0104 clean and 0.0165
at sigma 0.2. `0` disables it.

## Evidence from the first 1M-step runs

Shipped settings before this change (no decay, no cap, CRL on clean `z`, latent
guidance), `cube-single-noisy-v0` and `puzzle-3x3-noisy-v0`, one seed each.

| Cube | 25k | 100k | 300k | 1M |
| --- | --- | --- | --- | --- |
| CRL loss train / validation | 1.34 / 1.67 | 1.16 / 1.67 | 0.93 / 1.75 | 0.78 / 2.11 |
| validation top-1 | 0.79 | 0.80 | 0.81 | 0.78 |
| `t` | 35 | 37 | 41 | 47 |

Puzzle validation CRL loss bottomed near 1.98 at 300k and rose to 2.26. At the
final cube checkpoint, rescaling `t` with a re-fitted bias gave validation loss
1.80 at `t=30` (vs 2.11 learned) and 1.97 at `t=20`; train/validation still
differed (0.85 / 1.80 at `t=30`, top-1 0.92 / 0.78). So roughly half the rise is
calibration (the cap) and half is overfitting (decay, noisy CRL).

Latent guidance was exploited: at 1M the cube actor's direct score was 9.67,
its re-encoded (executed) score 5.81 and the dataset score 5.89 (puzzle 7.48 /
6.04 / 5.91). Moving from dataset latents toward the actor's latents raised the
direct score 5.44 -> 9.31 while the re-encoded score stayed 5.41 -> 5.36,
although decoded actions changed (MSE 0.27): the head extrapolates off the
encoder's image. Success (cube 0.20 -> 0.54, puzzle <= 0.22, 10 episodes/task)
is therefore attributable to latent BC, not guidance. Hence `guidance:
reencoded` and noisy CRL; `actor/score_gain_val` measures re-encoded minus
dataset score.

## Actor

`z_hat = LayerNorm(MLP(s, g))`, deterministic, raw inputs. Loss
`-score / sg(mean|score|) + bc_weight * mean((z_hat - sg(z))^2)`; the score
normalization is the reference CRL+AC actor's `q_loss`. Score omits `b` (no
gradient) so normalization reflects similarity; `t` then cancels exactly. The
default score is re-encoded: `score(s, E(s, D(s, z_hat)), g)`, costing one more
backbone pass per actor step.

`bc_weight = 1`. With latent guidance (representation from 4k joint steps on
`cube-single-noisy-v0`, then 3k actor-only steps; dataset action variance 0.47):

| bc_weight | latent MSE | action MSE | score gain | exploit gap | cycle MSE |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.49 | 0.76 | 3.34 | 1.78 | 0.19 |
| 10 | 0.17 | 0.35 | 0.31 | 0.11 | 0.04 |
| 100 | 0.17 | 0.34 | 0.06 | 0.01 | 0.04 |

At 1 the actor leaves the encoder's image (its decoded actions are farther from
data than the data variance) while its direct score rises; 10 is the smallest
tested weight with a small exploit gap under that guidance.

With re-encoded guidance (representation of the 1M cube run, 3k actor-only steps;
`score_gain` = executed-chunk score minus dataset score):

| guidance, bc_weight | score gain | exploit gap | action MSE | cycle MSE |
| --- | --- | --- | --- | --- |
| latent, 10 | 0.02 | 1.97 | 0.34 | 0.20 |
| reencoded, 10 | 0.03 | 0.51 | 0.34 | 0.18 |
| reencoded, 1 | 0.62 | 0.42 | 0.38 | 0.18 |
| reencoded, 0.1 | 1.71 | 0.41 | 0.71 | 0.27 |

Re-encoding removes the latent exploit; BC at 10 then leaves no real gain, and
at 0.1 decoded actions leave the data (MSE above the data variance), where the
critic is itself out of distribution. `bc_weight = 1` is the default for all
tasks. Success under these settings is not yet measured.

## Actor-output ablation

The paired joint runs (`actor_output` latent vs action) differ in more than the
output space: BC space, BC strength (raw-MSE `bc_weight = 1` was 2.1x stronger in
latent space relative to the data variance), representation, and actor depth.

### Actor BC 2x2 ablation

A small follow-up: cells A-D cross `actor_output` with `bc_space` on one frozen
pretrained representation (`init.modules=[representation]`, actor stage only);
actor size, optimizer, critic term and evaluation episodes are shared
([commands](usage.md#actor-bc-2x2-ablation)).

- **BC is variance-normalized** (`bc_normalization: variance`, `bc_weight = 1`),
  so BC strength means the same in both spaces; cell D keeps the original latent
  run's effective weight.
- **Gradients are not equalized**: action-space BC pushes the actor 2.3-2.9x
  harder per unit loss at initialization. Rerunning A and C at `bc_weight = 0.4`
  matches the initial gradient norms; trust a BC-space effect only if both
  calibrations agree.
- **Controls:** BC only (`guidance: none`) and Q only (`bc_weight: 0`, cells A
  and D), compared at matched steps with `summarize --max-step`.

Unvalidated: the 500k-step budget and generality beyond one representation.

## Other settings

- `latent_dim`: 8 for 5-D arm actions (6 free dimensions per token), 4 for 2-D
  pointmaze; unvalidated.
- Manipulation configs cover all 18 OGBench state-based manipulation datasets
  and take their objective, sampling and execution settings from
  [manipulation tuning](#manipulation-tuning); encoder widths are:

  | Configs | State / goal encoder | Rationale |
  | --- | --- | --- |
  | `cube_single_*` | 128x1 / 128x2 | One object, 28-D state |
  | `cube_double_*`, `scene_noisy`, `puzzle_3x3_*`, `puzzle_4x4_*` | 256x3 / 256x4 | Multi-object states |
  | `cube_{triple,quadruple}_*`, `puzzle_4x6_*` | 512x3 / 512x4 | 3-4 cubes or 20-24 buttons (46-115-D), 3-5x more data |
  | `puzzle_4x5_*` (exception) | 512x4 / 512x5 | Larger model, see capacity in manipulation tuning |
  | `scene_play` (exception) | 512x3 / 512x4 | Same; heads and policy are also 512 wide |

  `cube_triple_play` also uses 8 action-encoder blocks and 512-wide heads and policy.

- `discount`: 0.95 for manipulation (reference default) except play puzzles,
  puzzle-4x4-noisy and puzzle-4x6-noisy (0.98, measured); 0.99 for pointmaze
  navigation (OGBench convention for long navigation horizons); unvalidated here.
- Size: batch 1024, widths 128-512, embedding 128, no critic ensemble. The
  reference uses 512-wide networks and a two-critic minimum.
- Deterministic actor: in multimodal data it regresses to the mean latent. That
  this mean decodes to useful actions is the hypothesis under test, not a given.

## Critic horizon (puzzle)

With the current settings `cube-single-noisy-v0` reached 0.94 success and
`puzzle-3x3-noisy-v0` about 0.2 (1M steps, one seed). Puzzle is lights-out: a
press toggles a button and its neighbours. The data presses about every 21
steps, and the evaluation tasks need 2 / 5 / 8 / 9 / 7 presses (tasks 1-5);
only task 1 (2 presses) succeeds reliably. Pairwise AUC of the final critic
against goals exactly k steps ahead:

| k (steps) | 5 | 20 | 50 | 100 | 200 |
| --- | --- | --- | --- | --- | --- |
| puzzle | 1.00 | 1.00 | 0.89 | 0.68 | 0.58 |
| cube | 1.00 | 0.99 | 0.97 | 0.88 | 0.75 |

With `discount = 0.95` (mean goal offset about 20 steps) the critic is near
chance at the 100-190 steps the failing tasks need, so guidance cannot help
there. `critic/auc_<k>_val` tracks this during training.

## Options under test

All default off or to the earlier behaviour; none has a measured benefit yet.

- `similarity: dot` (reference CRL form plus a learned bias): per-sample
  confidence in `||phi||`, `||psi||`. Weight decay then also limits logit scale,
  and `max_scale` no longer applies. Expected to change calibration, not the
  puzzle horizon, whose failure is ranking (see above). Watch `phi_norm_val`,
  `psi_norm_val` and the loss gap.
- Encoder capacity: the puzzle probe found `psi` represents lights exactly but
  not the GF(2) press parities that press distance is bilinear in; widen or
  deepen `goal_encoder`/`state_encoder`/`head` before removing the latent.
- `actor_inputs`: on `cube-double-play-v0` the actor changed its actions by 6%
  of data variance when goals were swapped (29% on cube-single); detached
  `psi(g)` makes the goal more salient. In `joint` these inputs drift with the
  representation.
- `bc_weighting: advantage`: on play data, uniform hindsight goals barely
  inform the current action, so plain latent BC is goal-blind. Weighting by
  `exp(beta * A)` imitates data chunks the critic prefers for that goal. The
  `actor` baseline is per sample; `batch` compares samples with different goals
  and so also up-weights easy (near) goals.

## Locomotion configs

The configs in [`configs/locomotion`](../configs/locomotion) target the
navigate datasets, where CRL's Monte Carlo critic has goals on the same
trajectory and no stitching is required. None of these settings has a CRAFT
learning result yet.

| Setting | Value | Source / rationale |
| --- | --- | --- |
| `discount` | 0.99; 0.995 for `antmaze-giant` and all `humanoidmaze` | OGBench CRL commands (`impls/hyperparameters.sh`). Mean goal offset 100 / 200 steps |
| `batch_size`, `learning_rate` | 1024, 3e-4 | OGBench CRL defaults |
| Capacity | goal encoder 512x3, head 512x1, actor 512x3, embedding 256; state encoder 256x2, action encoder 256 | Reference CRL uses 512x3 MLPs and 512-d embeddings; widened from the manipulation configs for 29-69-D states. About 4.4M representation and 0.6M actor parameters |
| `latent_dim` | 12 (ant, 8-D actions), 24 (humanoid, 21-D actions) | Same rule as manipulation (`Z - 2` free dimensions >= action dim + 1); unvalidated |
| `bc_weight` | 1; 3 for antsoccer | OGBench CRL `alpha` is 0.1 for ant/humanoid navigate and for `cube-single-noisy` (where CRAFT measured 1), 0.3 for antsoccer: same ratio. Approximate, since OGBench BC is a log-likelihood over actions and CRAFT's is a latent MSE |
| `execution_length` | 1 | Closed-loop control; the humanoid falls without feedback. The open-loop chunk is an evaluation ablation |
| `chunk_length` | 5 | Unchanged from manipulation |

If a run fails, read in this order before changing the method:
`critic/auc_500_val` / `auc_1000_val` (horizon), `balance/crl_to_rec_val`,
`actor/score_gain_val` and `actor/action_mse_rel_val` (guidance vs BC), then
evaluation. Sweep, per task and with 3 seeds: `bc_weight` in {0.3, 1, 3},
`execution_length` in {1, chunk_length}, `reconstruction_weight` in {0.25, 1};
`discount` 0.995 for large mazes if long-range AUC is near 0.5.

## CVAE baseline

Question: does a stochastic, KL-constrained latent policy on the CRL latent
extract better than CRAFT's deterministic latent actor with BC? Structure
follows [SPiRL](https://github.com/clvrai/spirl) (BC prior learned from the
posterior; RL policy regularized toward it by KL with a target divergence);
the critic and guidance are CRAFT's.

| Choice | Decision | Source / rationale |
| --- | --- | --- |
| Goal path | `q(z\|s,A)` and `D(s,z)` never read `g`; the critic head reads `mu_q` | `phi` is the posterior's function; any goal input would let CRL solve itself by copying `g`. A goal-free decoder cannot bypass `z` |
| Posterior KL target | N(0, I); the prior is fit to detached posteriors and never moves the encoder | SPiRL. Replaced KL(q \|\| learned p) with gradient into the encoder: with nothing fixing the scale, unused dimensions of q and p drifted together to the log-std bound (std 7.4), and the prior chased the codes instead of the codes being regularized |
| Prior objective | analytic KL(sg q \|\| p) | SPiRL default is the NLL of a detached posterior sample (same expectation up to a constant, higher variance) |
| Critic input | `mu_q`, not a sample | With a sample, CRL would push `std_q` to 0 against the KL. The guided score re-encodes the executed chunk, which also yields `mu_q` |
| `kl_weight` | 0.1 locomotion/navigation; per task for manipulation ([tuning](#manipulation-tuning)): mostly 0.01 play, 0.1-1.0 noisy; per dimension, means over batch and dimensions | Sweep at 200k steps (success, 3 seeds): puzzle 0.01 = 0.74/0.56/0.60 vs 0.1 = 0.30/0.18/0.42; antmaze-large 0.1 = 0.44/0.30/0.52 vs 0.01 = 0.20/0.04/0.02; 0.001 (SPiRL's scale) fails on both (0.10, 0.08): the posterior becomes a deterministic code with one active dimension per action dimension. One seed: antsoccer 0.1 > 0.01 (0.08 vs 0 at 100k). Cube/scene: see [manipulation tuning](#manipulation-tuning). Humanoidmaze, pointmaze untested |
| Actor regularizer | KL(pi \|\| sg p), analytic | SPiRL's policy divergence (`dist.kl_divergence(prior_dist)`, prior detached); SPiRL samples it (10 draws), analytic is exact for diagonal Gaussians. Mode-seeking: the actor may pick one prior mode |
| `target_kl`, alpha | per dimension (mean over H*Z): manipulation per task, 0.05 at `kl_weight` 1.0 up to 0.5 at 0.01 (about 0.5 x KL(q \|\| p) of the data on noisy data); 0.2 antsoccer and humanoidmaze-large; 0.5 otherwise. Alpha loss `alpha * sg(target - KL)`, log-parameterized, lr 3e-4, initial 1 | SPiRL kitchen: 5 nats summed over 10 latent dimensions; alpha loss and lr from SPiRL. Manipulation values from the measurements below; locomotion values and initial alpha unvalidated |
| Score term | `-score / sg(mean\|score\|)`, one reparameterized sample | Same normalization as CRAFT; SPiRL uses a Q-function with SAC |
| Actor initialization | copy of the prior before the first actor update | SPiRL `PriorInitializedPolicy` |
| `log_std` bounds | smooth (-10, 2), heads initialized near N(0, I) | SPiRL clamps to [-10, 2]. A random-init log-std head put some dimensions near std e^-5 and made the initial KL ~1e4 |
| Evaluation | decoded mean of pi; `evaluation.latent=sample` and `evaluation.policy=prior` as standalone evaluations | The decoder is nonlinear, so the mean policy differs from the optimized expectation; `sample_score_drop_val` measures the gap |

Locomotion configs share every CVAE setting except `target_kl`.
CRAFT's per-task `bc_weight` (3 for antsoccer) has no counterpart; the
analogous knob is `target_kl`. It averages over all H*Z dimensions, including
inactive ones, so values transfer only between configs with the same
`kl_weight`, `latent_dim` and `chunk_length` (manipulation: 8 and 5); raising `kl_weight` (fewer active dimensions) widens the actor's budget
per active dimension.

Manipulation `target_kl` started as 0.5 times the data's own KL(q || p) at
`kl_weight` 0.01 (the table below, all with `balanced_binary_nce`); the
cube/scene settings were then retuned ([manipulation tuning](#manipulation-tuning)). That KL plateaus by about 100k steps at 0.27-0.33 on play data
and 0.82-0.85 (cube, scene) or 0.95-0.98 (puzzle) on noisy data, where the
posterior also encodes per-step action noise. Check `target_kl / prior/kl_train` near 0.5 after 100k steps.

Evidence (success at 200k, one seed unless noted). Absolute targets come from
a relative-target sweep (target = rho * EMA of
KL(q || p)) and from fixed-target runs; "rho" is the realized
KL(pi || p) / KL(q || p):

| Data (kl_weight 0.01) | rho 0.5 | rho 1 | rho 2 |
| --- | --- | --- | --- |
| puzzle-3x3-noisy | 0.74 / 0.56 / 0.60 (3 seeds); 0.94 at 1M | 0.24 | 0.02 |
| cube-single-noisy | 0.34 (0.20 rerun; 0.16 at rho 0.6) | 0.06 | 0 |
| puzzle-4x4-play | 0.36 | 0.32 | 0.10 |
| scene-play | 0.20 | 0.14 | 0.06 |
| cube-double-play | 0.04 | 0 | 0 |
| cube-double-noisy, scene-noisy, puzzle-4x4-noisy | 0-0.04 | 0 | 0 |

The ratio, not the absolute value, transfers: rho 0.5 was best on every
dataset while the absolute target ranged over 0.13-0.49, and at rho 0.5 actor
actions sat 1.7-2.7x the prior's MSE from the data on both play and noisy
data (`actor/action_mse_rel_val` / `prior/action_mse_rel_val`). The
`kl_weight` sweep agrees on puzzle (fixed 0.5: rho 0.51 -> 0.63 mean, 0.74 ->
0.32, 1.16 -> 0.30 mean). Below rho 0.5 is untested; tighter is not free: on
puzzle-3x3-noisy at 1M the BC prior scores 0.00 and the actor 0.94.
cube-double, scene and puzzle-4x4 on noisy data fail at every ratio, so the
target is not their bottleneck.

Read order for a failed run: `critic/auc_<k>_val`; `latent/active_fraction_val`,
`decoder/rec_to_shuffled_val` (collapse); `latent/kl_val` with `latent/posterior_std_val` (rate); `prior/kl_val`; `actor/kl_train`
vs `target_kl` with `actor/alpha_train`; `actor/score_gain_val` vs
`prior/score_gain_val` (guidance gain); `actor/action_mse_rel_val`,
`actor/cycle_mse_rel_val` (leaving the data); then success of actor vs prior.

### Manipulation tuning

Shipped manipulation configs equal the selected run of each task. The comparison
with Table 1 of [Three Steps at a Time](https://arxiv.org/abs/2608.30640) is in
[manipulation_analysis.md](manipulation_analysis.md). Tuning used seed 0
and 20 episodes per task; the selected results are 50 episodes per task with
episode seeds not used for selection. One training seed each, so differences
below about 0.1 are not resolved.

Why the remaining tasks fail is analysed in
[manipulation_analysis.md](manipulation_analysis.md).

What changed success, with the comparison that showed it:

| Choice | Finding (success before -> after) |
| --- | --- |
| Critic horizon | Play puzzles need `discount` 0.98: puzzle-3x3-play 0.18 -> 0.85, puzzle-4x4-play 0.26 -> 0.74 at 200k; `auc_100` jumps from 0.56 to 0.88 within 40k steps. Noisy puzzles collapsed with it (puzzle-3x3-noisy 0.04), but only with 2 action-encoder blocks, which fail on noisy data anyway. With 4 blocks it helps: puzzle-4x6-noisy 0.05 -> 0.27, puzzle-4x4-noisy 0.64 -> 0.74 (confirmed), puzzle-4x5-noisy unchanged (0.20). At 0.95 the policy matches button colours greedily and stops where most buttons agree but eight presses remain. Cubes prefer 0.95: 0.9 gives 0.00-0.03, 0.98 gives 0.11 on cube-double-play (0.61 at 0.95) and 0.07 on cube-double-noisy (0.20), at 100k |
| Goal mixture (`far_fraction` 0.3, `far_discount` 0.99) | scene-play 0.34 -> 0.42 and the first successes on the unlock task; harmful on cube-double-play (0.44 -> 0.07) |
| Weight decay 0.3 with `binary_nce` | Puzzle 4x4 and larger memorize (validation critic loss rises from 10k steps); puzzle-4x4-noisy 0.00 -> 0.38. Harmful on puzzle-3x3 (0.85 -> 0.5), whose 512 states need no regularization. Decay 1.0 stops the actor from pressing |
| Encoder depth 4 vs 2 | Noisy data needs 4 action-encoder blocks: puzzle-3x3-noisy 0.26 -> 0.93 at 200k, puzzle-4x4-noisy 0.27 -> 0.61 at 100k (0.64 confirmed at 220k), puzzle-4x5-noisy 0.02 -> 0.16. Play scene and puzzle-3x3 were better with 2 |
| Capacity (8 action-encoder blocks, 512x2 heads, embedding 512, 512x4 policy) | puzzle-4x5-noisy 0.16 at 4 blocks -> 0.20, puzzle-4x5-play 0.18 -> 0.20; within seed noise, and all of them solve only the first evaluation task. cube-triple-play 0.09 -> 0.27 at 800k (the largest gain); no gain on cube-triple-noisy, cube-double-noisy (0.22) or puzzle-4x6-noisy at discount 0.95 (0.09). scene-play 0.47 -> 0.50 with 2 action-encoder blocks and 512-wide encoders, heads and policy |
| `kl_weight` 1.0, `target_kl` 0.05 | Best on cube-double-noisy and scene-noisy (0.20 -> 0.33): the bottleneck removes per-step action noise |
| Chunk length | 5. On cube-double-play 3 gives 0.10, 10 gives 0.56 against 0.44; 10 fails on cube-double-noisy (0.03) |
| Execution | Whole chunk open loop instead of 2 steps: cube-double-play 0.42 -> 0.57. Sampled latents or the best of 8 candidates free a policy that hovers: puzzle-4x4-noisy 0.13 -> 0.27, scene-play 0.42 -> 0.53 (0.47 confirmed). Noisy cubes need the mean (0.91 vs 0.79) |
| Spread-aware goal noise ([below](#goal-side-training-options)) | puzzle-3x3-play 82.0 -> 97.2 (noise 0.5, spread 0.5, weight decay 0.1); scene-play 50.4 -> 63.2 (noise 1.0, spread 1.0, 300k); part of scene-noisy 33.2 -> 47.2. Confirmed results |
| Goal consistency (weight 1, K = 40) | cube-double-noisy 21.6 -> 35.2 at 100k (confirmed); with goal noise, scene-noisy 47.2. No gain on cube-triple-noisy (0.00-0.01 over 400k, cosine critic) |
| Shift negatives (layout-aware, [below](#goal-side-training-options)) | cube-triple-noisy critic "placed over 5 cm off" 0.77 -> 0.94-1.00; success at most 0.06 at 400k (tuning seeds). Not in a shipped config |

No measured benefit: averaged weights (`policy_ema`), same-episode negatives
(`anchors_per_episode`), a 512-wide two-critic ensemble on scene. `dot` and
`cosine` critics were equal within noise. Near actor goals
(`actor_near_fraction` 0.5) made cube-triple policies reach the right cube but
success stayed below 0.1. `mixed_precision` (bfloat16 token blocks) did not
change puzzle-3x3-noisy (0.95 vs 0.93) and saves about 30% of a step;
`decoder_batch_size` 512 was neutral on cube-double, and may cost success on
play puzzles (one seed).

Also no gain, on puzzle and cube: loss-level shortcut remedies
(`negative_hardness`, `logit_margin`, `logit_decay`), random goal corruption
(`goal_corruption`, which lowered multi-press accuracy), guidance goals shifted
in time (`guidance_goal_steps`, 0.09-0.13), smaller `target_kl` on scene-noisy
(0.27 / 0.20 vs 0.39), and interpolating actor and prior on scene.

### Goal-side training options

Evaluation is never changed: the policy always receives the full OGBench goal
observation, as in the reference code and the OGBench baselines (neither masks,
noises or augments goals). These options act only on training batches. In
order of intervention strength:

| Option (config keys) | What it does | Why |
| --- | --- | --- |
| Spread-aware goal noise (`critic_goal_noise`, `policy_goal_noise`, `goal_noise_spread`) | Adds Gaussian noise to training goals, per-sample std ~ U(0, scale). An entry with batch std `s` gets the factor `sqrt(1 - (s/spread)^2)`, so entries that barely vary in the data are noised most. Layout-free | Evaluation goals of puzzle-3x3-play have a random gripper yaw (cos 0.1 ± 0.7) that play data never shows (0.86 ± 0.17); their nearest-data distance is 0.85 against 0.26 within the data. Noise on low-spread entries teaches critic and policy to ignore them |
| Goal consistency (`goal_consistency`, `data.goal_neighbor_steps` K) | Adds `1 - cos(psi(g), psi(g'))`, where `g'` is a state up to K steps later in the same trajectory (slow features). Layout-free | The arm changes within K steps, the objects mostly do not, so the goal embedding implicitly down-weights the arm |
| Shift negatives (`shift_objects` [start, size, count], `shift_range`, `shift_mode`, `shift_weight`) | Moves one object of the critic goal horizontally by `shift_range`. `negative`: the moved goal is a negative. `rank`: true goal > moved by r > moved by r + r' (both from the range) | The noisy-cube critic cannot separate "placed" from "5 cm off". Needs the observation layout (object position entries), so it is the strongest intervention and is reported separately |
| Goal masking (`goal_start`) | Hides the goal entries before `goal_start` (the arm) from critic and policies | Diagnostic only: equivalent to OGBench's separate `-oraclerep` setting, not comparable with Table 1. puzzle-3x3-play reached 100% with it |

`negative` shift negatives push every moved goal down equally, so the critic
loses the order between 10 and 20 cm (0.39-0.75 correct); `rank` keeps it
(0.87-0.95) and still separates 0 from 5 cm (0.88-0.97).

`critic/loss_val` is not comparable with `critic/loss_train`: the validation
split has a tenth of the episodes, so a batch holds ten times more same-episode
false negatives. Follow its trend, or the AUCs.

Sweeps use `scripts/sweep.py` (vmapped runs in one process, same sampler and
update as `craft`) and `scripts/evaluate_snapshots.py`.

## Diagnostics to read before conclusions

Success alone is insufficient. The [metrics reference](metrics.md)
lists what each logged metric diagnoses; also compare multiple seeds and compute.

## Direct-action CVAE

With `actor_output: action`, the posterior, decoder, reconstruction objective
and contrastive critic still train on the original chunks. Actor and prior
each predict a diagonal Gaussian over `H × action_dim` coordinates. Following
[SAC Appendix C](https://arxiv.org/abs/1801.01290) and the
[Spinning Up implementation](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/sac/core.py),
apply tanh after reparameterized sampling. The existing evaluation field
`latent: mean` executes tanh of the Gaussian mean, while `sample` draws
before tanh. Best-of-N ranks the re-encoded actions. Neither policy calls
the decoder in action mode.

The prior fits demonstrations by mean negative log likelihood over batch,
time and action coordinates. Interior log densities use the inverse tanh
and subtract log(1 − a²). Exact endpoints occur in OGBench, where the
inverse diverges. We treat values at or beyond ±0.999 as censored and use
the Gaussian probability of the corresponding tail beyond atanh(±0.999).
This threshold is an unvalidated modeling choice. Track `prior/nll_train`
and `prior/nll_val` in place of posterior-to-prior KL. Latent cycle error
does not apply.

The actor maximizes the same normalized score of the re-encoded chunk
with adaptive alpha and a detached prior. The common invertible tanh
preserves KL, so the analytic Gaussian KL is exact before squashing.
The average now spans H × action_dim. Matching the latent per-coordinate
target leaves different total KL budgets and does not establish equivalent
regularization. The prior target and policy architecture change along with
the output space. The latent tuning ratio based on prior KL does not apply.

### Options for long action chunks

All are off by default, so shipped configs behave as before.

| Option | Decision | Rationale |
|---|---|---|
| `kl_reference: prior_ema` (needs `policy_ema`) | Measure the actor's KL against the averaged prior instead of the current one | The current prior moves with every update. An actor that cannot track it keeps its KL above a small `target_kl`, alpha grows without bound, and guidance is lost. Averaging delays this but does not cure a target that is too small |
| `kl_reference_std` in (0, 1] | Scale the std of the prior the actor's KL is measured against. Training only; the policy is sampled as before | Generated actions have independent Gaussian noise, so a long sampled chunk is jittery. A narrower reference lets the actor reduce that noise without spending its KL budget. The factor 0.5 is an empirical choice |
| `critic_goal_noise`, `policy_goal_noise`, `goal_noise_spread` | Add Gaussian noise to the critic's and the policies' training goals, with a per-sample std from U(0, value). An entry with batch std `s` gets the factor `sqrt(1 - (s/spread)^2)`. The actor's score still reads the clean goal | Evaluation goals contain arm poses the data never shows. Entries that barely vary are the least constrained by the data |
| `goal_consistency` with `data.goal_neighbor_steps` K | Add `1 - cos` between the embeddings of a critic goal and of a state up to K steps later | The arm moves within K steps and the objects mostly do not |

The two goal options come from the
[latent chunk-length ablation](chunk_length_ablation.md) and use its settings. Neither reads the
environment's state layout.
