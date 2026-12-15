# Method decisions

Choices below are POC settings. Each states its source or the measurement that
selected it; anything else is an unvalidated design choice.

## Representation

| Choice | Decision | Source / rationale |
| --- | --- | --- |
| Critic score | `exp(t) * unit(phi) . unit(psi) + b`, learned `t`, `b` | [SigLIP](https://github.com/google-research/big_vision/blob/main/big_vision/trainers/proj/image_text/siglip.py). Bias absorbs the 1:(B-1) base rate; the sphere gives an angular metric and bounded guidance. |
| Critic loss | `balanced_binary_nce` (default): `0.5 * (mean_i softplus(-l_ii) + mean_{i!=j} softplus(l_ij))` | Selected by the project's runs over `binary_nce` and `infonce` (team measurement, not recorded in this repository). Weighs positives and negatives equally, so the critic is not dominated by B-1 easy negatives. |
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

## Other settings

- `latent_dim`: 8 for 5-D arm actions (6 free dimensions per token), 4 for 2-D
  pointmaze; unvalidated.
- `discount`: 0.95 for manipulation (reference default); 0.99 for pointmaze
  navigation (OGBench convention for long navigation horizons); unvalidated here.
- Size: batch 256, width/embedding 128, no critic ensemble. The reference uses
  batch 1024, 512-wide networks and a two-critic minimum.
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

`antmaze_*`, `humanoidmaze_*` and `antsoccer_arena_navigate` target the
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
| `kl_weight` | 0.1 locomotion/navigation, 0.01 manipulation (cube, puzzle); per dimension, means over batch and dimensions | Sweep at 200k steps (success, 3 seeds): puzzle 0.01 = 0.74/0.56/0.60 vs 0.1 = 0.30/0.18/0.42; antmaze-large 0.1 = 0.44/0.30/0.52 vs 0.01 = 0.20/0.04/0.02; 0.001 (SPiRL's scale) fails on both (0.10, 0.08): the posterior becomes a deterministic code with one active dimension per action dimension. One seed: antsoccer 0.1 > 0.01 (0.08 vs 0 at 100k); cube_single indifferent. Humanoidmaze, pointmaze, cube_double untested |
| Actor regularizer | KL(pi \|\| sg p), analytic | SPiRL's policy divergence (`dist.kl_divergence(prior_dist)`, prior detached); SPiRL samples it (10 draws), analytic is exact for diagonal Gaussians. Mode-seeking: the actor may pick one prior mode |
| `target_kl`, alpha | 0.5 per dimension; alpha loss `alpha * sg(target - KL)`, log-parameterized, lr 3e-4, initial 1 | SPiRL kitchen: 5 nats summed over 10 latent dimensions; alpha loss and lr from SPiRL. Initial alpha unvalidated |
| Score term | `-score / sg(mean\|score\|)`, one reparameterized sample | Same normalization as CRAFT; SPiRL uses a Q-function with SAC |
| Actor initialization | copy of the prior before the first actor update | SPiRL `PriorInitializedPolicy` |
| `log_std` bounds | smooth (-10, 2), heads initialized near N(0, I) | SPiRL clamps to [-10, 2]. A random-init log-std head put some dimensions near std e^-5 and made the initial KL ~1e4 |
| Evaluation | decoded mean of pi; `evaluation.latent=sample` and `evaluation.policy=prior` as standalone evaluations | The decoder is nonlinear, so the mean policy differs from the optimized expectation; `sample_score_drop_val` measures the gap |

Shipped shared-critic configs share every CVAE setting except `kl_weight` and
`target_kl` (0.2 for antsoccer and humanoidmaze-large); the per-task
`*_separate.yaml` configs carry tuned settings ([below](#separate-critic-ablation)).
CRAFT's per-task `bc_weight` (3 for antsoccer) has no counterpart; the analogous
knob is `target_kl`. `target_kl` averages over all H*Z dimensions,
including inactive ones, so raising `kl_weight` (fewer active dimensions)
widens the actor's budget per active dimension.

### Separate-critic ablation

`agent.critic_encoder: separate` asks whether sharing the encoder helps: the
critic gets its own encoder trained by CRL only, and the CVAE is trained by
reconstruction and KL only. Guidance re-encodes the decoded chunk with the
critic's encoder.

| Choice | Decision | Rationale |
| --- | --- | --- |
| Critic architecture | The shared model's critic path with its own weights: backbone -> linear latent (deterministic, no LayerNorm) -> head, plus goal encoder | Only weight sharing and gradient flow change. Cost: one more action backbone (more parameters and compute) |
| Optimizers | Separate AdamW per module, same `learning_rate`, `weight_decay`, `max_grad_norm` | One optimizer over both would couple them through the global-norm clip |
| `kl_weight` | Unchanged per task | Unvalidated: without CRL the latent is shaped by rec and KL alone, so the same weight may give a different rate. Check `latent/kl_val`, `latent/active_fraction_val` against the shared run before comparing success |
| Policy features | `policy_inputs` read the critic | The CVAE no longer has state or goal encoders; shipped configs use none |

Compare against shared runs with the same seed and config; the shared
`balance/crl_to_rec_val` and `crl_to_kl_val` become `balance/rec_to_kl_val`.

Puzzle-3x3 (1M steps, 50 evaluation episodes; final success, mean of the
last three evaluations in parentheses):

| Seed | shared | separate (`puzzle_3x3_noisy_separate.yaml`) |
| --- | --- | --- |
| 0 | 0.94 (0.90) | 0.96 (0.93) |
| 1 | 0.94 (0.95) | 0.76 (0.74) |
| 2 | 0.62 at 800k (stopped) | 0.64 (0.71) |

Separate learns slower (0.42-0.44 at 300k on all seeds vs 0.76-0.82 shared)
and is less consistent; shared also plateaus on seed 2. The BC prior scores 0
in both modes, so success comes from guidance. Separate-critic options tried
on seed 0 (and the first two also on seeds 1-2) without a success gain, each
within evaluation noise or slower: `critic_weight_decay` 0.1/0.3,
`critic_latent: normalized`, `critic_latent_noise` 0.2/0.5, `target_kl`
0.25/1.0/2.0 (2.0 leaves the decoder's support), `kl_weight` 0.003/0.03
(0.03 led at 100-200k, not run to 1M). Decay and noise lower the separate
critic's validation loss and action-to-state effect to shared levels, so those
metrics do not explain the gap.

Manipulation tasks: the tuned shared CVAE settings (one-factor screens over
`contrastive_loss`, `kl_weight`, `target_kl`) rerun with `critic_encoder:
separate`, same seed, 200k updates, 20 evaluation episodes. Shared is the
tuned run; separate is the `<task>_separate.yaml` setting. Success at 200k:

| Task | Separate setting | Seeds | shared | separate |
| --- | --- | --- | --- | --- |
| cube-single-noisy | tuned (binary, kl 0.1, tkl 0.18) | 0, 1 | 0.92, 0.93 | 0.97, 1.00 |
| cube-single-play | tuned (binary) | 0 | 0.90 | 0.95 |
| cube-double-play | tuned (binary, kl 0.1, tkl 0.15) + `critic_weight_decay` 0.1 | 0, 1, 2 | 0.42, 0.32, 0.42 | 0.55, 0.36, 0.51 |
| cube-double-noisy | tuned (binary, kl 1.0, tkl 0.05) | 0 | 0.17 | 0.22 |
| scene-play | tuned (binary) | 0, 1 | 0.32, 0.32 | 0.34, 0.35 |
| scene-noisy | tuned (binary, kl 0.3, tkl 0.1) | 0 | 0.20 | 0.31 |
| puzzle-4x4-noisy | binary, kl 0.1, tkl 0.25 | 0, 1 | 0.11, 0.06 (tuned binary) | 0.16, 0.10 |

Two tasks needed a separate-specific change; on the others the tuned shared
setting transferred unchanged:

- cube-double-play: the tuned setting matched shared on seeds 0 and 2 (0.43,
  0.45) but fell to 0.07 on seed 1 (shared 0.32). Both critics have the same
  validation AUC, but the separate actor gains more critic score and moves
  further from the data. `critic_weight_decay` 0.1 fixed seed 1 and helped
  the others; `target_kl` 0.06 (0.25) and `kl_weight` 0.03 (0.25 vs shared
  0.30 at that weight) did not.
- puzzle-4x4: both modes are near failure (the critic is at chance beyond
  ~200 steps). The tuned binary setting gave separate 0.0 on seeds 0 and 1;
  `target_kl` 1.0 and 100k more updates (to 300k) stayed at 0.0-0.01. kl 0.1 with
  `target_kl` 0.25 (shared at that setting: 0.12, 0.05) was best.

Separate often trails at 100k and catches up by 200k (cube-double-play,
scene-play), as on puzzle-3x3. At `kl_weight` 0.1 the separate CVAE keeps fewer
active latent dimensions than shared (cube-double-play: 0 vs 1 of 40), as the
`kl_weight` row above anticipates. The 1M schedule in these configs is
untested; one seed per task where only one is listed.

Read order for a failed run: `critic/auc_<k>_val`; `latent/active_fraction_val`,
`decoder/rec_to_shuffled_val` (collapse); `latent/kl_val` with `latent/posterior_std_val` (rate); `prior/kl_val`; `actor/kl_train`
vs `target_kl` with `actor/alpha_train`; `actor/score_gain_val` vs
`prior/score_gain_val` (guidance gain); `actor/action_mse_rel_val`,
`actor/cycle_mse_rel_val` (leaving the data); then success of actor vs prior.

## Diagnostics to read before conclusions

Success alone is insufficient. The [README metrics table](../README.md#metrics)
lists what each logged metric diagnoses; also compare multiple seeds and compute.
