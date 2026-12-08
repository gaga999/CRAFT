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
| Weight decay | AdamW, `weight_decay = 0.01` on weight matrices only (`kernel`); none on biases, LayerNorm, positions, `t`, `b`; flow and actor 0 | Train/validation CRL gap below. Unvalidated value; sweep 1e-3 / 1e-2. Decoupled decay acts as lr x wd per step. |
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

## FQL policy

Question: does [flow Q-learning](https://arxiv.org/abs/2502.02538) policy
extraction (a multimodal BC flow plus a one-step actor distilled from it and
guided by the critic) improve on the `zgen` deterministic actor, which
regresses to the mean of multimodal data latents? Representation, decoder,
critic and guidance are unchanged. Sources: the official
[`agents/fql.py`](https://github.com/seohongpark/fql/blob/master/agents/fql.py),
its goal-conditioned
[`gcfql.py`](https://github.com/seohongpark/horizon-reduction/blob/master/agents/gcfql.py)
and Q-chunking [`acfql.py`](https://github.com/ColinQiyangLi/qc/blob/main/agents/acfql.py).

| Choice | Decision | Source / rationale |
| --- | --- | --- |
| Flow loss | `mean \|v(s,g,x_t,t) - (y - x_0)\|^2`, `x_t = (1-t) x_0 + t y`, `x_0 ~ N(0,I)`, `t ~ U[0,1]` per sample, raw `t` concatenated | FQL `actor_loss`, `ActorVectorField` |
| Teacher | `flow_steps = 10` Euler steps at `t = i/10`, then projected; no gradient | FQL `compute_flow_actions` (clips actions; latents use the encoder's LayerNorm instead) |
| Actor | `mu(s, g, eps)`, no time input; the same `eps` for teacher and actor | FQL `actor_onestep_flow` |
| Distillation | latent: after the LayerNorm projection (the raw scale is not executable); action: before clipping | FQL distills the unclipped actor output to the clipped teacher |
| Q term | `-score / sg(mean\|score\|)` on the projected output, re-encoded guidance | FQL `normalize_q_loss` (always on in GCFQL; its README recommends it for new environments); also the CRL+AC actor's normalization, so `t` cancels |
| `distill_weight` | 1; 3 for antsoccer | With normalized Q, FQL's README suggests tuning `alpha` in 0.03-10; GCFQL uses 3 in action units. In latent units (RMS 1 per dimension) 1 matched the measured deterministic-actor BC below. Unvalidated; sweep 0.3 / 1 / 3 / 10 |
| Optimizers | separate flow and actor AdamW at `actor_learning_rate`, each clipped at `max_grad_norm` | FQL uses one Adam (lr 3e-4, no clip) over the summed loss; gradients are disjoint because the teacher is detached, so separate optimizers only keep one network's clip from scaling the other's step |
| Networks | flow and actor each 512 x 4 (`actor_width x actor_depth`) in every task config, GELU, LayerNorm | FQL default `actor_hidden_dims = (512,)*4` (GCFQL: 1024 x 4); the flow models a distribution, not a mean, so the 256 x 3 `zgen` actor is not reused. FQL has no actor LayerNorm; kept for the zgen MLP. About 1.1M parameters per network |
| Goals | `actor_goals` (uniform future) concatenated, as for the CRAFT actor | GCFQL concatenates goals; it samples 50% trajectory / 50% random actor goals |
| Evaluation | one-step actor, `eps ~ N(0, I)`; `evaluation.policy=flow` evaluates the teacher | FQL `sample_actions` |

Task configs train everything from scratch in one `joint` stage; the latent
flow then chases moving targets `E(s, A)`. An `actor` stage on a frozen
representation (`init.modules=[representation]`, also from a v6 `zgen` run)
removes that confound.

On `puzzle-3x3-noisy-v0`, FQL on the frozen representation of a zgen run
(0.5 success with its deterministic actor) reached 0.02-0.06 over 200k actor
steps (zgen-sized 256 x 3 networks, one seed). The flow was goal-blind
(`flow/goal_sensitivity_val` 0.02) and reproduced the dataset's action noise
(`actor/noise_sensitivity_val` 1.1, `action_mse_rel_val` 1.3), which the
deterministic actor averages away; the actor still beat its teacher
(`score_over_flow_val` +0.4).

Read order: critic metrics; `flow/loss_*` and `flow/action_mse_rel_val` (the
teacher imitates data); `actor/distill_*`; `actor/score_over_flow_val` and
`actor/score_gain_val`; `actor/action_mse_rel_val`, `actor/cycle_mse_val`
(leaving the data); `actor/noise_sensitivity_val` (near 0: deterministic);
`balance/q_to_distill_val`; then success of the actor vs `evaluation.policy=flow`.

### Evidence from the deterministic actor (`zgen`)

These measurements selected guidance and the BC scale that `distill_weight`
starts from. The actor was `z_hat = LayerNorm(MLP(s, g))` with loss
`-score / sg(mean|score|) + bc_weight * mean((z_hat - sg(z))^2)`. Score omits
`b` (no gradient) so normalization reflects similarity. The default score is
re-encoded: `score(s, E(s, D(s, z_hat)), g)`, costing one more backbone pass
per actor step.

With latent guidance (representation from 4k joint steps on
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
critic is itself out of distribution. `bc_weight = 1` was the `zgen` default.

## Other settings

- `latent_dim`: 8 for 5-D arm actions (6 free dimensions per token), 4 for 2-D
  pointmaze; unvalidated.
- `discount`: 0.95 for manipulation (reference default); 0.99 for pointmaze
  navigation (OGBench convention for long navigation horizons); unvalidated here.
- Size: batch 256, width/embedding 128, no critic ensemble. The reference uses
  batch 1024, 512-wide networks and a two-critic minimum.
- The `zgen` deterministic actor regresses to the mean latent in multimodal
  data; the FQL policy above is the alternative under test.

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
- `actor_inputs`: on `cube-double-play-v0` the `zgen` actor changed its actions
  by 6% of data variance when goals were swapped (29% on cube-single); detached
  `psi(g)` makes the goal more salient. In `joint` these inputs drift with the
  representation. On play data uniform hindsight goals barely inform the
  current action, so the BC flow may also be goal-blind: watch
  `flow/goal_sensitivity_val`.

## Locomotion configs

`antmaze_*`, `humanoidmaze_*` and `antsoccer_arena_navigate` target the
navigate datasets, where CRL's Monte Carlo critic has goals on the same
trajectory and no stitching is required. None of these settings has a CRAFT
learning result yet.

| Setting | Value | Source / rationale |
| --- | --- | --- |
| `discount` | 0.99; 0.995 for `antmaze-giant` and all `humanoidmaze` | OGBench CRL commands (`impls/hyperparameters.sh`). Mean goal offset 100 / 200 steps |
| `batch_size`, `learning_rate` | 1024, 3e-4 | OGBench CRL defaults |
| Capacity | goal encoder 512x3, head 512x1, embedding 256; state encoder 256x2, action encoder 256; flow and actor 512x4 (FQL) | Reference CRL uses 512x3 MLPs and 512-d embeddings; widened from the manipulation configs for 29-69-D states. About 4.4M representation parameters |
| `latent_dim` | 12 (ant, 8-D actions), 24 (humanoid, 21-D actions) | Same rule as manipulation (`Z - 2` free dimensions >= action dim + 1); unvalidated |
| `distill_weight` | 1; 3 for antsoccer | The `zgen` `bc_weight`: OGBench CRL `alpha` is 0.1 for ant/humanoid navigate and for `cube-single-noisy` (where CRAFT measured 1), 0.3 for antsoccer: same ratio. Approximate, since OGBench BC is a log-likelihood over actions and the FQL term a distillation MSE in latent units. FQL's own per-task `alpha` (10 ant, 30 humanoid, unnormalized Q) is not transferable |
| `execution_length` | 1 | Closed-loop control; the humanoid falls without feedback. The open-loop chunk is an evaluation ablation |
| `chunk_length` | 5 | Unchanged from manipulation |

If a run fails, read in this order before changing the method:
`critic/auc_500_val` / `auc_1000_val` (horizon), `balance/crl_to_rec_val`,
`actor/score_gain_val` and `actor/action_mse_rel_val` (guidance vs BC), then
evaluation. Sweep, per task and with 3 seeds: `distill_weight` in {0.3, 1, 3},
`execution_length` in {1, chunk_length}, `reconstruction_weight` in {0.25, 1};
`discount` 0.995 for large mazes if long-range AUC is near 0.5.

## Diagnostics to read before conclusions

Success alone is insufficient. The [README metrics table](../README.md#metrics)
lists what each logged metric diagnoses; also compare multiple seeds and compute.
