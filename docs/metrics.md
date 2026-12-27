# Metrics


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
