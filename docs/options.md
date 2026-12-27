# Options

Every key is set in the YAML config or as a `key=value` override on the command line.
Defaults and validation are in [`config.py`](../src/craft/config.py); reasons and
measurements are in [method.md](method.md).

## CVAE (`method: cvae`)

Defaults keep the plain baseline:

| Key | Effect |
| --- | --- |
| `data.far_fraction`, `data.far_discount` | Share of critic goals drawn with a longer horizon |
| `data.actor_near_fraction`, `data.actor_near_discount` | Share of prior/actor goals drawn geometrically near the state |
| `data.anchors_per_episode` | Anchors per sampled episode; > 1 adds same-episode negatives |
| `agent.critic_ensemble` | Critic heads; guidance reads their minimum |
| `agent.mixed_precision`, `agent.decoder_batch_size` | Cheaper steps: bfloat16 token blocks; decoder passes on a batch prefix |
| `agent.policy_ema` | Evaluate averaged weights |
| `evaluation.latent`, `evaluation.candidates` | Execute the mean or a sample; best of N latents under the critic |

Goal noise, goal consistency and the other goal-side options are listed under
[goal-side training options](method.md#goal-side-training-options), and the
options for long chunks under
[long action chunks](method.md#options-for-long-action-chunks).

## Deterministic actor (`method: craft`)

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
features.

| Key | Values | Effect |
| --- | --- | --- |
| `<component>_width`, `<component>_depth` | component: `action_encoder`, `state_encoder`, `goal_encoder`, `head`, `decoder`, `actor` | Capacity per component (`decoder_width`; `action_encoder_depth` is Mixer blocks; others are MLP hidden layers). Defaults reproduce the earlier shared-width model |
| `similarity` | `cosine` (default), `dot` | Critic logit form; `max_scale` applies to `cosine` only |
| `contrastive_loss` | `balanced_binary_nce` (default), `binary_nce`, `infonce` | Critic objective. Balanced: `0.5 * (mean positive + mean negative)` sigmoid loss, bias initialized at 0. `binary_nce` sums the B-1 negatives per anchor (bias `-log(B-1)`); runs saved before this option load as `binary_nce` |
| `contrastive_symmetric` | `false` (default), `true` | Also apply the loss over goals (logits transposed) and average |
| `actor_inputs` | subset of `goal_embedding`, `state_embedding` | Extra detached actor inputs `psi(g)` and `e_s(s)` |
| `guidance` | `reencoded` (default), `latent`, `none` | Critic term: score of the re-encoded executed chunk, of `z_hat` itself (exploitable ablation), or none (BC only; the score is a metric under stop-gradient; needs `bc_weighting: none`) |
| `actor_output` | `latent` (default), `action` | Actor generates `z_hat` for the decoder, or the tanh action chunk directly (BC on dataset chunks; not with `guidance: latent`). See [the comparison](craft_direct_action.md) |
| `bc_space` | `output` (default), `action`, `latent` | BC on the executed chunk vs the dataset chunk (`action`), or on the actor latent (`z_hat`, or `E(s, A_hat)` for the action output) vs the dataset latent (`latent`); `output` is the actor's own space. See [BC-space ablation](usage.md#actor-bc-2x2-ablation) |
| `action_execution` | `direct` (default), `reconstructed` | Action output only: execute `A_hat`, or its reconstruction `D(s, E(s, A_hat))` in training (critic score `E(s, D(s, E(s, A_hat)))`, action-space BC) and evaluation alike; latent BC stays on `E(s, A_hat)`. |
| `bc_normalization` | `none` (default), `variance` | Divide BC by the batch data variance of its target space, so `bc_weight` means the same in both spaces |
| `bc_weighting` | `none` (default), `advantage` | Per-sample BC weight `w = min(exp(advantage_beta * A), advantage_max_weight)`, `A = (score(s, z_data, g) - baseline) / sg(mean abs score)` |
| `advantage_baseline` | `actor` (default), `batch` | `actor`: the actor's own guided score per sample. `batch`: the batch-mean dataset score, which mixes states and goals and so also favours easy goals |
