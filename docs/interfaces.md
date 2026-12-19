# Contracts

- Data: observations `[B,O]`, action_chunks `[B,H,A]`, value_goals `[B,O]`
  (geometric future, optionally a two-horizon mixture; CRL), actor_goals `[B,O]` (uniform future, optionally part near; actor). Sampling
  is episode-safe float32; chunks never cross episodes. Worker threads only
  gather; one private RNG plans samples; the checkpointed sampler advances only
  after an accepted update.
- Representation: `latent(s, A) -> z [B,H,Z]` with mean 0 and RMS 1 per token;
  `phi`, `psi` `[B,D]` (unit for `cosine`, raw for `dot`); `decode(s, z) -> [B,H,A]`
  in (-1, 1) via tanh; `logits = temperature * phi.psi + b` with temperature
  `min(exp(log_scale), max_scale)` (cosine) or `1/sqrt(D)` (dot);
  `score(s, z, g)` is the logit without `b`.
- Actor: `(s, g[, condition]) -> z_hat`, normalized like `z`; `condition` is the
  detached `psi(g)` and/or `e_s(s)` named by `actor_inputs`. Guided by
  `score(s, latent(s, decode(s, z_hat)), g)` (`guidance: reencoded`). Inference is
  `decode(s, actor(s, g, condition))`; no dataset action or randomness is used.
  With `actor_output: action` the actor returns `A_hat [B,H,A]` in (-1, 1) via
  tanh, is guided by `score(s, latent(s, A_hat), g)`, regresses dataset chunks,
  and inference is `actor(s, g, condition)`; the decoder is still trained but
  never on the actor's path. Only the actor's last layer shape differs.
  `bc_space` moves BC to the other space without changing guidance or
  inference: `latent` regresses `z_hat` or `latent(s, A_hat)` on `sg(z)`,
  `action` regresses the executed chunk on the dataset chunk;
  `bc_normalization: variance` divides it by the batch data variance of its
  target. `action_execution: reconstructed` (action output) executes
  `decode(s, latent(s, A_hat))` in training and evaluation: the critic scores
  its re-encoding, action-space BC compares it with the dataset chunk, latent
  BC stays on `latent(s, A_hat)`, and gradients pass the fixed round trip.
  `guidance: none` leaves the critic term out of the actor loss; the
  score is computed under stop-gradient for metrics only.
- Ownership: CRL updates encoder, state/goal encoders, head, `t`, `b`;
  reconstruction updates encoder and decoder; actor loss updates only the actor.
  All gradients of one step use pre-update parameters; `joint` equals the
  separate stages' updates (up to XLA rounding).
- Updates are pure functions of split NNX state, committed only if every
  gradient, metric and input is finite. The only training randomness is the
  latent noise (one sample per step, read by the head and the decoder), drawn
  from the checkpointed `updates` stream only in
  stages that train reconstruction; a rejected update rolls it back.
- Checkpoint v6 holds both models, both (AdamW) optimizers, step and both RNG
  streams; resume restores everything and rejects optimizer layouts from older
  code. `init.checkpoint` copies selected module parameters only, so earlier v6
  runs can still initialize new runs. Saved configs without `actor_output`
  are read as `latent`; `actor` copies require equal `actor_output`.

## CVAE (`agent.method: cvae`)

- Representation: `posterior(s, A) -> (mu, log_std) [B,H,Z]`; `latent(s, A) =
  mu` (no LayerNorm). `phi`, `score`, `decode` as above; `phi` reads `mu`, so
  it is a function of `(s, A)` only.
- Prior and actor: `(s, g[, condition]) -> (mu, log_std) [B,H,Z]`,
  `log_std` smoothly bounded to (-10, 2); `condition` is the detached features
  named by `policy_inputs`. Policy: `decode(s, mu)` (`evaluation.latent:
  mean`) or `decode(s, mu + std * eps)` with the evaluation key (`sample`);
  `evaluation.policy` selects actor or prior.
- Ownership: representation optimizer: CRL + rec + KL(q || N(0, I)); prior:
  KL(sg q || p), never reaching the encoder; actor: guidance + sg(alpha) KL(pi || sg p); alpha: dual. `representation`
  trains representation and prior; `actor` trains actor and alpha; `joint`
  all. Training randomness: one posterior draw (representation stages) and
  one actor draw (actor stages) per step from `updates`.
- `actor_initialized` (checkpointed) records the one-time prior-to-actor copy;
  `init.modules` containing `actor` sets it.
