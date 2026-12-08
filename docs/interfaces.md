# Contracts

- Data: observations `[B,O]`, action_chunks `[B,H,A]`, value_goals `[B,O]`
  (geometric future, CRL), actor_goals `[B,O]` (uniform future, actor). Sampling
  is episode-safe float32; chunks never cross episodes. Worker threads only
  gather; one private RNG plans samples; the checkpointed sampler advances only
  after an accepted update.
- Representation: `latent(s, A) -> z [B,H,Z]` with mean 0 and RMS 1 per token;
  `phi`, `psi` `[B,D]` (unit for `cosine`, raw for `dot`); `decode(s, z) -> [B,H,A]`
  in (-1, 1) via tanh; `logits = temperature * phi.psi + b` with temperature
  `min(exp(log_scale), max_scale)` (cosine) or `1/sqrt(D)` (dot);
  `score(s, z, g)` is the logit without `b`.
- Policy (FQL): flow `v(s, g, x_t, t[, condition])` and one-step actor
  `mu(s, g, eps[, condition])`, both `[B,H,D]` with `D = Z` (`actor_output:
  latent`) or `A` (`action`); `condition` is the detached `psi(g)` and/or
  `e_s(s)` named by `actor_inputs`. Executable outputs are projected:
  parameter-free LayerNorm for latents, clip to [-1, 1] for actions; latents
  are decoded. The teacher is the projected `flow_steps` Euler solution from
  `eps`; the actor is distilled to it with the same `eps` (latent: after the
  projection; action: before clipping, as FQL) and guided by
  `score(s, latent(s, executed chunk), g)` (`guidance: reencoded`). Inference
  draws `eps ~ N(0, I)` from the evaluation key and runs the actor
  (`evaluation.policy: actor`) or the Euler flow (`flow`); no dataset action
  is used. The decoder is trained in both modes but is on the policy path only
  for latents.
- Ownership: CRL updates encoder, state/goal encoders, head, `t`, `b`;
  reconstruction updates encoder and decoder; flow matching (target detached)
  updates only the flow; the actor loss (teacher detached) only the actor.
  All gradients of one step use pre-update parameters; `joint` equals the
  separate stages' updates (up to XLA rounding).
- Updates are pure functions of split NNX state, committed only if every
  gradient, metric and input is finite. Every update draws one key from the
  checkpointed `updates` stream, split into the latent noise (one sample, read
  by the head and the decoder; used only in stages that train the
  representation), flow noise/time and actor noise, so `actor` and `joint`
  stages draw identical policy noise; a rejected update rolls it back.
- Checkpoint v7 holds the representation, flow and actor, their three (AdamW)
  optimizers, step and both RNG streams; resume restores everything and
  rejects other layouts. `init.checkpoint` copies selected module parameters
  only (`representation`, `flow`, `actor`); `flow`/`actor` copies require equal
  `actor_output` and `actor_inputs`. v6 checkpoints (deterministic actor) may
  initialize `representation` only.
