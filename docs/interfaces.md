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
- Actor: `(s, g[, condition]) -> z_hat`, normalized like `z`; `condition` is the
  detached `psi(g)` and/or `e_s(s)` named by `actor_inputs`. Guided by
  `score(s, latent(s, decode(s, z_hat)), g)` (`guidance: reencoded`). Inference is
  `decode(s, actor(s, g, condition))`; no dataset action or randomness is used.
  With `actor_output: action` the actor returns `A_hat [B,H,A]` in (-1, 1) via
  tanh, is guided by `score(s, latent(s, A_hat), g)`, regresses dataset chunks,
  and inference is `actor(s, g, condition)`; the decoder is still trained but
  never on the actor's path. Only the actor's last layer shape differs.
- `action_representation: none` (online only) replaces the representation with
  `phi = encoder([s; flatten(A)])` and the same `psi`, logits and `b`;
  `score(s, A, g)` takes the chunk. There is no latent, decoder, reconstruction
  or update noise; the actor is the `actor_output: action` actor. Critic
  updates touch only the state-action encoder, goal encoder, `t` and `b`.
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
- Online (docs/online.md): the agent sees `state = obs[:state_dim]` and goals
  `obs[goal_indices]` of a later stored state (`goal_dim` may differ from the
  state dimension). Replay rows are (pre-step obs, executed action, post-step
  trajectory id). Batches keep the keys above, and chunks and goals never
  leave a trajectory. Collection and replay sampling use their own raw-key
  streams, and evaluation resets come from the evaluation engine. Updates
  are `joint`, and a rollout is committed together with its updates or not
  at all. The CRL baseline (`method: crl`) shares the env, schedule, streams,
  evaluator and checkpoint lifecycle; its learner tree is the upstream
  `TrainingState`, stored in the checkpoint's `agent` entry. Saved CRL
  configs without `crl.chunk_length` are read as 1 (upstream CRL).
- Mode: `craft --config` dispatches on the YAML `mode` (`offline` default,
  `online`) and, online, `method` (`craft`, `crl`). Saved offline configs
  without `mode` are read as `offline`.
