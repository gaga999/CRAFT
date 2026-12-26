# Direct-action chunk-length ablation

This ablation asks whether the [direct-action CVAE](method.md#direct-action-cvae)
(`agent.actor_output: action`) can generate chunks of H = 10, 25 or 50 actions.
It covers the ten tasks of the latent ablation on the `chunk_length_ablation`
branch. H = 50 ran only on the two Cube Single tasks. A policy generates H
actions, executes the first h, then replans.

- Cube Single and Puzzle 3×3 Play match (within one standard error) or beat the
  published H = 5 score at H = 10, and at H = 25 with h = 5. H = 50 on Cube
  Single falls short.
- Scene Play and Cube Double Noisy at H = 10 also score at or above H = 5. On Scene
  Play the new training options, not the longer chunk, explain the gain (see
  [Limitations](#limitations)).
- Cube Double Play, Scene Noisy, Puzzle 3×3 Noisy and Puzzle 4×4 lose success as
  H grows, and stay below H = 5 at both lengths.
- At H = 10 and h = 5, direct action trails latent generation on nine of ten
  tasks, by under one point on Cube Single Noisy. Puzzle 4×4 Noisy is the exception.
- Executing a whole chunk of 25 or 50 actions always costs success.

## Protocol

Training used seed 0. Selection had three stages, fixed before any held-out
result was seen:

1. **Tuning:** seed 0, 20 episodes per task, every 50k updates (25k on Cube
   Single Noisy). The three best checkpoints per task and H advance, scored by the mean of
   h = 5 and h = 10. Raw and averaged (EMA) weights are separate candidates.
2. **Selection:** seed 12345, 50 episodes per task, same score. The best is locked.
3. **Fresh:** seed 777, 50 episodes per task (250 in total).

The evaluation modes are fixed per task: the
policy mean for Cube Single and Cube Double Noisy, one policy sample for Cube
Double Play, Scene and Puzzle 3×3 Noisy, and the mean with the critic choosing
among 8 candidates for Puzzle 3×3 Play and Puzzle 4×4.

**Two exceptions.** Cube Double Play and Scene Play at H = 10 were first locked
on other checkpoints and scored on seed 777. Later runs with a larger `kl_weight` then
won on seed 12345 and replaced them. The first locks scored 29.2 / 21.6 and
47.2 / 36.4 (h = 5 / 10). The decision to train further did follow the first
Fresh results, so these two rows are not strictly single-use.

## Fresh success

Values are percentages; one standard error is at most 3.2 points. The
H = 5 column is the [Fresh score of the direct-action study](cvae_action_tuning.md),
which used the same seed-777 protocol.

| Task | H = 5 | H | h = 5 | h = 10 | h = 25 | h = 50 | Step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cube Single Play | 94.0 | 10 | 94.8 | 97.2 | | | 100k |
| | | 25 | 92.4 | 92.8 | 61.6 | | 200k |
| | | 50 | 80.4 | 78.8 | 29.6 | 52.0 | 200k |
| Cube Single Noisy | 90.0 | 10 | 98.0 | 88.8 | | | 125k |
| | | 25 | 93.6 | 76.0 | 24.4 | | 75k |
| | | 50 | 86.4 | 67.6 | 23.6 | 14.4 | 75k |
| Cube Double Play | 52.0 | 10 | 33.6 | 19.6 | | | 300k |
| | | 25 | 16.0 | 11.6 | 6.8 | | 150k |
| Cube Double Noisy | 10.0 | 10 | 11.2 | 14.4 | | | 250k |
| | | 25 | 3.6 | 4.0 | 2.8 | | 150k |
| Scene Play | 36.4 | 10 | 52.0 | 50.0 | | | 150k |
| | | 25 | 38.4 | 18.0 | 0.0 | | 100k |
| Scene Noisy | 20.8 | 10 | 18.8 | 15.2 | | | 100k |
| | | 25 | 13.2 | 9.2 | 6.0 | | 50k |
| Puzzle 3×3 Play | 41.6 | 10 | 69.6 | 65.6 | | | 200k |
| | | 25 | 65.2 | 50.8 | 19.2 | | 250k |
| Puzzle 3×3 Noisy | 92.0 | 10 | 60.4 | 41.2 | | | 400k |
| | | 25 | 24.0 | 21.2 | 0.8 | | 150k |
| Puzzle 4×4 Play | 80.0 | 10 | 44.4 | 59.2 | | | 300k |
| | | 25 | 48.8 | 35.2 | 7.2 | | 200k |
| Puzzle 4×4 Noisy | 71.2 | 10 | 64.4 | 41.2 | | | 250k |
| | | 25 | 48.0 | 18.4 | 3.2 | | 300k |

The H = 5 runs used neither weight averaging nor the options below, so a difference
between H = 5 and a longer chunk also contains their effect.

## Selected settings

Each run starts from the task's file in
[`configs/cvae_action_tuned`](../configs/cvae_action_tuned). Unless noted, it adds
`policy_ema=0.999` and `kl_reference=prior_ema`. β is `kl_weight`, γ is
`data.discount`. *Goal noise* sets `critic_goal_noise`, `policy_goal_noise` and
`goal_noise_spread` to 1. *Consistency* sets `goal_consistency=1` and
`goal_neighbor_steps=40`. See
[the options](method.md#options-for-long-action-chunks).

| Task | H | `target_kl` | Other changes | Weights |
|---|---:|---:|---|---|
| Cube Single Play | 10 | 0.15 | no EMA, current prior as reference | raw |
| | 25 | 0.15 | actor and prior learning rate 1e-4 | raw |
| | 50 | 0.15 | actor and prior learning rate 1e-4 | EMA |
| Cube Single Noisy | 10 | 0.10 | prior learning rate 1e-4, current prior as reference | raw |
| | 25, 50 | 0.04 | prior learning rate 1e-4 | EMA |
| Cube Double Play | 10 | 0.30 | goal noise, β 0.3 (from 0.1) | EMA |
| | 25 | 0.20 | goal noise | EMA |
| Cube Double Noisy | 10 | 0.40 | consistency, `actor_near_fraction=0.5` | EMA |
| | 25 | 0.20 | consistency, `actor_near_fraction=0.5` | EMA |
| Scene Play | 10 | 0.30 | goal noise, β 0.3 (from 0.01), γ 0.97 (from 0.95) | EMA |
| | 25 | 0.30 | goal noise | EMA |
| Scene Noisy | 10 | 0.25 | goal noise, consistency | raw |
| | 25 | 0.20 | goal noise, consistency | EMA |
| Puzzle 3×3 Play | 10 | 0.25 | current prior as reference | EMA |
| | 25 | 0.25 | none | EMA |
| Puzzle 3×3 Noisy | 10, 25 | 0.50 | β 0.3 (from 0.01), γ 0.97 (from 0.95) | raw |
| Puzzle 4×4 Play | 10 | 0.50 | none | EMA |
| | 25 | 0.30 | none | EMA |
| Puzzle 4×4 Noisy | 10 | 0.25 | β 0.3 (from 0.1), γ 0.97 (from 0.98) | raw |
| | 25 | 0.30 | β 0.3, γ 0.97 | EMA |

## Comparison with latent generation

Both columns are the **selection** scores (seed 12345, 50 episodes per task),
because the latent ablation has no seed-777 results. Both are therefore optimistic. The
latent row is the one with the best h = 5 score in that document's main tables. Its
extra snapshots reach higher at H = 10 on Cube Double Noisy (54.4 / 38.8) and Cube
Double Play (57.6 / 57.2). Entries read h = 5 / 10 / 25 / 50.

| Task | H | Latent | Action |
|---|---:|---:|---:|
| Cube Single Play | 10 | 98.8 / 99.2 | 94.4 / 97.2 |
| | 25 | 99.2 / 100.0 / 94.4 | 90.4 / 92.4 / 57.2 |
| | 50 | 98.0 / 74.8 / 4.0 / 1.2 | 81.2 / 80.0 / 28.4 / 41.6 |
| Cube Single Noisy | 10 | 100.0 / 99.2 | 99.2 / 90.8 |
| | 25 | 100.0 / 98.0 / 37.2 | 95.2 / 77.6 / 25.2 |
| Cube Double Play | 10 | 54.8 / 50.4 | 34.4 / 22.8 |
| | 25 | 43.6 / 57.6 / 21.6 | 12.8 / 17.6 / 6.4 |
| Cube Double Noisy | 10 | 37.6 / 31.2 | 10.4 / 15.2 |
| | 25 | 31.6 / 27.2 / 10.8 | 6.8 / 3.6 / 0.8 |
| Scene Play | 10 | 71.6 / 70.0 | 53.6 / 45.2 |
| | 25 | 66.0 / 59.6 / 15.2 | 38.8 / 22.4 / 1.2 |
| Scene Noisy | 10 | 55.2 / 54.4 | 19.2 / 16.0 |
| | 25 | 37.2 / 43.2 / 25.6 | 14.4 / 9.6 / 6.8 |
| Puzzle 3×3 Play | 10 | 90.4 / 85.6 | 76.8 / 72.8 |
| | 25 | 91.2 / 53.6 / 36.0 | 71.6 / 48.4 / 15.6 |
| Puzzle 3×3 Noisy | 10 | 97.6 / 66.0 | 62.4 / 41.6 |
| | 25 | 22.0 / 19.2 / 10.4 | 15.6 / 22.8 / 1.6 |
| Puzzle 4×4 Play | 10 | 76.4 / 58.8 | 40.8 / 64.0 |
| | 25 | not run | 56.4 / 37.2 / 8.0 |
| Puzzle 4×4 Noisy | 10 | 37.2 / 17.6 | 62.8 / 37.6 |
| | 25 | not run | 55.2 / 22.8 / 5.2 |

At H = 10 the ten-task mean at h = 5 is 72.0 for latent and 55.4 for action.
Settings are not matched between the columns:

- Search budgets, training lengths and weight averaging differ.
- The latent runs used goal noise 0.5 on Puzzle 3×3 Play; the action runs used
  none. The action runs used goal noise on Cube Double Play; the latent runs did not.
- Evaluation modes differ on Cube Double Noisy (latent one sample, action mean)
  and Puzzle 3×3 Play (latent one sample, action mean with 8 candidates).

## Diagnostic: policy mean instead of a sample

Each generated action has independent Gaussian noise, so a long sampled chunk is
jittery. This table evaluates the locked sample-mode checkpoints with the policy
mean on seed 777. It is **not** part of the results: checkpoints were not
selected for it and the evaluation mode was not changed. Entries read h = 5 / 10 / 25.

| Task | H | Sample | Mean |
|---|---:|---:|---:|
| Cube Double Play | 10 | 33.6 / 19.6 | 53.2 / 37.2 |
| | 25 | 16.0 / 11.6 / 6.8 | 31.2 / 26.0 / 14.8 |
| Scene Play | 10 | 52.0 / 50.0 | 80.4 / 74.0 |
| | 25 | 38.4 / 18.0 / 0.0 | 58.8 / 47.2 / 1.2 |
| Scene Noisy | 10 | 18.8 / 15.2 | 27.6 / 23.6 |
| | 25 | 13.2 / 9.2 / 6.0 | 19.2 / 18.0 / 16.8 |
| Puzzle 3×3 Noisy | 10 | 60.4 / 41.2 | 68.0 / 24.4 |
| | 25 | 24.0 / 21.2 / 0.8 | 1.2 / 6.8 / 0.0 |

Sampling costs up to 32 points on Cube Double Play and Scene Play, and
more at H = 10 than in the retrained H = 5 runs (about 10 points). Part of the loss at long H there thus comes from
the sampling mode. The mean fails on Puzzle 3×3 Noisy at H = 25, so it is not a
universal replacement. A new study could choose the mode per task on tuning seeds.

## What tuning showed

- **`target_kl` has a narrow usable range.** Too large a target lets the actor
  exploit the critic. When KL stays above too small a target, alpha grows without
  bound and success collapses. On Cube Double Play H = 10 a tighter target fell
  from about 12 to 0–1 by 200k. Cube Single Noisy H = 25 and 50 (0.04) diverged after 75–100k.
- **An averaged prior as KL reference** delays that failure but does not prevent it.
- **β 0.3 with γ 0.97** raised the best tuning score at h = 5 from about 20 to 60 on
  Puzzle 3×3 Noisy H = 10 and from 36 to 63 on Puzzle 4×4 Noisy H = 10. It gave no overall gain on
  Puzzle 4×4 Play H = 10. On Scene Play H = 10 selection rose from 44.6 to 49.4
  (mean of h = 5 and 10).
- **More updates rarely helped.** Puzzle 3×3 Noisy H = 10 gained nothing between
  400k and 600k, and Cube Double Play H = 10 had no clear gain up to 450k.

Attempts that did not lead to a locked result (tuning seed only):

| Task, H | Attempt | Outcome |
|---|---|---|
| Puzzle 3×3 Noisy, 10 | Original β and γ, `target_kl` 0.5 or 1 | At most 20; stopped |
| Puzzle 3×3 Noisy, 25 | β 0.3, γ 0.97 | Plateau; stopped near 210k of 300k |
| Scene Noisy, 25 | `target_kl` 0.2 or 0.4 | Declining; stopped near 160k of 300k |
| Scene Noisy and Cube Double Noisy, 10 | Prior learning rate 1e-4 | No gain |
| Scene Play, 25 | `target_kl` 0.45 | At most 29 / 21 |
| Cube Double Play, 10 | β 0.3 with γ 0.97 | At most 32 / 18, no better than γ 0.95 |

## Limitations

- **One training seed.** The standard errors cover evaluation episodes only.
- **Early stopping matters.** Several locked checkpoints precede a decline, so the
  listed step is part of the setting.
- **Selection favours short execution.** The score uses h = 5 and 10, so h = 25
  and 50 are reported for a checkpoint not chosen for them.
- **H = 5 lacks the new options.** Retraining H = 5 with weight averaging and similar
  options gave 48.4 on Cube Double Play, 15.2 on Cube Double Noisy, 58.8 on Scene Play
  and 29.2 on Scene Noisy. With matched options, H = 10 is therefore not better than
  H = 5 on these tasks. The other tasks were not retrained, so the Puzzle 3×3 Play
  gain may also come from weight averaging.
- H = 25 on the harder tasks had one or two settings each. Those scores are the
  best found, not a limit of the method.

## Reproduction

Write one line per run in a jobs file, for example Scene Play H = 10:

```text
d configs/cvae_action_tuned/scene_play.yaml agent.chunk_length=10 agent.mixed_precision=true agent.decoder_batch_size=512 evaluation.execution_length=5 agent.policy_ema=0.999 agent.kl_reference=prior_ema agent.critic_goal_noise=1.0 agent.policy_goal_noise=1.0 agent.goal_noise_spread=1.0 agent.kl_weight=0.3 agent.target_kl=0.3 data.discount=0.97
```

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/sweep.py scene.jobs \
  --out runs/scene_h10 --steps 200000 --eval-interval 50000
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate_snapshots.py runs/scene_h10 \
  --episodes 50 --seed 777 --keep --once --variants ema+sample:1:5,ema+sample:1:10
```

A variant reads `weights[+sample]:candidates:h`. Every run used
`mixed_precision=true` and `decoder_batch_size=512`. The
locked checkpoints, settings and scores are in `runs/final_act_hz` (untracked; start
with its `README.md`). Tuning runs are in `runs/act_hz`.
