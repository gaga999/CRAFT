# Direct-action chunk-length ablation

This ablation asks whether the [direct-action CVAE](method.md#direct-action-cvae)
(`agent.actor_output: action`) can generate chunks of H = 10, 25 or 50 actions.
It covers the ten tasks of the latent ablation on the `chunk_length_ablation`
branch. H = 50 ran only on the two Cube Single tasks. A policy generates H
actions, executes the first h, then replans.

- Cube Single and Puzzle 3×3 Play match (within one standard error) or beat the
  published H = 5 score at H = 10, and at H = 25 with h = 5. H = 50 on Cube
  Single falls short.
- Scene Play beats the published H = 5 score at H = 10, and at H = 25 with h = 5 or 10.
  Cube Double Play and Cube Double Noisy score at or above it at H = 10 only, with
  h = 5 for the former. The H = 5 runs lacked the new training options (see
  [Limitations](#limitations)).
- Scene Noisy, Puzzle 3×3 Noisy and Puzzle 4×4 lose success as H grows. All score
  below H = 5, though Scene Noisy and Puzzle 4×4 Noisy at H = 10 are within two standard errors.
- Narrowing the actor's reference distribution (`kl_reference_std=0.5`) gave the largest
  late gain, on Scene Play and Cube Double Play. It was not tried on the other tasks.
- At H = 10 and h = 5, direct action trails latent generation on eight of ten
  tasks, by under one point on Cube Single Noisy. Cube Double Play and Puzzle 4×4
  Noisy are the exceptions.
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

**Four exceptions.** Scene Play and Cube Double Play were locked more than once.
Later runs won on seed 12345 and replaced the earlier locks, whose seed-777 scores were:

| Task | H | Superseded locks, h = 5 / 10 / 25 |
|---|---:|---|
| Scene Play | 10 | 47.2 / 36.4, then 52.0 / 50.0 |
| | 25 | 38.4 / 18.0 / 0.0 |
| Cube Double Play | 10 | 29.2 / 21.6, then 33.6 / 19.6 |
| | 25 | 16.0 / 11.6 / 6.8 |

The decision to train further followed those Fresh results and the diagnostic
below, so these four rows are not strictly single-use. They also had more tuning
than the other tasks.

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
| Cube Double Play | 52.0 | 10 | 58.0 | 39.2 | | | 300k |
| | | 25 | 22.8 | 16.0 | 14.4 | | 200k |
| Cube Double Noisy | 10.0 | 10 | 11.2 | 14.4 | | | 250k |
| | | 25 | 3.6 | 4.0 | 2.8 | | 150k |
| Scene Play | 36.4 | 10 | 72.4 | 71.6 | | | 150k |
| | | 25 | 71.6 | 51.2 | 7.2 | | 150k |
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
`goal_neighbor_steps=40`. *Narrow reference* sets `kl_reference_std=0.5`. See
[the options](method.md#options-for-long-action-chunks).

| Task | H | `target_kl` | Other changes | Weights |
|---|---:|---:|---|---|
| Cube Single Play | 10 | 0.15 | no EMA, current prior as reference | raw |
| | 25 | 0.15 | actor and prior learning rate 1e-4 | raw |
| | 50 | 0.15 | actor and prior learning rate 1e-4 | EMA |
| Cube Single Noisy | 10 | 0.10 | prior learning rate 1e-4, current prior as reference | raw |
| | 25, 50 | 0.04 | prior learning rate 1e-4 | EMA |
| Cube Double Play | 10, 25 | 0.80 | narrow reference, goal noise, β 0.3 (from 0.1) | EMA |
| Cube Double Noisy | 10 | 0.40 | consistency, `actor_near_fraction=0.5` | EMA |
| | 25 | 0.20 | consistency, `actor_near_fraction=0.5` | EMA |
| Scene Play | 10, 25 | 0.80 | narrow reference, goal noise, β 0.3 (from 0.01), γ 0.97 (from 0.95) | EMA |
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
| Cube Double Play | 10 | 54.8 / 50.4 | 58.8 / 43.2 |
| | 25 | 43.6 / 57.6 / 21.6 | 22.0 / 22.0 / 12.4 |
| Cube Double Noisy | 10 | 37.6 / 31.2 | 10.4 / 15.2 |
| | 25 | 31.6 / 27.2 / 10.8 | 6.8 / 3.6 / 0.8 |
| Scene Play | 10 | 71.6 / 70.0 | 67.2 / 72.8 |
| | 25 | 66.0 / 59.6 / 15.2 | 71.2 / 52.4 / 6.0 |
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

At H = 10 the ten-task mean at h = 5 is 72.0 for latent and 59.2 for action.
Settings are not matched between the columns:

- Search budgets, training lengths and weight averaging differ. The narrow reference
  was used only by the action runs on Scene Play and Cube Double Play.
- The latent runs used goal noise 0.5 on Puzzle 3×3 Play; the action runs used
  none. The action runs used goal noise on Cube Double Play; the latent runs did not.
- Evaluation modes differ on Cube Double Noisy (latent one sample, action mean)
  and Puzzle 3×3 Play (latent one sample, action mean with 8 candidates).

## Diagnostic: policy mean instead of a sample

Each generated action has independent Gaussian noise, so a long sampled chunk is
jittery. This table evaluates the locked sample-mode checkpoints, and the locks they
superseded, with the policy mean on seed 777. It is **not** part of the results: checkpoints were not
selected for it and the evaluation mode was not changed. Entries read h = 5 / 10 / 25.

| Task | H | Sample | Mean |
|---|---:|---:|---:|
| Cube Double Play | 10, superseded | 33.6 / 19.6 | 53.2 / 37.2 |
| | 10 | 58.0 / 39.2 | 53.6 / 39.2 |
| | 25, superseded | 16.0 / 11.6 / 6.8 | 31.2 / 26.0 / 14.8 |
| | 25 | 22.8 / 16.0 / 14.4 | 20.8 / 23.2 / 18.4 |
| Scene Play | 10, superseded | 52.0 / 50.0 | 80.4 / 74.0 |
| | 10 | 72.4 / 71.6 | 72.0 / 78.0 |
| | 25, superseded | 38.4 / 18.0 / 0.0 | 58.8 / 47.2 / 1.2 |
| | 25 | 71.6 / 51.2 / 7.2 | 73.6 / 54.8 / 11.2 |
| Scene Noisy | 10 | 18.8 / 15.2 | 27.6 / 23.6 |
| | 25 | 13.2 / 9.2 / 6.0 | 19.2 / 18.0 / 16.8 |
| Puzzle 3×3 Noisy | 10 | 60.4 / 41.2 | 68.0 / 24.4 |
| | 25 | 24.0 / 21.2 / 0.8 | 1.2 / 6.8 / 0.0 |

Sampling cost the superseded locks up to 32 points. This motivated the narrow
reference, which lets the actor reduce its own noise in training and leaves the
evaluation mode unchanged. It nearly closed the gap. At H = 10 the mean itself did not
clearly improve, so the gain there is mostly lower sampling noise. The mean fails on
Puzzle 3×3 Noisy at H = 25, so it is not a universal replacement.

## What tuning showed

- **`target_kl` has a narrow usable range.** Too large a target lets the actor
  exploit the critic. When KL stays above too small a target, alpha grows without
  bound and success collapses. On Cube Double Play H = 10 a tighter target fell
  from about 12 to 0–1 by 200k. Cube Single Noisy H = 25 and 50 (0.04) diverged after 75–100k.
- **A narrow reference (`kl_reference_std` 0.5, `target_kl` 0.8)** raised selection from 49.4
  to 70.0 on Scene Play H = 10 and from 28.6 to 51.0 on Cube Double Play H = 10 (mean of
  h = 5 and 10). `target_kl` changed with it. At H = 25 selection rose from 30.6 to 61.8 and
  from 15.2 to 22.0, but β (and γ on Scene Play) changed too, so that gain is not isolated.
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
| Scene Play and Cube Double Play, 10 and 25 | Narrow reference with `target_kl` 1.4 | Lower mean of h = 5 and 10 than 0.8 in all four cases |
| Puzzle 4×4 Play, 10 and 25 | Extension to 350k | No clear gain |
| Cube Double Play, 10 | β 0.3 with γ 0.97 | At most 32 / 18, no better than γ 0.95 |

## Limitations

- **One training seed.** The standard errors cover evaluation episodes only.
- **Early stopping matters.** Several locked checkpoints precede a decline, so the
  listed step is part of the setting.
- **Selection favours short execution.** The score uses h = 5 and 10, so h = 25
  and 50 are reported for a checkpoint not chosen for them.
- **H = 5 lacks the new options.** Retraining H = 5 with weight averaging and similar
  options, but without the narrow reference, gave 48.4 on Cube Double Play, 15.2 on Cube
  Double Noisy, 58.8 on Scene Play and 29.2 on Scene Noisy. H = 5 with the narrow reference
  was not run, so the higher H = 10 scores do not show that longer chunks are better.
  The other tasks were not retrained, so the Puzzle 3×3 Play gain may also come
  from weight averaging.
- H = 25 on the harder tasks had one or two settings each. Those scores are the
  best found, not a limit of the method.

## Reproduction

[`configs/action_chunk_length`](../configs/action_chunk_length) has one file per task
with the full H = 10 settings and the task's evaluation mode. Train to the step in
the table, then evaluate the final checkpoint. For Scene Play:

```bash
# Train. H = 10 needs no override; for H = 25 add agent.chunk_length=25 and the table's extras.
uv run --extra cuda craft --config configs/action_chunk_length/scene_play.yaml --steps 150000

# Evaluate the printed session directory. Only h changes.
RUN=runs/action_chunk_length/scene_play-<timestamp>-<id>
uv run python scripts/evaluate.py --config $RUN/config.yaml \
  --restore $RUN/checkpoint.msgpack --evaluation-seed 777 evaluation.execution_length=10
```

| Config | H = 10 `--steps` | H = 25 `--steps` | Extra overrides at H = 25 |
|---|---:|---:|---|
| `cube_single_play` | 100000 | 200000 | `agent.kl_reference=prior_ema agent.prior_learning_rate=1e-4 agent.actor_learning_rate=1e-4` |
| `cube_single_noisy` | 125000 | 75000 | `agent.kl_reference=prior_ema agent.target_kl=0.04 evaluation.weights=ema` |
| `cube_double_play` | 300000 | 200000 | none |
| `cube_double_noisy` | 250000 | 150000 | `agent.target_kl=0.2` |
| `scene_play` | 150000 | 150000 | none |
| `scene_noisy` | 100000 | 50000 | `agent.target_kl=0.2 evaluation.weights=ema` |
| `puzzle_3x3_play` | 200000 | 250000 | `agent.kl_reference=prior_ema` |
| `puzzle_3x3_noisy` | 400000 | 150000 | none |
| `puzzle_4x4_play` | 300000 | 200000 | `agent.target_kl=0.3` |
| `puzzle_4x4_noisy` | 250000 | 300000 | `agent.target_kl=0.3 evaluation.weights=ema` |

For H = 50 on Cube Single, set `agent.chunk_length=50` and use the H = 25 row. Cube
Single Play also needs `evaluation.weights=ema`. `evaluation.weights` selects the
averaged (`ema`) or current (`raw`) weights; the saved run config keeps it.

Expect similar, not identical, scores. The published runs were trained with
`scripts/sweep.py` and scored with `scripts/evaluate_snapshots.py`. These apply the
same update and episode seeds, but batch runs and environments, so rounding and the
policy's sampling noise differ. The locked checkpoints and scores are in
`runs/final_act_hz` (untracked).
