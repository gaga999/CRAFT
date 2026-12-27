# CVAE direct action — 11 remaining manipulation environments

Maximize rollout success independently in each environment. Aim to improve
the action baseline and match or beat the fixed [latent Fresh scores](docs/manipulation_analysis.md).
Report every outcome, including wins over latent. Leave latent runs and the
[seven completed action environments](docs/cvae_action_tuning.md) untouched.

| Environment | Baseline target_kl | Evaluation | Latent Fresh (%) |
|---|---:|---|---:|
| cube_single_noisy | 0.10 | mean / 1 | 99.2 |
| cube_double_noisy | 0.05 | mean / 1 | 24.8 |
| cube_triple_noisy | 0.05 | mean / 1 | 1.6 |
| cube_quadruple_play | 0.15 | sample / 1 | — |
| cube_quadruple_noisy | 0.10 | sample / 1 | — |
| puzzle_3x3_play | 0.25 | mean / 8 | 78.4 |
| puzzle_4x5_play | 0.25 | mean / 8 | 20.0 |
| puzzle_4x5_noisy | 0.25 | mean / 8 | 19.2 |
| puzzle_4x6_noisy | 0.25 | sample / 1 | 24.0 |
| scene_play | 0.15 | sample / 1 | 46.0 |
| scene_noisy | 0.05 | sample / 1 | 30.0 |

For both Cube Quadruple environments, report absolute success and gain over
the action baseline. No latent Fresh score is available.

## Usually 2–3 trials per environment, maximum 3 including baseline

1. **Baseline.** Copy the matching [experiment YAML](configs/experiment) to
   [cvae_action](configs/cvae_action). Set a unique output path and
   `agent.actor_output: action`. Match actor capacity to latent actor plus
   decoder as in [the pairing test](tests/test_cvae.py). Keep evaluation fixed.
   Stop after one trial if three consecutive rollouts reach at least 96% each.
2. **Adjust target_kl.** Try 2× if the actor stays close to the prior with
   little score gain. This won in five of the first seven environments.
   Try 0.5× if critic gain rises while action error grows and rollouts lag
   the prior. Finish after two if stable success improves by at least
   6 percentage points and the winner plateaus or reaches 1M steps.
3. **If needed**, try the other KL direction relative to baseline. For unstable
   updates with sustained KL overshoot and rising alpha, use baseline KL and
   actor LR 1e-4 instead. Change one variable per trial. Start each setting
   from scratch with seed 0. Extending the same setting counts once.

## Pick checkpoints before Fresh

Use a separate run root and update the [scheduler](scripts/tune_cvae_action.py)
for these 11 environments. Keep the 1M joint schedule. Save and evaluate every
50k steps with 10 episodes per task. Track three-rollout averages. Keep early
peaks. Stop on a sustained drop over 10 points for 100k or less than 4 points
of improvement in the best average over 200k. Investigate numerical failures.

Per trial, shortlist the peak and the checkpoint closest to the best three-point
window's mean within that window. Deduplicate and select with seed 12345,
50 episodes per task. Break ties by baseline, then earlier step. Lock the best
baseline and overall winner before evaluating each distinct checkpoint once
with Fresh seed 777, 50 episodes per task. Never tune on Fresh.

Save the [winning YAML](configs/cvae_action_tuned) with its step. Record trials,
decisions, per-task results, Fresh scores and gaps in `communications/actor_output/`
and update `communications/context.md`.
