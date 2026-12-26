# CVAE direct-action tuning

The [direct-action CVAE](method.md#direct-action-cvae) was tuned on 18 OGBench
environments, mainly through the per-dimension KL target. On the 16
environments with a latent score, tuning raised mean fresh success from 31.4% to
42.4%, against 50.1% for latent. Only Puzzle 4×4 Play exceeded its latent score.
Neither Cube Quadruple environment ever succeeded, and neither has a latent score.

Both variants train a Gaussian encoder and an action decoder for representation
learning. The latent actor produces a latent that the decoder turns into an
action; the direct-action actor produces the action without the decoder at
inference. Both score actor actions by re-encoding them with the critic's
representation. The latent prior learns encoded action distributions, whereas
the direct-action prior learns the action distribution.

## Fresh success

Fresh is a final evaluation after selection. The baseline and the selected
checkpoint are fixed first, then run on an evaluation seed that selection never
used, so the reported score is not inflated by picking the best of several.

Untuned action, the baseline, keeps the initial KL target. Tuned action is the
best setting and checkpoint found in selection, which can be the baseline itself.
Both use the checkpoint that scored best in selection.

Values are percentages with one standard error over 250 episodes for action
policies. Gain and gap are percentage points relative to untuned action and
[historical latent Fresh](manipulation_analysis.md), respectively. Target KL
shows the initial and tuned values when they differ. Each environment links to
the tuned action config.

| Environment | Latent | Untuned action | Tuned action | Gain | Gap | Target KL | Step |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Cube Single Play](../configs/cvae_action_tuned/cube_single_play.yaml) | 96.0 | 94.0 ± 1.50 | 94.0 ± 1.50 | 0.0 | −2.0 | 0.15 | 300k |
| [Cube Single Noisy](../configs/cvae_action_tuned/cube_single_noisy.yaml) | 99.2 | 90.0 ± 1.90 | 90.0 ± 1.90 | 0.0 | −9.2 | 0.10 | 50k |
| [Cube Double Play](../configs/cvae_action_tuned/cube_double_play.yaml) | 58.8 | 28.4 ± 2.85 | 52.0 ± 3.16 | +23.6 | −6.8 | 0.15 → 0.30 | 450k |
| [Cube Double Noisy](../configs/cvae_action_tuned/cube_double_noisy.yaml) | 24.8 | 0.8 ± 0.56 | 10.0 ± 1.90 | +9.2 | −14.8 | 0.05 → 0.40 | 250k |
| [Cube Triple Play](../configs/cvae_action_tuned/cube_triple_play.yaml) | 27.6 | 14.0 ± 2.19 | 14.0 ± 2.19 | 0.0 | −13.6 | 0.15 | 400k |
| [Cube Triple Noisy](../configs/cvae_action_tuned/cube_triple_noisy.yaml) | 1.6 | 1.6 ± 0.79 | 1.2 ± 0.69 | −0.4 | −0.4 | 0.05 → 0.40 | 50k |
| [Cube Quadruple Play](../configs/cvae_action_tuned/cube_quadruple_play.yaml) | — | 0.0 ± 0.00 | 0.0 ± 0.00 | 0.0 | — | 0.15 | 50k |
| [Cube Quadruple Noisy](../configs/cvae_action_tuned/cube_quadruple_noisy.yaml) | — | 0.0 ± 0.00 | 0.0 ± 0.00 | 0.0 | — | 0.10 | 50k |
| [Puzzle 3×3 Play](../configs/cvae_action_tuned/puzzle_3x3_play.yaml) | 78.4 | 41.6 ± 3.12 | 41.6 ± 3.12 | 0.0 | −36.8 | 0.25 | 200k |
| [Puzzle 3×3 Noisy](../configs/cvae_action_tuned/puzzle_3x3_noisy.yaml) | 100.0 | 39.2 ± 3.09 | 92.0 ± 1.72 | +52.8 | −8.0 | 0.50 → 1.00 | 850k |
| [Puzzle 4×4 Play](../configs/cvae_action_tuned/puzzle_4x4_play.yaml) | 72.4 | 69.6 ± 2.91 | 80.0 ± 2.53 | +10.4 | +7.6 | 0.25 → 0.50 | 300k |
| [Puzzle 4×4 Noisy](../configs/cvae_action_tuned/puzzle_4x4_noisy.yaml) | 72.4 | 58.0 ± 3.12 | 71.2 ± 2.86 | +13.2 | −1.2 | 0.25 → 0.50 | 150k |
| [Puzzle 4×5 Play](../configs/cvae_action_tuned/puzzle_4x5_play.yaml) | 20.0 | 16.8 ± 2.36 | 16.4 ± 2.34 | −0.4 | −3.6 | 0.25 → 1.00 | 350k |
| [Puzzle 4×5 Noisy](../configs/cvae_action_tuned/puzzle_4x5_noisy.yaml) | 19.2 | 15.6 ± 2.29 | 17.6 ± 2.41 | +2.0 | −1.6 | 0.25 → 0.50 | 50k |
| [Puzzle 4×6 Play](../configs/cvae_action_tuned/puzzle_4x6_play.yaml) | 30.4 | 17.2 ± 2.39 | 26.4 ± 2.79 | +9.2 | −4.0 | 0.25 → 0.50 | 500k |
| [Puzzle 4×6 Noisy](../configs/cvae_action_tuned/puzzle_4x6_noisy.yaml) | 24.0 | 8.8 ± 1.79 | 14.8 ± 2.25 | +6.0 | −9.2 | 0.25 → 0.50 | 300k |
| [Scene Play](../configs/cvae_action_tuned/scene_play.yaml) | 46.0 | 7.2 ± 1.63 | 36.4 ± 3.04 | +29.2 | −9.6 | 0.15 → 0.30 | 100k |
| [Scene Noisy](../configs/cvae_action_tuned/scene_noisy.yaml) | 30.0 | 0.0 ± 0.00 | 20.8 ± 2.57 | +20.8 | −9.2 | 0.05 → 0.40 | 350k |
| **Mean of 16 with latent scores** | **50.1** | **31.4** | **42.4** | **+11.0** | **−7.7** | — | — |

![Fresh success for historical latent, untuned action, and tuned action](figures/cvae_action_comparison.png)

These runs used training seed 0 and actor learning rate 0.0003. Sampling error
does not capture training-seed variability. Search budgets and selected steps
differ. Both the actor and the learned prior change with the output space,
including the prior's training objective. The comparison cannot isolate the
causal effect of the output space. The historical latent scores were held fixed.

## Tuning details

Each environment was trained with one to three settings, 48 in total. All but one
changed only the KL target; the other lowered the actor learning rate to 0.0001 on
Cube Single Noisy and did not help. The tuned target is in bold.

| Environment | Initial KL target | KL targets tried |
|---|---:|---|
| Cube Single Play | 0.15 | **0.15** |
| Cube Single Noisy | 0.1 | **0.1**, 0.4 |
| Cube Double Play | 0.15 | 0.15, **0.3** |
| Cube Double Noisy | 0.05 | 0.05, **0.4**, 0.8 |
| Cube Triple Play | 0.15 | 0.075, **0.15**, 0.3 |
| Cube Triple Noisy | 0.05 | 0.05, 0.2, **0.4** |
| Cube Quadruple Play | 0.15 | 0.075, **0.15**, 0.3 |
| Cube Quadruple Noisy | 0.1 | **0.1**, 0.2, 0.4 |
| Puzzle 3×3 Play | 0.25 | **0.25**, 0.5, 1 |
| Puzzle 3×3 Noisy | 0.5 | 0.25, 0.5, **1** |
| Puzzle 4×4 Play | 0.25 | 0.25, **0.5** |
| Puzzle 4×4 Noisy | 0.25 | 0.25, **0.5** |
| Puzzle 4×5 Play | 0.25 | 0.25, 0.5, **1** |
| Puzzle 4×5 Noisy | 0.25 | 0.125, 0.25, **0.5** |
| Puzzle 4×6 Play | 0.25 | 0.125, 0.25, **0.5** |
| Puzzle 4×6 Noisy | 0.25 | 0.25, **0.5** |
| Scene Play | 0.15 | 0.15, **0.3**, 0.6 |
| Scene Noisy | 0.05 | 0.05, 0.2, **0.4** |

Every 50k updates, each of five tasks received 10 episodes. The first seven
environments trained in segments, with a review before each extension. For the
last 11, the [scheduler](../scripts/tune_cvae_action.py) stopped a setting after
three consecutive scores of at least 96%, when its best three-point average
stopped improving or declined, or at 1M updates.

Low KL targets were unstable on several of those 11 environments. When the KL to
the learned prior stayed above its target, alpha grew without bound and the actor
collapsed to the prior. The scheduler therefore also stopped a setting once alpha
exceeded 1e6 with KL above target. Six settings crossed that threshold and none
recovered in the updates that followed. Checkpoints saved before a stop remained
eligible, and several tuned checkpoints precede a decline.

Each setting contributed its peak and the checkpoint closest to its best
three-point average, with duplicates removed. Selection used 50 episodes per task
with seed 12345, breaking ties in favor of the baseline and then the earlier
checkpoint. Seed 777 evaluated the locked baseline and winner once each, sharing
the result when identical.

## Reproduction

Keep the 1M joint schedule and limit the run to the step in the file header.
For Cube Single Play, set `RUN` to the directory printed by training before
running the evaluation.

```bash
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda MUJOCO_GL=glfw
export WANDB_MODE=offline XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python scripts/train.py --config configs/cvae_action_tuned/cube_single_play.yaml --steps 300000
.venv/bin/python scripts/evaluate.py --config "$RUN/config.yaml" \
  --restore "$RUN/snapshot-300000.msgpack" --evaluation-seed 777 evaluation.episodes=50
```

The figure is drawn from [the table's values](figures/cvae_action_comparison.csv).
Copy that file to `comparison.csv` in an empty folder, then run:

```bash
uv run --no-project --with matplotlib python scripts/plot_cvae_action.py "$FOLDER"
```

The first seven environments are Cube Single, Double and Triple Play, Puzzle 3×3
Noisy, Puzzle 4×4 Play and Noisy, and Puzzle 4×6 Play. Their runs are in
`runs/cvae_action_tuning` and need the scheduler and report from commit `fea7306`.
The other 11 are in `runs/cvae_action_tuning_11` and use the current scripts.
