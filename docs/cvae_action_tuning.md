# CVAE direct-action tuning

The [direct-action CVAE](method.md#direct-action-cvae) improved from 45.8% to
61.4% mean fresh success across seven OGBench environments. Five environments
selected twice the initial per-dimension KL target. Cube Single met the
high-success stopping rule in its first run. Cube Triple kept its baseline
after both alternative targets scored lower in selection.

Both variants train a Gaussian encoder and an action decoder for representation
learning. The latent actor produces a latent that the decoder turns into an
action; the direct-action actor produces the action without the decoder at
inference. Both score actor actions by re-encoding them with the critic's
representation. The latent prior learns encoded action distributions, whereas
the direct-action prior learns the action distribution.

## Fresh success

Values are percentages with one standard error over 250 episodes for action
policies. Gain and gap are percentage points relative to the action baseline
and [historical latent Fresh](manipulation_analysis.md), respectively.
Each environment links to the selected action config.

| Environment | Latent | Action baseline | Selected action | Gain | Gap | Target KL | Step |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Cube Single Play](../configs/cvae_action_tuned/cube_single_play.yaml) | 96.0 | 94.0 ± 1.50 | 94.0 ± 1.50 | 0.0 | −2.0 | 0.15 | 300k |
| [Cube Double Play](../configs/cvae_action_tuned/cube_double_play.yaml) | 58.8 | 28.4 ± 2.85 | 52.0 ± 3.16 | +23.6 | −6.8 | 0.30 | 450k |
| [Cube Triple Play](../configs/cvae_action_tuned/cube_triple_play.yaml) | 27.6 | 14.0 ± 2.19 | 14.0 ± 2.19 | 0.0 | −13.6 | 0.15 | 400k |
| [Puzzle 3×3 Noisy](../configs/cvae_action_tuned/puzzle_3x3_noisy.yaml) | 100.0 | 39.2 ± 3.09 | 92.0 ± 1.72 | +52.8 | −8.0 | 1.00 | 850k |
| [Puzzle 4×4 Noisy](../configs/cvae_action_tuned/puzzle_4x4_noisy.yaml) | 72.4 | 58.0 ± 3.12 | 71.2 ± 2.86 | +13.2 | −1.2 | 0.50 | 150k |
| [Puzzle 4×4 Play](../configs/cvae_action_tuned/puzzle_4x4_play.yaml) | 72.4 | 69.6 ± 2.91 | 80.0 ± 2.53 | +10.4 | +7.6 | 0.50 | 300k |
| [Puzzle 4×6 Play](../configs/cvae_action_tuned/puzzle_4x6_play.yaml) | 30.4 | 17.2 ± 2.39 | 26.4 ± 2.79 | +9.2 | −4.0 | 0.50 | 500k |
| **Mean** | **65.4** | **45.8** | **61.4** | **+15.6** | **−4.0** | — | — |

![Fresh success for historical latent, action baseline, and selected action](figures/cvae_action_comparison.png)

These runs used training seed 0 and actor learning rate 0.0003. Sampling error
does not capture training-seed variability. Search budgets and selected steps
differ. Both the actor and the learned prior change with the output space,
including the prior's training objective. The comparison cannot isolate the
causal effect of the output space. The historical latent scores were held fixed.

## Selection and reproduction

The [scheduler](../scripts/tune_cvae_action.py) ran 16 settings for a total of
9.45M updates, with one to three settings per environment. Every 50k updates,
each of five tasks received 10 episodes. Each setting contributed its peak and
the checkpoint closest to its best three-point average, with duplicates removed.
Selection used 50 episodes per task with seed 12345, breaking ties in favor of
the baseline and then the earlier checkpoint. Seed 777 evaluated the locked
baseline and winner once each, sharing the result when identical.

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

With the original campaign under `runs/cvae_action_tuning`, merge resumed
sessions by step and validate the snapshots before plotting. The scheduler and
report now target the campaign below, so check out commit `fea7306` first.

```bash
.venv/bin/python scripts/report_cvae_action.py --verify-snapshots --export runs/cvae_action_tuning/results
uv run --no-project --with matplotlib python scripts/plot_cvae_action.py runs/cvae_action_tuning/results
```

## Remaining eleven environments

The second campaign, under `runs/cvae_action_tuning_11`, used the same selection
and fresh protocol. No environment exceeded its latent score. The two Puzzle 4×5
environments and Cube Triple Noisy are within about 1.6 standard errors of it.
Neither Cube Quadruple environment ever succeeded, and neither has a latent score.

| Environment | Latent | Action baseline | Selected action | Gain | Gap | Target KL | Step |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Cube Single Noisy](../configs/cvae_action_tuned/cube_single_noisy.yaml) | 99.2 | 90.0 ± 1.90 | 90.0 ± 1.90 | 0.0 | −9.2 | 0.10 | 50k |
| [Cube Double Noisy](../configs/cvae_action_tuned/cube_double_noisy.yaml) | 24.8 | 0.8 ± 0.56 | 10.0 ± 1.90 | +9.2 | −14.8 | 0.40 | 250k |
| [Cube Triple Noisy](../configs/cvae_action_tuned/cube_triple_noisy.yaml) | 1.6 | 1.6 ± 0.79 | 1.2 ± 0.69 | −0.4 | −0.4 | 0.40 | 50k |
| [Cube Quadruple Play](../configs/cvae_action_tuned/cube_quadruple_play.yaml) | — | 0.0 ± 0.00 | 0.0 ± 0.00 | 0.0 | — | 0.15 | 50k |
| [Cube Quadruple Noisy](../configs/cvae_action_tuned/cube_quadruple_noisy.yaml) | — | 0.0 ± 0.00 | 0.0 ± 0.00 | 0.0 | — | 0.10 | 50k |
| [Puzzle 3×3 Play](../configs/cvae_action_tuned/puzzle_3x3_play.yaml) | 78.4 | 41.6 ± 3.12 | 41.6 ± 3.12 | 0.0 | −36.8 | 0.25 | 200k |
| [Puzzle 4×5 Play](../configs/cvae_action_tuned/puzzle_4x5_play.yaml) | 20.0 | 16.8 ± 2.36 | 16.4 ± 2.34 | −0.4 | −3.6 | 1.00 | 350k |
| [Puzzle 4×5 Noisy](../configs/cvae_action_tuned/puzzle_4x5_noisy.yaml) | 19.2 | 15.6 ± 2.29 | 17.6 ± 2.41 | +2.0 | −1.6 | 0.50 | 50k |
| [Puzzle 4×6 Noisy](../configs/cvae_action_tuned/puzzle_4x6_noisy.yaml) | 24.0 | 8.8 ± 1.79 | 14.8 ± 2.25 | +6.0 | −9.2 | 0.50 | 300k |
| [Scene Play](../configs/cvae_action_tuned/scene_play.yaml) | 46.0 | 7.2 ± 1.63 | 36.4 ± 3.04 | +29.2 | −9.6 | 0.30 | 100k |
| [Scene Noisy](../configs/cvae_action_tuned/scene_noisy.yaml) | 30.0 | 0.0 ± 0.00 | 20.8 ± 2.57 | +20.8 | −9.2 | 0.40 | 350k |
| **Mean of nine with latent scores** | **38.1** | **20.3** | **27.6** | **+7.4** | **−10.5** | — | — |

Low KL targets were unstable on several environments. When the KL to the learned
prior stayed above its target, alpha grew without bound, the actor collapsed to
the prior, and in three runs the gradient norm overflowed. Reducing the actor
learning rate did not help on Cube Single Noisy. The campaign therefore stops a
trial once alpha exceeds 1e6 with KL above target, and tried targets up to 16
times the baseline. Several selected checkpoints precede a decline and depend on
early stopping.

Selection and fresh evaluation ran on CPU. `confirm` copies the code, packages,
and snapshots to `EVAL_HOSTS` over ssh.
