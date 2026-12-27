# CVAE direct-action tuning

The [direct-action CVAE](method.md#direct-action-cvae) was tuned on 18 OGBench
environments, mainly through the per-dimension KL target. Without the two Cube
Quadruple environments, where every variant scores 0%, tuning raised mean fresh
success from 31.4% to 42.4%, against 54.0% for latent. Only Puzzle 4×4 Play
exceeded its latent score.
Shrinking the untuned actor and prior to the latent variant's size did not raise
the mean (28.3%).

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
Untuned small action also keeps the initial KL target but gives the actor and
prior the [latent config's](../configs/experiment) width and depth. The other two
action columns use a larger network that matches the parameter count of the latent
actor plus decoder. All three use the checkpoint that scored best in selection.

Values are percentages with one standard error over 250 episodes for action
policies. Gain and gap are percentage points relative to untuned action and latent,
respectively. Latent is the [selected result](manipulation_analysis.md),
also over 250 episodes but with evaluation seed 12345, which selected it. Puzzle 3×3
Play is the exception: 84.8% is an earlier latent model that shares its training
options with the action models, evaluated with seed 4242
([details](puzzle_3x3_play_ablation.md)). The retuned latent model reaches 97.2%. Target KL
shows the initial and tuned values when they differ. Target KL and step describe
tuned action, and each environment links to its config.

| Environment                                                                   |         Latent | Untuned action | Untuned small action |   Tuned action |            Gain |              Gap |    Target KL | Step |
| ----------------------------------------------------------------------------- | -------------: | -------------: | -------------------: | -------------: | --------------: | ---------------: | -----------: | ---: |
| [Cube Single Play](../configs/cvae_action_tuned/cube_single_play.yaml)         |           95.2 |   94.0 ± 1.50 |         94.0 ± 1.50 |   94.0 ± 1.50 |             0.0 |            −1.2 |         0.15 | 300k |
| [Cube Single Noisy](../configs/cvae_action_tuned/cube_single_noisy.yaml)       |           99.2 |   90.0 ± 1.90 |         91.2 ± 1.79 |   90.0 ± 1.90 |             0.0 |            −9.2 |         0.10 |  50k |
| [Cube Double Play](../configs/cvae_action_tuned/cube_double_play.yaml)         |           61.2 |   28.4 ± 2.85 |         28.4 ± 2.85 |   52.0 ± 3.16 |           +23.6 |            −9.2 | 0.15 → 0.30 | 450k |
| [Cube Double Noisy](../configs/cvae_action_tuned/cube_double_noisy.yaml)       |           35.2 |    0.8 ± 0.56 |          2.4 ± 0.97 |   10.0 ± 1.90 |            +9.2 |           −25.2 | 0.05 → 0.40 | 250k |
| [Cube Triple Play](../configs/cvae_action_tuned/cube_triple_play.yaml)         |           27.2 |   14.0 ± 2.19 |          3.6 ± 1.18 |   14.0 ± 2.19 |             0.0 |           −13.2 |         0.15 | 400k |
| [Cube Triple Noisy](../configs/cvae_action_tuned/cube_triple_noisy.yaml)       |            3.2 |    1.6 ± 0.79 |          4.8 ± 1.35 |    1.2 ± 0.69 |           −0.4 |            −2.0 | 0.05 → 0.40 |  50k |
| [Cube Quadruple Play](../configs/cvae_action_tuned/cube_quadruple_play.yaml)   |            0.0 |    0.0 ± 0.00 |          0.0 ± 0.00 |    0.0 ± 0.00 |             0.0 |              0.0 |         0.15 |  50k |
| [Cube Quadruple Noisy](../configs/cvae_action_tuned/cube_quadruple_noisy.yaml) |            0.0 |    0.0 ± 0.00 |          0.0 ± 0.00 |    0.0 ± 0.00 |             0.0 |              0.0 |         0.10 |  50k |
| [Puzzle 3×3 Play](../configs/cvae_action_tuned/puzzle_3x3_play.yaml)          |           84.8 |   41.6 ± 3.12 |         39.6 ± 3.09 |   41.6 ± 3.12 |             0.0 |           −43.2 |         0.25 | 200k |
| [Puzzle 3×3 Noisy](../configs/cvae_action_tuned/puzzle_3x3_noisy.yaml)        |          100.0 |   39.2 ± 3.09 |         58.8 ± 3.11 |   92.0 ± 1.72 |           +52.8 |            −8.0 | 0.50 → 1.00 | 850k |
| [Puzzle 4×4 Play](../configs/cvae_action_tuned/puzzle_4x4_play.yaml)          |           76.8 |   69.6 ± 2.91 |         21.6 ± 2.60 |   80.0 ± 2.53 |           +10.4 |             +3.2 | 0.25 → 0.50 | 300k |
| [Puzzle 4×4 Noisy](../configs/cvae_action_tuned/puzzle_4x4_noisy.yaml)        |           73.6 |   58.0 ± 3.12 |         54.8 ± 3.15 |   71.2 ± 2.86 |           +13.2 |            −2.4 | 0.25 → 0.50 | 150k |
| [Puzzle 4×5 Play](../configs/cvae_action_tuned/puzzle_4x5_play.yaml)          |           20.0 |   16.8 ± 2.36 |         12.8 ± 2.11 |   16.4 ± 2.34 |           −0.4 |            −3.6 | 0.25 → 1.00 | 350k |
| [Puzzle 4×5 Noisy](../configs/cvae_action_tuned/puzzle_4x5_noisy.yaml)        |           20.0 |   15.6 ± 2.29 |         17.6 ± 2.41 |   17.6 ± 2.41 |            +2.0 |            −2.4 | 0.25 → 0.50 |  50k |
| [Puzzle 4×6 Play](../configs/cvae_action_tuned/puzzle_4x6_play.yaml)          |           29.6 |   17.2 ± 2.39 |          9.2 ± 1.83 |   26.4 ± 2.79 |            +9.2 |            −3.2 | 0.25 → 0.50 | 500k |
| [Puzzle 4×6 Noisy](../configs/cvae_action_tuned/puzzle_4x6_noisy.yaml)        |           27.2 |    8.8 ± 1.79 |          7.2 ± 1.63 |   14.8 ± 2.25 |            +6.0 |           −12.4 | 0.25 → 0.50 | 300k |
| [Scene Play](../configs/cvae_action_tuned/scene_play.yaml)                     |           63.2 |    7.2 ± 1.63 |          5.6 ± 1.45 |   36.4 ± 3.04 |           +29.2 |           −26.8 | 0.15 → 0.30 | 100k |
| [Scene Noisy](../configs/cvae_action_tuned/scene_noisy.yaml)                   |           47.2 |    0.0 ± 0.00 |          0.4 ± 0.40 |   20.8 ± 2.57 |           +20.8 |           −26.4 | 0.05 → 0.40 | 350k |
| **Mean of 16, without Cube Quadruple**                                  | **54.0** | **31.4** |       **28.3** | **42.4** | **+11.0** | **−11.6** |           — |   — |

The small network scored 28.3% on average against 31.4% for the larger one, and
28.7% against 28.9% without Puzzle 4×4 Play. Four environments differ by more than
2.5 combined standard errors: Puzzle 4×4 Play (−48.0 points), Cube Triple Play
(−10.4), and Puzzle 4×6 Play (−8.0) fell, while Puzzle 3×3 Noisy rose (+19.6).

![Success of latent, untuned action, untuned small action, and tuned action](figures/cvae_action_comparison.png)

### Ablation

Mean success (%) from the table above, without KL tuning for action, over 16
environments: six Cube without Quadruple, eight Puzzle, and two Scene.

| Method               | With decoder? | Similar scale? | Cube | Puzzle | Scene |            All |
| -------------------- | :-----------: | :------------: | ---: | -----: | ----: | -------------: |
| Untuned small action |       -       |       -       | 37.4 |   27.7 |   3.0 | **28.3** |
| Untuned action       |       -       |       ✓       | 38.1 |   33.4 |   3.6 | **31.4** |
| Latent               |      ✓      |       ✓       | 53.5 |   54.0 |  55.2 | **54.0** |

With decoder means that the actor outputs a latent and the decoder turns it into
the action. Similar scale means that the network from state and goal to action has
about as many parameters as the latent actor plus decoder. All rows use the same
KL target per environment, which was originally chosen for latent. Removing the
decoder also changes the prior's training objective.

These runs used training seed 0 and actor learning rate 0.0003. Sampling error
does not capture training-seed variability. Search budgets and selected steps
differ. Both the actor and the learned prior change with the output space,
including the prior's training objective. The comparison cannot isolate the
causal effect of the output space. Latent uses its
[current configs](../configs/experiment), except on Puzzle 3×3 Play as noted above.

## Tuning details

Each environment was trained with one to three settings, 48 in total. All but one
changed only the KL target; the other lowered the actor learning rate to 0.0001 on
Cube Single Noisy and did not help. The tuned target is in bold.

| Environment          | Initial KL target | KL targets tried           |
| -------------------- | ----------------: | -------------------------- |
| Cube Single Play     |              0.15 | **0.15**             |
| Cube Single Noisy    |               0.1 | **0.1**, 0.4         |
| Cube Double Play     |              0.15 | 0.15, **0.3**        |
| Cube Double Noisy    |              0.05 | 0.05, **0.4**, 0.8   |
| Cube Triple Play     |              0.15 | 0.075, **0.15**, 0.3 |
| Cube Triple Noisy    |              0.05 | 0.05, 0.2, **0.4**   |
| Cube Quadruple Play  |              0.15 | 0.075, **0.15**, 0.3 |
| Cube Quadruple Noisy |               0.1 | **0.1**, 0.2, 0.4    |
| Puzzle 3×3 Play     |              0.25 | **0.25**, 0.5, 1     |
| Puzzle 3×3 Noisy    |               0.5 | 0.25, 0.5, **1**     |
| Puzzle 4×4 Play     |              0.25 | 0.25, **0.5**        |
| Puzzle 4×4 Noisy    |              0.25 | 0.25, **0.5**        |
| Puzzle 4×5 Play     |              0.25 | 0.25, 0.5, **1**     |
| Puzzle 4×5 Noisy    |              0.25 | 0.125, 0.25, **0.5** |
| Puzzle 4×6 Play     |              0.25 | 0.125, 0.25, **0.5** |
| Puzzle 4×6 Noisy    |              0.25 | 0.25, **0.5**        |
| Scene Play           |              0.15 | 0.15, **0.3**, 0.6   |
| Scene Noisy          |              0.05 | 0.05, 0.2, **0.4**   |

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

### Small network

The small runs override only `agent.policy_width` and `agent.policy_depth`: 512×4
for Cube Triple Play, Puzzle 4×5 Play and Noisy, and Scene Play, and 256×3 for the
rest. The larger networks are 244–265 wide with 7–8 layers, or 519–522 wide with 5
layers for those four. The actor and prior share these settings, so both shrink.
Each environment was trained once, with seed 0. All 18 used the scheduler's
stopping rules, while the larger runs of the first seven environments, which
include all four with a clear difference, were reviewed in segments. These
differences therefore cannot be attributed to network size alone.

## Reproduction

Keep the 1M joint schedule and limit the run to the step in the file header.
For Cube Single Play, set `RUN` to the directory printed by training before
running the evaluation.

```bash
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda
export WANDB_MODE=offline XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python scripts/train.py --config configs/cvae_action_tuned/cube_single_play.yaml --steps 300000
.venv/bin/python scripts/evaluate.py --config "$RUN/config.yaml" \
  --restore "$RUN/snapshot-300000.msgpack" --evaluation-seed 777 evaluation.episodes=50
```

For a small run, train the untuned config with the latent size and select a
checkpoint as described above. For example:

```bash
.venv/bin/python scripts/train.py --config configs/cvae_action/cube_single_play.yaml \
  agent.policy_width=256 agent.policy_depth=3
```

The figure is drawn from [the table's values](figures/cvae_action_comparison.csv).
Copy that file to `comparison.csv` in an empty folder, then run:

```bash
uv run --no-project --with matplotlib python scripts/plot_cvae_action.py "$FOLDER"
```

To repeat the tuning itself, `serve` trains the baselines and every queued setting,
and applies the stopping rules above. The other commands act on one stopped
environment:

```bash
.venv/bin/python scripts/tune_cvae_action.py serve --gpus 0,1 --jobs-per-gpu 1
.venv/bin/python scripts/report_cvae_action.py                       # inspect
.venv/bin/python scripts/tune_cvae_action.py double scene_play --reason "KL at target"
.venv/bin/python scripts/tune_cvae_action.py confirm scene_play --reason "plateau"
.venv/bin/python scripts/report_cvae_action.py --export "$FOLDER"
```

The script covers all 18 environments. The published runs of the first seven (Cube
Single, Double and Triple Play, Puzzle 3×3 Noisy, Puzzle 4×4 Play and Noisy, and
Puzzle 4×6 Play) used an earlier version without automatic stopping.
