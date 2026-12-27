# Direct-action actor ablation

Seven OGBench manipulation environments were rerun with CRAFT's deterministic
direct-action actor for 1M updates each. The comparison uses the stored CVAE
checkpoints documented in [Manipulation failure analysis](../manipulation_analysis.md).
Both sets use training seed 0, batch size 1,024, and execute five-step action
chunks open loop.

## Rollout success

The CRAFT peak is the highest of ten scheduled evaluations from 100k to 1M.
Each point averages 10 episodes per task across all five official tasks.
**CVAE Selected** is the score used to choose the stored CVAE checkpoint,
reported over 50 episodes per task. **CVAE Fresh** is the reevaluation of that
checkpoint on unseen episode seeds, with its reported standard error. The gap
is CRAFT peak minus CVAE Selected in percentage points. The CVAE budget is the
configured training budget reported in the source table.

| Environment | CRAFT action peak | CRAFT action at 1M | CVAE Selected | CVAE Fresh (± SE) | CVAE budget / evaluation | Peak gap (pp) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| [Cube Single Play](../../configs/output_action/cube_single_play.yaml) | 12% at 200k, 400k | 4% | 95.2% | 96.0% ± 1.2 pp | 200k / mean, 1 candidate | −83.2 |
| [Cube Double Play](../../configs/output_action/cube_double_play.yaml) | 0% at all points | 0% | 61.2% | 58.8% ± 3.1 pp | 300k / sample, 1 candidate | −61.2 |
| [Cube Triple Play](../../configs/output_action/cube_triple_play.yaml) | 0% at all points | 0% | 27.2% | 27.6% ± 2.8 pp | 800k / sample, 1 candidate | −27.2 |
| [Puzzle 3×3 Noisy](../../configs/output_action/puzzle_3x3_noisy.yaml) | 36% at 700k, 1M | 36% | 100.0% | 100.0% ± 0.0 pp | 320k / sample, 1 candidate | −64.0 |
| [Puzzle 4×4 Play](../../configs/output_action/puzzle_4x4_play.yaml) | 24% at 600k, 700k, 900k | 22% | 76.8% | 72.4% ± 2.8 pp | 650k / mean, 8 candidates | −52.8 |
| [Puzzle 4×4 Noisy](../../configs/output_action/puzzle_4x4_noisy.yaml) | 30% at 800k | 20% | 73.6% | 72.4% ± 2.8 pp | 220k / mean, 8 candidates | −43.6 |
| [Puzzle 4×6 Play](../../configs/output_action/puzzle_4x6_play.yaml) | 6% at 500k, 700k | 4% | 29.6% | 30.4% ± 2.9 pp | 400k / mean, 8 candidates | −23.6 |

[CRAFT learning curves and all 70 rollout points](https://forge.coreweave.com/wandb/LACRL/craft/runs/craft-action-1m-20261218-summary)

The stored CVAE checkpoints scored higher on all seven environments, including
under fresh evaluation. Puzzle 3×3 Noisy had the strongest direct-action
result, reaching 36% at both 700k and 1M. Puzzle 4×4 Noisy peaked at 30% at
800k and finished at 20%. Cube Double Play and Cube Triple Play scored 0% at
all ten evaluation points.

## What the comparison measures

The gap reflects a comparison of two complete policy configurations. CRAFT
uses a deterministic action chunk with a fixed-weight action-space behavior
cloning loss and re-encoded critic guidance. CVAE uses a stochastic latent
actor, an adaptive KL constraint against a learned prior, and a
posterior-KL-trained representation. The CVAE evaluation for the three larger
puzzles also uses critic ranking over eight candidates. Training budgets,
episode seeds, and evaluation sample sizes differ. The CRAFT capacity matching
was designed against a deterministic CRAFT latent actor plus decoder. To
isolate output space, the paired CRAFT latent and direct-action runs would
need a shared evaluation protocol and training budget. [Model and evaluation
details](../method.md)
