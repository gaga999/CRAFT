# Manipulation results and failure analysis

Scores of the CVAE checkpoints stored in `runs/best/<task>/` against Table 1 of
[Three Steps at a Time](https://arxiv.org/abs/2608.30640) (best method per row).
Settings and their measured effects are in
[method.md](method.md#manipulation-tuning). One training seed (0). "Ours" is
the confirmed score: 50 episodes per task with episode seeds (12345) unused
during tuning, which selected among several candidates, so it is slightly
optimistic. `scripts/update_best.py --table` prints the same table from
`runs/best`; each `result.json` there names its source run and checkpoint hash.

Every shipped config (`configs/experiment/<task>.yaml`) equals the stored run,
including its step count and evaluation variant. Evaluation uses the full
OGBench goal observation; no reported result masks goal entries or uses the
observation layout.

| Task | Table 1 (%) | Ours (%) | Steps (k) | Evaluation | Goal-side training | Limited by |
| --- | ---: | ---: | ---: | --- | --- | --- |
| [`cube_single_play`](../configs/experiment/cube_single_play.yaml) | 81 | 95.2 | 200 | mean / 1 | - | - |
| [`cube_single_noisy`](../configs/experiment/cube_single_noisy.yaml) | 99 | 99.2 | 300 | mean / 1 | - | - |
| [`cube_double_play`](../configs/experiment/cube_double_play.yaml) | 40 | 61.2 | 300 | sample / 1 | - | Small residual errors |
| [`cube_double_noisy`](../configs/experiment/cube_double_noisy.yaml) | 25 | 35.2 | 100 | sample / 1 | consistency 1, K 40 | Placement precision |
| [`cube_triple_play`](../configs/experiment/cube_triple_play.yaml) | 12 | 27.2 | 800 | sample / 1 | - | Cube choice and execution |
| [`cube_triple_noisy`](../configs/experiment/cube_triple_noisy.yaml) | 9 | **3.2** | 600 | mean / 1 | - | Placement precision |
| [`cube_quadruple_play`](../configs/experiment/cube_quadruple_play.yaml) | 0 | 0.0 | 600 | sample / 1 | - | Not analysed |
| [`cube_quadruple_noisy`](../configs/experiment/cube_quadruple_noisy.yaml) | 0 | 0.0 | 600 | sample / 1 | - | Placement precision (critic test) |
| [`puzzle_3x3_play`](../configs/experiment/puzzle_3x3_play.yaml) | 95 | 97.2 | 100 | sample / 1 | noise 0.5, spread 0.5 | - |
| [`puzzle_3x3_noisy`](../configs/experiment/puzzle_3x3_noisy.yaml) | 94 | 100.0 | 320 | sample / 1 | - | - |
| [`puzzle_4x4_play`](../configs/experiment/puzzle_4x4_play.yaml) | 62 | 76.8 | 650 | mean / 8 | - | Planning |
| [`puzzle_4x4_noisy`](../configs/experiment/puzzle_4x4_noisy.yaml) | 42 | 73.6 | 200 | mean / 8 | - | Planning |
| [`puzzle_4x5_play`](../configs/experiment/puzzle_4x5_play.yaml) | 19 | 20.0 | 200 | mean / 8 | - | Planning |
| [`puzzle_4x5_noisy`](../configs/experiment/puzzle_4x5_noisy.yaml) | 19 | 20.0 | 140 | mean / 8 | - | Planning |
| [`puzzle_4x6_play`](../configs/experiment/puzzle_4x6_play.yaml) | 16 | 29.6 | 400 | mean / 8 | - | Planning |
| [`puzzle_4x6_noisy`](../configs/experiment/puzzle_4x6_noisy.yaml) | 18 | 27.2 | 340 | sample / 1 | - | Planning |
| [`scene_play`](../configs/experiment/scene_play.yaml) | 54 | 63.2 | 300 | sample / 1 | noise 1, spread 1 | Cube into drawer |
| [`scene_noisy`](../configs/experiment/scene_noisy.yaml) | 30 | 47.2 | 200 | sample / 1 | noise 1, spread 1; consistency 1, K 40 | Cube placement |

15 of 18 tasks are above Table 1. cube-triple-noisy is below and both
quadruple tasks tie at 0. Evaluation is latent mode / critic-ranked candidates,
chunk executed open loop (5 steps). "Goal-side training" lists the options of
[method.md](method.md#goal-side-training-options) (noise = critic and policy
goal noise). The puzzle-4x5 margins (20 vs 19) are within one episode seed's
noise. Longer generated chunks (H = 10-50) are compared against this table in
[chunk_length_ablation.md](chunk_length_ablation.md).

## Protocol check

The reference CRL+AC code (`M-Korniak/action-chunked-contrastive-rl`, offline
submodule) and the OGBench baselines give the agent the full goal observation
without masking, noise or augmentation. Critic goals are geometric
(`value_p_trajgoal = 1`), actor goals uniform future; FQL's alpha is swept over
{1, 3, 10} per environment and the best reported; Table 1 baselines are copied
from the OGBench paper. OGBench reports goals reduced to objects
(`-oraclerep`) as a separate setting, so arm masking (`goal_start`) is not
comparable with Table 1 and is kept out of `runs/best`.

## Findings

**puzzle-3x3-play: evaluation goals are out of distribution.** Evaluation goals
carry a random gripper yaw that play data never shows (see
[method.md](method.md#goal-side-training-options)). Replacing the goal's arm
entries with a data arm raised the critic's press-test accuracy at 1 / 2 / 3-4
presses left from 0.87 / 0.75 / 0.64 to 0.98 / 0.95 / 0.87. Spread-aware goal
noise, which needs no layout, gives 97.2% (82.0% before). Noisy data covers
more yaws (nearest-data distance 0.42 vs 0.33), which is why puzzle-3x3-noisy
never had the problem.

**Large puzzles: pressing works, planning does not.** With oracle single-step
goals success is 83-100%. The critic ranks the state after a correct press over
a wrong one (chance 0.5):

| Presses left | 1 | 2 | 3-4 | 5-6 | 7-8 | 9-10 | 11-13 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4x5 play | 0.99 | 0.97 | 0.89 | 0.70 | 0.56 | 0.50 | 0.45 |
| 4x6 noisy, discount 0.98 | 1.00 | 0.98 | 0.91 | 0.80 | 0.65 | 0.51 | 0.45 |

Beyond about six presses the critic is at chance and the policy follows button
colours. Goal noise and the goal-arm swap do not change this: the limit is the
critic's range, not the goal distribution.

**Noisy cubes: the critic is imprecise over the last 5 cm.** It ranks two
resting layouts under the same arm pose and goal (1024 pairs, chance 0.5):

| Critic prefers | single noisy | double noisy | triple noisy | quadruple noisy | double play | triple play |
| --- | --- | --- | --- | --- | --- | --- |
| at the goal over 5 cm off | 0.96 | 0.80 | 0.77 | 0.73 | 0.94 | 0.93 |
| 5 cm off over 10 cm off | 0.99 | 0.98 | 0.97 | 0.95 | 1.00 | 1.00 |
| right cube placed over another moved | - | 0.98 | 0.99 | 0.98 | 1.00 | 0.99 |

On the single-cube task of cube-triple (24-40 episodes) the stored noisy policy
reaches the target cube in 92% of episodes, holds it in 71%, brings it within
10 cm in 50%, but places it within 4 cm in only 12%, and moves another cube in
38%. It typically releases the cube 5-9 cm from the goal and leaves it there
for hundreds of steps. The play policy places 80% and moves another cube in 3%.
Executing 1 or 2 steps per chunk, sampling latents, or ranking 8-32 candidates
by the critic gives 0-1% (base 1-3%), so execution is not the bottleneck.

Shift negatives fix the critic's precision and roughly double confirmed success
(3.2% -> 6.0-6.8%), still below Table 1. They are layout-aware, so the
candidates are kept in `runs/final_masked`, not `runs/best`:

| cube-triple-noisy | 0 < 5 cm | 5 < 10 cm | 10 < 20 cm | Success (tuning seeds) |
| --- | ---: | ---: | ---: | --- |
| stored (600k) | 0.77 | 0.97 | 1.00 | 0.01-0.03 |
| `negative`, 3-8 cm, weight 0.3-10 (120k) | 0.94-1.00 | 0.68-0.74 | 0.39-0.75 | at most 0.06 (400k); weight 0.3 confirmed 6.8% |
| `rank`, 2-10 cm, weight 0.3-10 (100k) | 0.88-0.97 | 0.99-1.00 | 0.87-0.95 | at most 0.04 (400k); weight 10 confirmed 6.0%, the first successes on tasks 2-3 |

The `rank` run is resumable from its 420k checkpoint
(`runs/sweep/c3r/*/sessions/*/checkpoint.msgpack`, 600k planned).

**Goal consistency helps noisy double cubes, not triple.** On cube-double-noisy
it raised success from 21.6% to 35.2%; runs with the arm masked used a smaller
alpha (about 0.08 against 0.25-0.5), suggesting guidance was spent on matching
the arm. On cube-triple-noisy it stayed at 0.00-0.01 over 400k steps.

**cube-triple-noisy trains slowly.** At 100k steps the hand barely reaches the
target cube in any variant; success appears only after 300-400k steps. The BC
prior is nearly goal-blind (goal sensitivity about 0.02) and touches the wrong
cube; near actor goals (`actor_near_fraction` 0.8-1.0, discount 0.98-0.995) and
a 512x4 policy gave 0.00-0.02 at 200-400k.
