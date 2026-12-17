# Manipulation failure analysis

Where the stored CVAE policies fail, and what to change next. Settings and their
measured effects are in [method.md](method.md#manipulation-tuning). One training
seed (0). "Selected" is the score that chose the checkpoint (50 episodes per
task, episode seed 12345, best of several candidates, so slightly optimistic);
"fresh" repeats it with unused episode seeds (777) and its standard error over
episodes. "Oracle" feeds the next correct single step as the goal
(`scripts/diagnose.py --mode oracle`, 20 episodes per task). It uses privileged
information and is a diagnostic, not a result.

| Task | Table 1 | Selected | Fresh | Oracle | Limited by |
| --- | --- | --- | --- | --- | --- |
| `cube_single_play` | 81 | 95.2 | 96.0 ± 1.2 | 95 | - |
| `cube_single_noisy` | 99 | 99.2 | 99.2 ± 0.6 | 100 | - |
| `cube_double_play` | 40 | 61.2 | 58.8 ± 3.1 | 65 | Small residual errors |
| `cube_double_noisy` | 25 | 21.6 | 24.8 ± 2.7 | 32 | Placement precision |
| `cube_triple_play` | 12 | 27.2 | 27.6 ± 2.8 | 47 | Cube choice and execution |
| `cube_triple_noisy` | 9 | 3.2 | 1.6 ± 0.8 | 2 | Placement precision |
| `cube_quadruple_play` | 0 | 0.0 | - | - | Placement precision (critic test only) |
| `cube_quadruple_noisy` | 0 | 0.0 | - | - | Placement precision (critic test only) |
| `puzzle_3x3_play` | 95 | 82.0 | 78.4 ± 2.6 | 80 | Critic accuracy |
| `puzzle_3x3_noisy` | 94 | 100.0 | 100.0 ± 0.0 | 100 | - |
| `puzzle_4x4_play` | 62 | 76.8 | 72.4 ± 2.8 | 91 | Planning |
| `puzzle_4x4_noisy` | 42 | 73.6 | 72.4 ± 2.8 | 100 | Planning |
| `puzzle_4x5_play` | 19 | 20.0 | 20.0 ± 2.5 | 100 | Planning |
| `puzzle_4x5_noisy` | 19 | 20.0 | 19.2 ± 2.5 | 91 | Planning |
| `puzzle_4x6_play` | 16 | 29.6 | 30.4 ± 2.9 | 92 | Planning |
| `puzzle_4x6_noisy` | 18 | 27.2 | 24.0 ± 2.7 | 83 | Planning |
| `scene_play` | 54 | 50.4 | 46.0 ± 3.2 | 70 | Cube into drawer; planning |
| `scene_noisy` | 30 | 33.2 | 30.0 ± 2.9 | 64 | Cube placement; planning |

The oracle is ill-defined for the cube swap task (task 4: the target is occupied),
which lowers the cube columns.

## Findings

**Large puzzles: pressing works, planning does not.** With oracle steps success is
83-100%. The critic was tested by comparing the state after a correct press with
the state after a wrong one, the arm unchanged (chance 0.5):

| Presses left | 1 | 2 | 3-4 | 5-6 | 7-8 | 9-10 | 11-13 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3x3 play | 0.92 | 0.80 | 0.70 | 0.69 | 0.77 | | |
| 3x3 noisy | 0.98 | 0.95 | 0.88 | 0.89 | 0.91 | | |
| 4x5 play | 0.99 | 0.97 | 0.89 | 0.70 | 0.56 | 0.50 | 0.45 |
| 4x6 noisy, discount 0.98 | 1.00 | 0.98 | 0.91 | 0.80 | 0.65 | 0.51 | 0.45 |

Beyond about six presses the critic is at chance, and the policy follows button
colours: on puzzle-4x5-noisy only 25% of the presses that reduce the number of
wrong lights are correct, against 87% of the others. Discount 0.98 lowers the
correlation between critic score and wrong lights on 4x6 noisy from 0.74 to 0.46
(the 0.95 model is also larger and at another step).

**puzzle-3x3-play: the critic is worse than on the same environment's noisy data**
(table above), and success follows it: 100% against about 80%.

**Cubes: small errors are not corrected.** Started 5-6 cm from its target (success
needs 4 cm), the cube is left untouched in about 25% of cube-double-play episodes.
cube-double-noisy fails 29-42% of the time at any starting distance, while
cube-single-noisy succeeds in 88-100%.

The critic rarely trains on this problem in play data. Among its positive pairs
(discount 0.95), a resting cube displaced by 4-8 cm with the hand elsewhere is
0.18% in cube-double-play and 0.97% in cube-single-noisy, whose policy does correct
such errors. Policy goals are drawn uniformly from the future and contain it more
often (0.78%). This does not explain cube-double-noisy, which also has 0.97%.

**Noisy cubes: the critic is imprecise over the last 5 cm.** It ranks two resting
layouts under the same arm pose and goal (1024 pairs, chance 0.5). It knows which
cube to move, but separates "placed" from "5 cm off" less well with more cubes, in
the same order as success:

| Critic prefers | single noisy | double noisy | triple noisy | quadruple noisy | double play | triple play |
| --- | --- | --- | --- | --- | --- | --- |
| at the goal over 5 cm off | 0.96 | 0.80 | 0.77 | 0.73 | 0.94 | 0.93 |
| 5 cm off over 10 cm off | 0.99 | 0.98 | 0.97 | 0.95 | 1.00 | 1.00 |
| right cube placed over another moved | - | 0.98 | 0.99 | 0.98 | 1.00 | 0.99 |

This is a correlation over four models, and states with a cube in the gripper were
not tested. On cube-triple-noisy the actor already outscores 99% of BC samples when
nothing has moved for 80 steps, so following this critic harder will not help.

**scene-play: the actor is hardly guided.** It outscores only 49-56% of BC samples.
Placing the cube in the drawer fails even with oracle steps (tasks 3-5: 35-65%).

## Tried without training, no gain

20 episodes per task, so differences below about 0.08 are not resolved.

- Best of 4-128 critic-ranked candidates: scene-play 0.39-0.46 (base 0.47),
  cube-double-noisy 0.21 and 0.11 (0.21), cube-triple-play 0.16-0.17 (0.23),
  puzzle-3x3-play 0.83 (0.79).
- Sampling from the prior or actor after a stall: scene-play 0.37-0.52 (0.47),
  cube-double-noisy 0.15-0.25 (0.21), cube-triple-noisy 0.02-0.03 (0.03).
- Midpoints chosen from 60,000 dataset states by the critic: no closer than
  random states; score and true distance correlate at about 0 on 4x5 and 4x6.

Execution is exhausted: stronger use of the same critic does not help.

## Proposed experiments, in order

These are hypotheses; none has been trained.

1. **puzzle-3x3-play, critic accuracy.** Untested there: batch 2048-4096, weight
   decay 0.03-0.1 (0.01 and 0.3 were tried), larger heads. Screen at 50k steps
   with the press test; continue only runs that reach about 0.95 / 0.90 at one
   and two presses, the level of the noisy model.
2. **Play cubes and scene-play, critic positives.** Add a small share (5-10%) of
   positives in which an object lies displaced and at rest, keeping the rest at
   discount 0.95. This needs a new sampler option. Risk: a 30% share of far goals
   (`far_fraction`) reduced cube-double-play from 0.44 to 0.07, so start small.
   Screen with the starting-distance test: no untouched cube at 5-6 cm.
3. **Noisy cubes, last 5 cm.** Add critic negatives whose goal differs from the
   positive only by a 4-10 cm shift of one cube. This needs a new loss term. Screen
   at 50-100k steps with the layout test: "at the goal over 5 cm off" should rise
   from 0.80 to about 0.95 on cube-double-noisy before training continues. Capacity
   alone gave 0.00-0.03 on cube-triple-noisy over 800k steps. Feeding `goal - state`
   to the policy was dropped: its first linear layer already sees both.
4. **Large puzzles, planning.** These already reach Table 1, so this is for margin.
   Extend the critic's range with a composed objective (bootstrapped or
   triangle-inequality distance), then add a high-level CVAE that proposes a
   state 25-50 steps ahead. The high level alone would inherit the present
   critic's six-press limit. The oracle column is the upper bound.
