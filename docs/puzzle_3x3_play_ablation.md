# Puzzle 3×3 Play ablations

These tests ask why the direct-action CVAE scores below the latent CVAE on
`puzzle-3x3-play-v0`. They only change how a trained policy is executed; nothing
is retrained.

| Model | Actor and prior | KL target | Checkpoint |
|---|---|---:|---:|
| Latent | 256 × 3, then the decoder | 0.25 | 300k |
| Action | 263 × 7 | 0.25 | 200k |
| Small action | 256 × 3 | 0.25 | 250k |

All models use training seed 0. The action checkpoints are the ones selected in the
[tuning report](cvae_action_tuning.md). The latent model uses the
[earlier latent config](https://github.com/gaga999/CRAFT/blob/9545701/configs/experiment/puzzle_3x3_play.yaml),
which shares its training options with the action models. The tuning report uses its
84.8%. The later retuned latent model reaches 97.2%
([manipulation results](manipulation_analysis.md)). Every score is the success rate in percent over 250
episodes, 50 for each of the five tasks, with evaluation seed 4242. The binomial
standard error is at most 3.2 points. The report uses evaluation seed 777, which
explains small differences from its 41.6% (action) and 39.6% (small action).

## Using the prior

The prior imitates the data and is never trained on the critic. Here it replaces the
actor. Best of N draws N action chunks and executes the one that the model's own
critic scores highest for the final goal.

| Policy | Execution | Latent | Action | Small action |
|---|---|---:|---:|---:|
| **Actor** | **Best of 8 (official)** | **84.8** | **40.4** | **44.4** |
| Actor | Best of 64 | 86.4 | 49.6 | 49.2 |
| Actor | Mean chunk | 73.2 | 33.6 | 35.2 |
| Prior | Mean chunk | 0.0 | 0.4 | 0.0 |
| Prior | Best of 8 | 36.4 | 14.0 | 20.8 |
| Prior | Best of 64 | 52.4 | 33.6 | 31.6 |

- No prior solves the task with its mean chunk.
- With the critic choosing, samples from the latent prior are more useful than
  samples from either action prior.
- This does not show that the latent prior is better trained. A latent sample passes
  through the decoder, while an action sample adds independent noise to every action
  coordinate.

### Decoding the candidates before the critic chooses

Here every candidate first passes through the model's own encoder and decoder. The
critic then scores the decoded chunks and the best one is executed. The mean chunk
is always one of the candidates, as in the official setting.

| Policy | Candidates | Latent | Action | Small action |
|---|---|---:|---:|---:|
| Actor | Best of 8 (official) | 84.8 | 40.4 | 44.4 |
| Actor | Best of 8, decoded | 85.2 | **55.6** | **58.0** |
| Actor | Best of 64 | 86.4 | 49.6 | 49.2 |
| Actor | Best of 64, decoded | 85.2 | 52.4 | 58.0 |
| Prior | Best of 8 | 36.4 | 14.0 | 20.8 |
| Prior | Best of 8, decoded | 46.4 | 26.0 | 32.0 |
| Prior | Best of 64 | 52.4 | 33.6 | 31.6 |
| Prior | Best of 64, decoded | 53.2 | 44.0 | 46.8 |

- With 8 candidates, decoding raises both action actors by about 14 points without
  retraining. The latent actor does not change.
- More candidates do not add to this. Without decoding, 64 samples score 5 to 9
  points above 8. With decoding, 64 samples are no better than 8.
- With 64 prior samples it closes about half of the gap to latent for the action
  model and more for the small one. Much of the latent prior's advantage therefore
  comes from how samples become actions, not from a better prior.
- Even in their best setting, the action actors remain about 28 points below latent.

## Using the correct button as a guide

Pressing a button toggles it and its neighbors. At every decision, each five
environment steps, a solver finds a shortest solution from the current board. The
goal's button states are then replaced by the board after one press. The arm part of
the goal is unchanged. The solver knows the answer, so this is a diagnostic, not a
result.

With the official best of 8, the critic also scores the candidates for that goal:

| Who chooses the next button, best of 8 | Latent | Action | Small action |
|---|---:|---:|---:|
| The actor, from the final goal | **84.8** | 40.4 | 44.4 |
| The solver, first button of a shortest solution | **82.8** | 72.8 | 74.0 |

- The guide closes most of the gap to latent, from 44 to 10 points for the action
  model and from 40 to 9 for the small one. The action models mainly fail to choose
  the right button.
- About 10 points remain, so choosing buttons is not their only weakness.
- The latent actor gains nothing from the guide, so it already chooses well.

The mean chunk removes the critic's help and tests the actor alone. Here the critic
can also choose the button, by comparing one mean chunk per button:

| Who chooses the next button, mean chunk | Latent | Action | Small action |
|---|---:|---:|---:|
| The actor, from the final goal | 73.2 | 33.6 | 35.2 |
| The critic, among all 9 buttons | 23.6 | 35.6 | 31.6 |
| The critic, among buttons on a shortest solution | 76.0 | 86.8 | 74.0 |
| The solver, first button of a shortest solution | 76.4 | 82.4 | 73.6 |
| *Prior instead of actor, solver's button* | 0.0 | 0.0 | 0.0 |

- Without candidates, the guide brings both action models level with latent.
- No critic picks the right button when it compares nine one-press chunks directly.
- The priors do not follow the guide, so this skill is learned by the actor.

## Exchanging decoders

Both variants train an encoder and a decoder, but the direct-action policy does not
use its decoder to act. Here each trained actor is executed through either decoder,
with its mean chunk. Actions enter a decoder through the encoder of the same model.
The action model is the small one.

| Actor | Execution | Success |
|---|---|---:|
| Latent | Its own decoder | 73.2 |
| Latent | The action model's decoder, given the latent directly | 71.6 |
| Latent | Its own decoder, then the action model's encoder and decoder | 75.2 |
| Small action | Direct | 35.2 |
| Small action | Its own encoder and decoder | 38.0 |
| Small action | The latent model's encoder and decoder | 38.8 |

- For the mean chunk, the score follows the actor, not the decoder used at execution.
- The two latent spaces are compatible here, probably because both models start from
  the same seed. The decoder of a latent model with another seed gives 0.0, and 74.0
  after a linear map between the two latent spaces.
- This does not rule out an effect of the decoder during training, where the latent
  actor's gradient passes through it.

## Play against noisy data

The same test, action through the model's own encoder and decoder, on the action
models of both 3×3 datasets. Mean chunk. The large Puzzle 3×3 Noisy model is the
tuned one (KL target 1.0, 850k); the small one uses 0.5 and 450k.

| Dataset | Model | Direct | Through encoder and decoder |
|---|---|---:|---:|
| Play | Action | 33.6 | 31.6 |
| Play | Small action | 35.2 | 38.0 |
| Noisy | Action | 71.6 | **98.4** |
| Noisy | Small action | 45.2 | **70.8** |

For the mean chunk the decoder pass helps clearly on noisy data and not on play data.
On play data it helps only when it cleans up sampled candidates, as shown
[above](#decoding-the-candidates-before-the-critic-chooses).

## Button statistics

A press is correct if it lies on a shortest solution of the board before it. The
first press of each episode is not counted. A repeat presses the same button as the
press before. The policy sees the final goal.

| Dataset | Model, best of 8 | Success | Correct presses | Repeats | Presses per episode |
|---|---|---:|---:|---:|---:|
| Play | Latent | 84.8 | 82.9% | 15.9% | 8.4 |
| Play | Action | 40.4 | 68.4% | 19.9% | 10.6 |
| Play | Small action | 44.4 | 70.8% | 21.5% | 8.6 |

| Dataset | Model, mean chunk | Success | Correct presses | Repeats | Presses per episode |
|---|---|---:|---:|---:|---:|
| Play | Latent | 73.2 | 77.2% | 23.5% | 9.2 |
| Play | Action | 33.6 | 62.5% | 34.0% | 12.0 |
| Play | Small action | 35.2 | 63.8% | 33.8% | 10.3 |
| Noisy | Action | 71.6 | 99.7% | 0.4% | 5.2 |
| Noisy | Action, through encoder and decoder | 98.4 | 99.8% | 0.3% | 6.1 |

- On play data the action models choose worse than the latent model in both settings.
- With the mean chunk they also repeat presses more often. Best of 8 removes most of
  that difference.
- On noisy data the action model almost always chooses correctly and fails by
  pressing too slowly. The decoder pass makes it press in time.

## Limits

One environment and one training seed per model. The tests locate most of the failure in
the choice of button; they do not explain why the latent actor learns that choice.

## Reproduction

[`scripts/ablate_puzzle.py`](../scripts/ablate_puzzle.py) runs every row from a saved
snapshot. The checkpoints are not in the repository. Train them with seed 0 and the
settings and steps in the first table.

```bash
export JAX_PLATFORMS=cpu MUJOCO_GL=glfw
.venv/bin/python scripts/ablate_puzzle.py "$RUN/snapshot-200000.msgpack" --candidates 8
```

It prints the success rate and the button statistics over 50 episodes per task with
evaluation seed 4242.

| Row | Options |
|---|---|
| Actor, best of 8 / best of 64 / mean chunk | `--candidates 8` / `64` / `1` |
| Prior | add `--policy prior` |
| Decoded candidates, or mean chunk through encoder and decoder | add `--decode` |
| The solver chooses the button | add `--guide solver` |
| The critic chooses among all buttons | `--candidates 1 --guide critic` |
| The critic chooses among correct buttons | `--candidates 1 --guide critic-solver` |
| Latent actor, another model's decoder | `--candidates 1 --other OTHER.msgpack` |
| The same after a linear map | add `--align` (needs the dataset) |
| Any actor, then another model's encoder and decoder | `--candidates 1 --decode --other OTHER.msgpack` |
