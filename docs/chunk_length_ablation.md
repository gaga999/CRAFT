# Chunk-length ablation

This ablation asks whether the CVAE actor can generate longer action chunks (training length H = 10, 25 or 50) and still match the shipped H = 5 results. A chunk of H actions is generated, the first h ≤ H are executed, and then the policy replans. Every trained model is evaluated at several h.

## What changed

Relative to each task's shipped config ([`configs/experiment`](../configs/experiment)):

| Setting | Values tried | Notes |
| --- | --- | --- |
| `agent.chunk_length` (H) | 5, 10, 25, 50 | H = 5 is the shipped value. |
| `evaluation.execution_length` (h) | 5, 10, 25, 50, with h ≤ H | Each snapshot is evaluated at every h. Training is unaffected. |
| `agent.target_kl` | shipped value (`a`), or about shipped × 5/H (`k`); some runs went tighter | The KL to the prior is averaged over H × latent dimensions, so the same target allows about H/5 times the total KL. The `k` scaling keeps the total budget constant. |
| `agent.kl_weight` (β of the encoder KL to N(0, I)) | shipped value; 0.03, 0.1, 0.3, 1.0 on the small tasks | A larger β keeps the latent close to the prior, so the decoder sees fewer off-distribution latents. It made puzzle-3x3-noisy H = 10 and cube-single-noisy H = 25 work. |
| `data.discount` (geometric goal-sampling offset) | shipped value; 0.95, 0.97, 0.98, 0.99 | 0.97 made puzzle-3x3-noisy H = 10 work. 0.98 and 0.99 were worse on cube-single-play, and 0.99 failed on puzzle-3x3-noisy. |
| `agent.policy_width` | shipped value; 512 tried on puzzle-4x4-noisy | No gain. |
| `agent.mixed_precision`, `agent.decoder_batch_size` | `true`, 512 for every run | These are speed settings only; most shipped configs already use them. |

Everything else is unchanged:

- Goal-side training and the network.
- The evaluation protocol: the same variants as the shipped table (`mean / 1`, `sample / 1`, `mean / 8`), with no arm masking or layout knowledge.
- Seed 0 for training.

Runs were trained to the original table's step counts. The shipped H = 5 numbers were not rerun. Runs that needed more steps were resumed with `scripts/sweep.py --resume --extend`, which matches a longer first run because no optimizer setting depends on the total step count.

Success is in %. Held-out numbers use seed 12345 and 50 episodes per task, the same protocol as the shipped table. Tuning numbers use seed 0 and 20 episodes per task, and are less reliable.

## Results at the table step counts (held-out)

**Bold** means the result matches or beats the shipped H = 5 result.

| Task (steps, evaluation) | Shipped H = 5 | H | `target_kl` | h = 5 | h = 10 | h = 25 | h = 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cube-single-play (200k, mean / 1) | 95.2 | 5 (rerun) | 0.15 | **98.4** | | | |
| | | 10 | 0.15 | **98.8** | **99.2** | | |
| | | 25 | 0.15 | **99.2** | **100.0** | 94.4 | |
| | | 50 | 0.15 | 92.0 | **99.2** | 50.0 | 33.2 |
| | | 50 | 0.015 | **98.0** | 74.8 | 4.0 | 1.2 |
| cube-double-noisy (100k, sample / 1) | 35.2 | 5 (rerun) | 0.05 | 25.2 | | | |
| | | 10 | 0.05 | **37.6** | 31.2 | | |
| | | 10 | 0.025 | **37.6** | 28.8 | | |
| | | 25 | 0.02 | 31.6 | 27.2 | 10.8 | |
| cube-double-play (300k, sample / 1) | 61.2 | 10 | 0.15 | 53.2 | 40.0 | | |
| | | 10 | 0.075 | 54.8 | 50.4 | | |
| | | 25 | 0.03 | 35.2 | 41.6 | 16.0 | |
| | | 25 (320k) | 0.03 | 43.6 | 57.6 | 21.6 | |
| scene-play (300k, sample / 1) | 63.2 | 10 | 0.15 | **71.6** | **70.0** | | |
| | | 10 | 0.075 | **69.2** | **69.6** | | |
| | | 25 | 0.06 | **66.0** | 59.6 | 15.2 | |
| puzzle-4x4-play (650k, mean / 8) | 76.8 | 10 | 0.06 | 76.4 | 55.2 | | |
| | | 10 | 0.03 | 76.4 | 58.8 | | |

The shipped value is the best of several runs and snapshots, so it is optimistic. Rerunning H = 5 with seed 0 under the ablation settings gave lower results than the table:

| Task | Rerun H = 5 (held-out) | Table |
| --- | --- | ---: |
| cube-double-noisy | 25.2 / 32.8 / 32.0 at 100k / 150k / 200k | 35.2 |
| cube-double-play | 52.8 / 42.0 / 43.6 at 100k / 150k / 200k; with `target_kl` 0.075: 49.2 / 54.4 / 54.8 | 61.2 |
| scene-play | 59.6 / 62.0 at 150k / 200k | 63.2 |
| puzzle-4x4-play | 69.6 / 74.8 at 150k / 200k | 76.8 |

## Small tasks: H = 10 and 25 (held-out)

The second round covered the tasks with small scenes or high shipped success: cube-single-noisy, puzzle-3x3-play, puzzle-3x3-noisy and scene-noisy. The changed settings are listed per row. Other settings are the shipped ones (cube-single-noisy: `kl_weight` 0.3, `target_kl` 0.1; puzzle-3x3-play: 0.01, 0.25, discount 0.98; puzzle-3x3-noisy: 0.01, 0.5, discount 0.95; scene-noisy: 1.0, 0.05).

| Task (steps, evaluation) | Shipped H = 5 | H | Change | h = 5 | h = 10 | h = 25 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| cube-single-noisy (300k, mean / 1) | 99.2 | 10 | none | **99.2** | 98.0 | |
| | | 10 | `target_kl` 0.05 | **100.0** | **99.2** | |
| | | 25 | `kl_weight` 1.0, `target_kl` 0.04 | 93.2 | 97.6 | 91.2 |
| | | 25 | `kl_weight` 0.03, `target_kl` 0.04 | **100.0** | 98.0 | 37.2 |
| puzzle-3x3-noisy (320k, sample / 1) | 100.0 | 10 | `kl_weight` 0.3, `target_kl` 0.25, discount 0.97 | 97.6 | 66.0 | |
| | | 10 | same, discount 0.98 | 76.8 | 62.8 | |
| | | 10 | `kl_weight` 1.0, `target_kl` 0.25, discount 0.98 | 62.4 | 67.2 | |
| | | 10 | `kl_weight` 0.1, `target_kl` 0.25 | 46.4 | 56.4 | |
| puzzle-3x3-play (100k, sample / 1) | 97.2 | 10 | none | 90.4 | 85.6 | |
| | | 10 | `kl_weight` 0.1 | 90.4 | 82.4 | |
| | | 10 | `target_kl` 0.125 | 40.8 | 44.8 | |
| | | 25 | `kl_weight` 0.3 | 76.8 | 44.0 | 23.6 |
| | | 25 | `kl_weight` 1.0 | 74.0 | 45.2 | 32.8 |
| | | 25 | `kl_weight` 2.0 | 88.8 | 79.6 | 29.6 |
| | | 25 | `kl_weight` 0.5 | 77.6 | 74.4 | 35.6 |
| | | 25 | `kl_weight` 0.3, `target_kl` 0.15 | 86.0 | 61.6 | 36.4 |
| puzzle-3x3-play, longer training | 97.2 (100k) | 25 | `kl_weight` 0.3, 200k | 86.4 | 65.6 | 38.4 |
| | | 25 | `kl_weight` 0.3, 250k | 91.2 | 53.6 | 36.0 |
| scene-noisy (200k, sample / 1) | 47.2 | 10 | none | 37.2 | 44.0 | |
| | | 10 | `target_kl` 0.025 | 40.0 | 42.4 | |
| | | 25 | none | 37.2 | 43.2 | 25.6 |
| | | 25 | `target_kl` 0.02 | 36.4 | 34.0 | 20.4 |
| scene-noisy (100k, sample / 1) | | 10 | none | **55.2** | **54.4** | |
| | | 10 | `target_kl` 0.025 | **54.0** | 46.8 | |

puzzle-3x3-noisy H = 25 failed; see the next section. puzzle-3x3-play was also trained past the table step count, because extra steps clearly helped; those rows give the step count. The H = 25 `kl_weight` 2.0 run reaches 88.8 at the table's 100k.

## Task and H combinations that were not tuned close (best attempts, held-out)

These combinations stayed well below the shipped H = 5 result. Each row is one of the best attempts, chosen by tuning results, then evaluated with the held-out protocol. A seed-0 rerun of H = 5 is listed where one exists.

| Task (evaluation) | Shipped H = 5 | H | Change, step | h = 5 | h = 10 | h = 25 | h = 50 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| puzzle-3x3-noisy (sample / 1) | 100.0 (320k) | 5 (rerun) | none, 200k, two runs | 92.4 / 50.8 | | | |
| | | 25 | none, 200k | 0.4 | 27.6 | 8.0 | |
| | | 25 | `target_kl` 0.1, 200k | 22.0 | 19.2 | 10.4 | |
| | | 25 | `kl_weight` 0.01, `target_kl` 0.5, discount 0.97, 100k | 0.0 | 47.2 | 4.0 | |
| | | 25 | `kl_weight` 0.3, `target_kl` 0.5, 150k | 0.0 | 22.8 | 34.0 | |
| puzzle-4x4-noisy (mean / 8) | 73.6 (200k) | 5 (rerun) | none, 200k | 79.2 | | | |
| | | 10 | `target_kl` 0.25, 200k | 30.4 | 14.4 | | |
| | | 10 | `target_kl` 0.125, 200k | 32.0 | 24.0 | | |
| | | 10 | `target_kl` 0.25, width 512, 100k | 37.2 | 17.6 | | |
| cube-double-play (sample / 1) | 61.2 (300k) | 50 | `target_kl` 0.015, 200k; tuning only, no checkpoint kept | 26 | 24 | 14 | 7 |

In the puzzle-3x3-noisy H = 25 runs, usually only the easiest task (task 1) was solved. h = 5 is often 0 there, so replanning after only 5 of the 25 generated steps hurts these policies; the cause was not investigated.

## Held-out results at other snapshots

These are checks at earlier steps of the same runs, used to see whether a difference is stable or just one snapshot.

| Task | H | `target_kl` | Step | h = 5 | h = 10 | h = 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cube-double-noisy | 10 | 0.05 | 150k / 200k | 54.4 / 50.4 | 38.8 / 40.4 | |
| | 10 | 0.025 | 150k / 200k | 46.0 / 46.4 | 40.8 / 38.4 | |
| cube-double-play | 10 | 0.15 | 100k / 150k / 200k | 43.6 / 47.6 / 55.2 | 48.0 / 42.0 / 44.4 | |
| | 10 | 0.075 | 100k / 150k / 200k | 52.8 / 51.6 / 57.6 | 56.0 / 48.0 / 57.2 | |
| | 25 | 0.03 | 150k / 200k | 35.6 / 41.6 | 34.0 / 40.4 | 13.2 / 15.6 |
| scene-play | 10 | 0.15 | 150k / 200k | 69.6 / 71.2 | 61.6 / 66.0 | |
| | 10 | 0.075 | 150k / 200k | 70.0 / 70.4 | 68.8 / 70.4 | |
| puzzle-4x4-play | 10 | 0.125 | 150k / 200k | 59.6 / 53.6 | 32.4 / 34.8 | |
| | 10 | 0.06 | 150k / 200k | 65.6 / 59.2 | 45.2 / 36.8 | |
| | 10 | 0.03 | 150k / 200k | 58.4 / 64.4 | 56.8 / 52.8 | |

## Runs that failed (tuning only)

These runs were never close enough to the shipped results to justify held-out evaluation. Values are the best tuning result over all snapshots.

| Task (shipped H = 5) | H | `target_kl` / other change | Best tuning, h = 5 / 10 / 25 / 50 |
| --- | ---: | --- | --- |
| puzzle-3x3-noisy (100.0 at 320k; H = 5 rerun 88 at 200k) | 10 | 0.5 | 11 / 11. H = 10 later worked with `kl_weight` 0.3 and discount 0.97 (held-out table above). |
| | 10 | 0.25, to 320k | 30 / 33 |
| | 10 | 0.125, to 320k | 39 / 25 |
| | 10 | 0.5, discount 0.98 | 5 / 8 |
| | 25 | 0.5 | 17 / 39 / 14 |
| | 25 | 0.1 | 22 / 20 / 10 |
| | 25 | `kl_weight` 0.3, 0.25 or 0.1, discount 0.98, to 320k | 6 / 31 / 23 |
| | 25 | `kl_weight` 0.3, 0.25 or 0.1, discount 0.97, stopped at 250k | 22 / 26 / 17 |
| | 25 | `kl_weight` 0.3, 0.5 or 1.0, discount 0.97, to 320k | 1 / 35 / 17 |
| | 25 | `kl_weight` 1.0, 0.25, discount 0.97, to 320k | 0 / 17 / 25 |
| | 25 | `kl_weight` 0.01 (0.5) or 0.1 (0.25), discount 0.97, stopped at 200k | 23 / 43 / 17 |
| | 25 | `kl_weight` 0.3, 0.25 or 0.5, discount 0.96, stopped at 150k | 13 / 17 / 18 |
| | 25 | `kl_weight` 0.3 or 2.0, 0.5, discount 0.95, stopped at 200k | 2 / 20 / 32 |
| puzzle-3x3-play (97.2 at 100k) | 10 | `kl_weight` 0.3 or 1.0; `target_kl` 0.5 | 68 / 44 |
| | 25 | discount 0.97 or 0.95 with `kl_weight` 0.3; `target_kl` 0.5 | 49 / 35 / 29 |
| scene-noisy (47.2 at 200k) | 10 | discount 0.97 | 54 / 55; same as the shipped discount |
| puzzle-4x4-noisy (73.6 at 200k; H = 5 rerun 72 at 200k) | 10 | 0.25 | 31 / 34 |
| | 10 | 0.125 | 38 / 28 |
| | 10 | 0.06, stopped at 100k | 33 / 22 |
| | 10 | 0.03, stopped at 100k | 24 / 11 |
| | 10 | 0.25 or 0.125, width 512, stopped at 100k | 40 / 28 |
| cube-double-play (200k) | 25 | 0.15 | 11 / 10 / 9 |
| | 50 | 0.015 | 26 / 24 / 14 / 7 |
| | 50 | 0.005 | 17 / 20 / 6 / 2 |
| cube-double-noisy (200k) | 25 | 0.01 | 31 / 18 / 11 |
| scene-play | 25 | 0.03 | 36 / 24 / 3. Alpha diverged and the update became nonfinite near 211k. |
| puzzle-4x4-play (200k) | 10 | 0.25 | 49 / 26 |
| cube-single-play (200k) | 5 / 10 / 25 | 0.15, discount 0.98 or 0.99 | H = 25: 93 / 97 / 61; worse than discount 0.95 at every H |

## Findings

- **Longer generation works when `target_kl` is scaled down.** With h ≤ 10, H = 10 matches or beats the shipped H = 5 result on four of the five representative tasks:
  - cube-single-play: +4.
  - cube-double-noisy: +2.
  - scene-play: +6 to +8.
  - puzzle-4x4-play: −0.4, at h = 5.

  cube-double-play is 6 points below the table, but at or above every seed-0 H = 5 rerun. Its H = 25 run at 320k comes within 3.6 points at h = 10.

  Longer chunks match H = 5 on fewer tasks. H = 50 does so only on cube-single-play. H = 25 does so on cube-single-play and, at h = 5, on scene-play (66.0 against 63.2).
- **Scale `target_kl` with H.**
  - With the shipped target, long chunks drift from the data and exploit the critic. Examples: cube-double-play H = 25 reached 11%, and puzzle-3x3-noisy H = 10 reached 11%.
  - Scaling by about 5/H fixed most cube and scene cases.
  - The right scale depends on the task:
    - It must not be too tight. scene-play H = 25 at 0.03 (×0.2) diverged; 0.06 (×0.4) was stable.
    - cube-single-play H = 50 was better with the shipped target. Its success is near the ceiling and the data are clean.
    - Puzzle-3x3-play got worse with a tighter target (H = 10 at 0.125: 40.8).
- **On the small tasks, a larger `kl_weight` matters more than `target_kl`.** Raising the encoder β keeps the latents the decoder is trained on close to the prior that the actor samples from. It took cube-single-noisy H = 25 at h = 25 from 37 to 91 and puzzle-3x3-play H = 25 at h = 10 from 44 to 80. With a shorter value-goal offset (discount 0.97), it also made puzzle-3x3-noisy H = 10 reach 97.6 at h = 5, where tasks 4 and 5 had always failed before.
- **Replanning matters more than chunk length.** Executing a whole long chunk open loop (h = 25 or 50) always cost a lot. cube-single-play H = 25 kept 94.4 at h = 25; elsewhere h = 25 gave 10–22. The decoder's validation reconstruction error grows with H (at H = 50 it was 3 times the training error), so the late actions of a chunk generalize poorly.
- **Puzzle tasks prefer short execution.** On puzzle-4x4-play and puzzle-3x3-noisy, H = 10 matches H = 5 only when replanning every 5 steps. Executing 10 steps loses about 20–30 points. puzzle-3x3-noisy H = 25 never passed 43% in about 15 configurations; usually only the easiest task was solved. puzzle-4x4-noisy H = 10 also stayed far below H = 5. Button-press sequences there need precise, frequent feedback.

## Reproduction

[`configs/chunk_length`](../configs/chunk_length) has one file per task with the full
H = 10 settings and the task's evaluation mode. Train to the step in the table, then
evaluate the final checkpoint. For Scene Play:

```bash
# Train. H = 10 needs no override; for H = 25 add agent.chunk_length=25 and the table's extras.
uv run --extra cuda craft --config configs/chunk_length/scene_play.yaml --steps 300000

# Evaluate the printed session directory. Only h changes.
RUN=runs/chunk_length/scene_play-<timestamp>-<id>
uv run python scripts/evaluate.py --config $RUN/config.yaml \
  --restore $RUN/checkpoint.msgpack --evaluation-seed 12345 evaluation.execution_length=10
```

Each row is the held-out checkpoint with the best mean of h = 5 and h = 10, so its step can
differ from the table step count above. Expected scores read h = 5 / 10 / 25.

| Config | H | `--steps` | Extra overrides | Expected |
| --- | ---: | ---: | --- | --- |
| `cube_single_play` | 10 | 200000 | none | 98.8 / 99.2 |
| | 25 | 200000 | none | 99.2 / 100.0 / 94.4 |
| `cube_single_noisy` | 10 | 300000 | none | 100.0 / 99.2 |
| | 25 | 300000 | `agent.kl_weight=0.03 agent.target_kl=0.04` | 100.0 / 98.0 / 37.2 |
| `cube_double_play` | 10 | 200000 | none | 57.6 / 57.2 |
| | 25 | 320000 | `agent.target_kl=0.03` | 43.6 / 57.6 / 21.6 |
| `cube_double_noisy` | 10 | 150000 | none | 54.4 / 38.8 |
| | 25 | 100000 | `agent.target_kl=0.02` | 31.6 / 27.2 / 10.8 |
| `scene_play` | 10 | 300000 | none | 71.6 / 70.0 |
| | 25 | 300000 | `agent.target_kl=0.06` | 66.0 / 59.6 / 15.2 |
| `scene_noisy` | 10 | 100000 | none | 55.2 / 54.4 |
| | 25 | 200000 | none | 37.2 / 43.2 / 25.6 |
| `puzzle_3x3_play` | 10 | 100000 | none | 90.4 / 85.6 |
| | 25 | 100000 | `agent.kl_weight=2.0` | 88.8 / 79.6 / 29.6 |
| `puzzle_3x3_noisy` | 10 | 320000 | none | 97.6 / 66.0 |
| | 25 | 100000 | `agent.kl_weight=0.01 agent.target_kl=0.5` | 0.0 / 47.2 / 4.0 (failed) |
| `puzzle_4x4_play` | 10 | 650000 | none | 76.4 / 58.8 |
| `puzzle_4x4_noisy` | 10 | 200000 | none | 32.0 / 24.0 |

- H = 50 on Cube Single Play: `--steps 200000 agent.chunk_length=50`, expected
  92.0 / 99.2 / 50.0 / 33.2.
- To execute a whole 25-step chunk on Cube Single Noisy, use `agent.kl_weight=1.0` and
  `agent.target_kl=0.04`: 93.2 / 97.6 / 91.2.

Expect similar, not identical, scores. The published runs were trained with
`scripts/sweep.py`, some of them resumed, and scored with
`scripts/evaluate_snapshots.py`. These apply the same update and episode seeds, but batch
runs and environments, so rounding and the policy's sampling noise differ. The rows were
also picked by these same scores, which makes them slightly optimistic.

## Limitations

- **One seed.** Differences under about 10 points are within the run-to-run spread seen between snapshots (for example, cube-double-play H = 5 reruns span 42–55).
- **No held-out results for the failed runs.** Their comparison uses tuning results, against a tuning rerun of H = 5.
- **Shipped configs are unchanged.** The ablation checkpoints are in `runs/final_hz/` and the full per-snapshot tuning tables are in `runs/final_hz/summary.md` (both are untracked run data).
