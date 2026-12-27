# Configs

Each file is complete and runs with `uv run craft --config <file>`. Every experiment
uses training seed 0.

| Folder | Method | Tasks | Results |
| --- | --- | --- | --- |
| [`experiment`](experiment) | Latent CVAE (main method), H = 5; also `smoke.yaml`, a synthetic plumbing check | 18 manipulation | [manipulation_analysis.md](../docs/manipulation_analysis.md) |
| [`cvae_action`](cvae_action) | Direct-action CVAE, untuned | 18 manipulation | [cvae_action_tuning.md](../docs/cvae_action_tuning.md) |
| [`cvae_action_tuned`](cvae_action_tuned) | Direct-action CVAE, tuned KL target | 18 manipulation | [cvae_action_tuning.md](../docs/cvae_action_tuning.md) |
| [`chunk_length`](chunk_length) | Latent CVAE, H = 10 | 10 manipulation | [chunk_length_ablation.md](../docs/chunk_length_ablation.md) |
| [`action_chunk_length`](action_chunk_length) | Direct-action CVAE, H = 10 | 10 manipulation | [action_chunk_length_ablation.md](../docs/action_chunk_length_ablation.md) |
| [`craft_action`](craft_action) | Deterministic direct actor (`method: craft`) | 7 manipulation | [craft_direct_action.md](../docs/craft_direct_action.md) |
| [`ablation`](ablation) | Deterministic actor, output space × BC space on a frozen representation | Cube Single Noisy | none recorded; [design](../docs/method.md#actor-bc-2x2-ablation) |
| [`locomotion`](locomotion) | Latent CVAE | 7 locomotion, PointMaze | not fully validated; [settings](../docs/method.md#locomotion-configs) |

- `cvae_action_tuned` keeps the 1M-step tuning schedule. Pass the `--steps` value in the
  file header to reproduce the selected checkpoint. The chunk-length documents list the
  steps and overrides for each H.
- `cvae_action` pairs with `experiment` by filename. The direct actor matches the latent
  actor plus decoder within 0.22% by parameter count. Eight latent configs were retuned
  after the pairs were run, so those pairs also differ in budget or goal options.
- `scripts/run_output_action.py --method cvae --gpus 0,1` trains all of `cvae_action`;
  the default `--method craft` trains `craft_action`. Add `--dry-run` to validate only.
