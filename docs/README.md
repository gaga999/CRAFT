# Documentation

## Results

| Document | Question | Configs |
| --- | --- | --- |
| [manipulation_analysis.md](manipulation_analysis.md) | Latent CVAE on 18 manipulation tasks, and why the remaining ones fail | `experiment` |
| [cvae_action_tuning.md](cvae_action_tuning.md) | Latent against direct action, with and without KL tuning | `cvae_action`, `cvae_action_tuned` |
| [puzzle_3x3_play_ablation.md](puzzle_3x3_play_ablation.md) | Why direct action trails latent on Puzzle 3×3 Play | - |
| [chunk_length_ablation.md](chunk_length_ablation.md) | Latent generation of 10, 25 and 50 actions | `chunk_length` |
| [action_chunk_length_ablation.md](action_chunk_length_ablation.md) | The same for direct action | `action_chunk_length` |
| [craft_direct_action.md](craft_direct_action.md) | Earlier deterministic direct actor | `craft_action` |

## Reference

| Document | Content |
| --- | --- |
| [method.md](method.md) | Design decisions, their sources and measurements |
| [usage.md](usage.md) | GPUs, stages, resume, evaluation, sweeps, throughput |
| [options.md](options.md) | Config keys |
| [metrics.md](metrics.md) | Logged metrics and what they diagnose |
