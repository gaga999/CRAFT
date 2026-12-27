# CRAFT

**Contrastive Representation for Action Flow and Temporal Abstraction**

Code for *Leveraging Critic Representations for Action Chunk Generation in
Contrastive Reinforcement Learning*.

CRAFT is an offline goal-conditioned RL method that generates action chunks in the
latent space of a contrastive (CRL) critic. The critic's state-action encoder doubles
as the encoder of a CVAE: its latent feeds the contrastive head and decodes back to the
chunk. A behavior-cloning prior and a critic-guided actor both act in that latent space.
The implementation uses Flax NNX and supports the state-based, continuous-action
[OGBench](https://github.com/seohongpark/ogbench) datasets.

## Results

Success (%) on 18 OGBench manipulation datasets. *Best baseline* is the best method per
row in Table 1 of [Three Steps at a Time](https://arxiv.org/abs/2608.30640). CRAFT uses
one training seed and 250 evaluation episodes, with episode seeds not used for tuning.
Those episodes also chose among the final candidates, so the scores are slightly
optimistic.

| Task | Best baseline, play | CRAFT, play | Best baseline, noisy | CRAFT, noisy |
| --- | ---: | ---: | ---: | ---: |
| Cube Single | 81 | **95.2** | 99 | **99.2** |
| Cube Double | 40 | **61.2** | 25 | **35.2** |
| Cube Triple | 12 | **27.2** | **9** | 3.2 |
| Cube Quadruple | 0 | 0.0 | 0 | 0.0 |
| Puzzle 3×3 | 95 | **97.2** | 94 | **100.0** |
| Puzzle 4×4 | 62 | **76.8** | 42 | **73.6** |
| Puzzle 4×5 | 19 | **20.0** | 19 | **20.0** |
| Puzzle 4×6 | 16 | **29.6** | 18 | **27.2** |
| Scene | 54 | **63.2** | 30 | **47.2** |

Generating the latent works better than generating actions directly with the same critic.
Mean success (%) over 16 datasets, without Cube Quadruple:

| Actor output | Cube | Puzzle | Scene | All |
| --- | ---: | ---: | ---: | ---: |
| Action, latent actor's size | 37.4 | 27.7 | 3.0 | 28.3 |
| Action, size matched to actor plus decoder | 38.1 | 33.4 | 3.6 | 31.4 |
| Action, matched size and tuned KL target | | | | 42.4 |
| **Latent (CRAFT)** | **53.5** | **54.0** | **55.2** | **54.0** |

This comparison uses 84.8 for latent Puzzle 3×3 Play, from the config that shares its
training options with the action models, instead of the retuned 97.2 above. Full tables,
protocols and limitations are in the [documentation](docs/README.md).

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked                                       # add --extra cuda on NVIDIA Linux
uv run craft --config configs/experiment/smoke.yaml    # synthetic plumbing check
```

Train and evaluate one task. OGBench downloads its dataset on first use.

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda uv run --extra cuda craft \
  --config configs/experiment/cube_single_noisy.yaml

RUN_DIR="runs/your-printed-run-directory"
uv run python scripts/evaluate.py --config "$RUN_DIR/config.yaml" \
  --restore "$RUN_DIR/checkpoint.msgpack" --evaluation-seed 12345 evaluation.episodes=50
```

- Every config key can be overridden as `key=value`. `--dry-run` validates and prints the
  settings, `--steps N` limits the updates and `--name` sets the W&B run name.
- Runs log to Weights & Biases. Use `WANDB_MODE=offline` to log locally or
  `logging.backend=console` to disable it.
- [`configs/`](configs/README.md) lists which folder reproduces which result.
- [Usage](docs/usage.md) covers GPU memory, resume, staged training and sweeps.

## Method

```text
posterior q(z|s,A): CRL backbone -> (mu_q, log std_q) per action token   (never sees g)
critic:   phi = head([mu_q; e_s]),  psi = goal_encoder(g)
decoder:  D(s, z),  z ~ q
prior p(z|s,g):  BC policy, trained only by KL(sg q || p)
actor pi(z|s,g): -score(s, mu_q(s, D(s, z~pi)), g) / sg(mean|score|) + sg(alpha) KL(pi || sg p)
alpha:           dual update toward target_kl;   inference: D(s, mean of pi)
representation:  CRL + reconstruction_weight * rec + kl_weight * KL(q || N(0, I))
```

The actor is scored on the re-encoded chunk it would execute, which stops it from
exploiting the critic with latents the encoder never produces. `agent.actor_output=action`
replaces the latent by the action chunk, and `agent.method=craft` selects an earlier
deterministic actor. See [design decisions](docs/method.md), [options](docs/options.md)
and [metrics](docs/metrics.md).

## Repository

| Path | Content |
| --- | --- |
| [`src/craft/agents`](src/craft/agents), `losses`, `models` | CVAE and deterministic agents, objectives, networks |
| `src/craft/data`, `envs`, `trainers`, `evaluators`, `policies` | Goal sampling, OGBench, training loop, rollouts |
| `src/craft/config.py`, `experiments.py`, `cli.py`, `utils` | Settings, run assembly, entry points, checkpoints |
| [`configs`](configs/README.md) | One complete config per task and experiment |
| [`scripts`](scripts) | Training, evaluation, sweeps, tuning, diagnosis, figures |
| [`docs`](docs/README.md) | Results, design decisions and reference |
| [`poster`](poster/README.md) | Project poster and its LaTeX sources |

```bash
uv run python -m unittest discover -s tests
uv run ruff check .
```
