# Can latent geometry close the direct/latent actor gap? (Cube Double Play)

Eight actors are trained against **one frozen critic** and compared with each
other. Six are direct-action actors that differ only in the metric of their
penalty. The other two are the original latent actors. The question comes from
[latent prior geometry](latent_prior_geometry.md#what-would-test-the-causal-claim):
does a direct actor that pays the decoder's metric behave like the latent actor?
Results are not in yet. The study is implemented and smoke-tested, and the
training runs are pending.

## Design

**Frozen modules.** Every group initializes the same four modules from one
checkpoint, and the report verifies that they are bit-identical across runs:

| Module | Source | Used by |
|---|---|---|
| critic: CVAE representation (score, posterior, decoder) | run A of the [mechanism study](cvae_mechanism.md), `snapshot-300000` (seed 0, sha256 `a6820d3e…`) | all; C2, D2, E2 |
| action prior N(μ_p, σ_p²), pre-tanh | same snapshot | B; deviation bins |
| deterministic CRAFT encoder and decoder | `runs/prior_bc/…-representation-…` (representation stage, 300k, **seed 42**, sha256 `8e2cb265…`) | C1, D1, E1 |
| latent prior p(z \| s, g) | trained here for 300k steps on the critic's posterior, KL(sg q ‖ p) | E2 |

300k is where the mechanism arms and the [geometry study](latent_prior_geometry.md)
took their reference prior. Frozen blocks run in float32; run A trained them in
bfloat16.

**Actor loss.** Q is the critic's score of the executed chunk, re-encoded under
the true state, at the actor's mean (no guidance noise). E1 and E2 decode first.
The guidance term is −Q / sg(mean |Q|), the normalization every earlier α was
measured under. For the direct groups, with δ = a_hat − a_data flattened in time
order (d_a = 25):

  penalty = δᵀ M δ / (2 d_a · c),   c = E_train[tr(M) / d_a]

| ID | Actor | M or penalty | α | Source of α |
|---|---|---|---:|---|
| A | direct | I (c = 1) | 19.8 | `uniform_tight` settled at 9.91 on mean (tanh μ − tanh μ_p)²; × 2 for the ½ |
| B | direct | diag 1 / (v + λ_p), v = Var[tanh u] under the action prior | 17.6 | `precision` (Q at the mean) settled at 0.173 on ½ mean δ_u²/σ_p² ≈ ½ mean δ²/v, so α = 0.173 c_B |
| C1 | direct | diag 1 / (G_ii + λ_det), CRAFT decoder | 204 | first-order cost of E1, see below |
| D1 | direct | (G + λ_det I)⁻¹, CRAFT decoder | 1495 | same |
| C2 | direct | diag 1 / (G_ii + λ_cvae), CVAE decoder | 169 | first-order cost of E2 |
| D2 | direct | (G + λ_cvae I)⁻¹, CVAE decoder | 266 | same |
| E1 | CRAFT latent (LayerNorm z) | mean (z_hat − z_data)², decoded by the CRAFT decoder | 1 | CRAFT's `bc_weight` |
| E2 | Gaussian latent | KL(π ‖ sg p) per latent dimension, decoded at the mean | 0.088 | the dual α of the shared-critic latent CVAE runs on this task at 200k (0.0896, 0.0870, 0.0871) |

G = J Jᵀ, with J = ∂D_exec(s, z)/∂z taken at the data's latent code: the CVAE
posterior mean, or the CRAFT latent (J includes its LayerNorm). Every metric
and target is detached, and α stays fixed.

**α for C and D.** To first order, moving the executed chunk by δ costs a
latent actor at least |Δz|² = δᵀ G⁺ δ. E1's penalty α_E1 |Δz|² / d_z therefore
equals the D penalty at α = 2 d_a c α_E1 / d_z = 1.25 c. With a unit-variance
latent prior, E2's KL mean part gives the same form with α_E2 / 2, so α = 0.055 c.
C uses the same constant as D for its decoder, so it is the diagonal approximation
of the same cost. These values are estimates: no earlier run has these metrics.

**Damping and normalization** are computed once by `calibrate`, before any
actor trains, on 16,384 fixed training chunks (own seed):
λ = 0.01 · E[tr(S)/d_a] for S = diag(v), G_det or G_cvae. The 1% relative
damping is an unvalidated design choice. The table values come from the shipped
sources. Calibration does not read the latent prior, so the same sources give
the same numbers:

| | λ | c (B / C / D) |
|---|---:|---|
| prior variance | 4.37e-4 | 101.7 |
| CRAFT decoder | 2.78e-4 | 163.3 / 1196 |
| CVAE decoder | 1.75e-4 | 3078 / 4842 |

**Shared across groups:** seed 0 (actor initialization, data order). The six
direct groups use one 261 × 7 tanh MLP with identical initial weights. E1 and E2
use 256 × 3, matched by parameter count to the direct actor once the decoder is
counted ([pairing](../../configs/output_action/cube_double_play.yaml)). Every actor
starts from random weights. E2 does not copy its prior, because in the original
joint runs that copy happened at step 0, while the prior was still untrained.
Training uses Adam (3e-4, no weight decay, clip 10) on batches of 512, the
mechanism arms' actor batch. The 1M actor schedule is stopped at 300k. Success
is the mean of 250k and 300k, with 50 episodes per task, evaluation seed 12345,
mean action and 5 executed steps per chunk.

**What the frozen latent spaces look like** (measured on the sources):
- The CVAE posterior carries about 0.05 nats per latent dimension, about 2 nats
  per chunk.
- For 88% of G_cvae's eigen-directions the eigenvalue is below λ_cvae, so D2
  pins almost every direction and leaves 2 or 3 free. C2 pins the 50% most
  precise entries about 10× harder than B.
- On validation chunks, Spearman of diag(G) with v is 0.43, 0.58 and 0.48 for
  the CRAFT decoder over all, non-saturated and saturated entries, the same as
  in [latent prior geometry](latent_prior_geometry.md). For the CVAE decoder it
  is 0.65, 0.66 and 0.52.

## Run

From the repository root (`.venv` from `uv sync --locked --extra cuda`):

```bash
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda MUJOCO_GL=egl
export WANDB_MODE=offline XLA_PYTHON_CLIENT_PREALLOCATE=false
G=scripts/latent_geometry.py; R=runs/latent_geometry

.venv/bin/python $G prepare                                  # -> $R/frozen-*/frozen.msgpack
.venv/bin/python $G prior --frozen $R/frozen-*/frozen.msgpack # 300k steps
P=$(ls -d $R/latent_prior-*)/checkpoint.msgpack
.venv/bin/python $G calibrate --frozen $P --output $R/calibration.json
.venv/bin/python $G train all --frozen $P --calibration $R/calibration.json --dry-run
.venv/bin/python $G train D1  --frozen $P --calibration $R/calibration.json
.venv/bin/python $G resume $R/D1-<timestamp>                  # after an interruption
.venv/bin/python $G evaluate $R/D1-<timestamp>                # 250k and 300k
.venv/bin/python scripts/latent_geometry_analysis.py --runs $R --eval $R/eval \
  --output $R/report.json
```

On a shared RTX 5080, an update takes about 4 ms for A, B, E1 and E2 (about
20 min for 300k) and 21 ms for C and D (about 1.8 h), where the 40-tangent
Jacobian dominates. `train all` runs the groups one after another. To run them
in parallel, start one `train <ID>` per process. The report fails if a group
has several runs (pass `--run D1=<run>`), if an evaluation breaks the protocol,
or if the frozen modules differ between runs.

For a seed-0 deterministic decoder, train a new CRAFT representation and pass
it to `prepare --deterministic`:

```bash
.venv/bin/python scripts/train.py --config configs/output_action/cube_double_play.yaml \
  output_dir=runs/latent_geometry/craft_representation \
  "train.stages=[{name: representation, steps: 300000}]" train.eval_interval=300001
```

## Report

`report.json` and the printed tables contain:
- success at 250k, at 300k and their mean, per group;
- executed deviation of each actor's mean chunk from the data and from tanh μ_p.
  It is measured on 8,192 validation chunks with the training goal
  distribution, in percentile bins of v (<10, 10–25, 25–50, 50–75, 75–90, >90).
  It also gives precise 75% against uncertain 25% with their ratio, and the
  saturated entries (|tanh μ_p| > 0.99);
- Spearman of diag(G) of each decoder with v, over all, non-saturated and
  saturated entries, with 95% intervals from a bootstrap over episodes;
- late-training means (251k–300k) of critic gain, action MSE, penalty, the
  Q-to-penalty gradient ratio and the normalized trace (≈ 1 if c fits).

## Verified and not verified

Verified by `tests/test_latent_geometry.py` and smoke runs on the real task:
- Var[tanh u] against dense integration;
- the decoder Gram against central differences for both decoders;
- the full metric against a dense inverse;
- each direct penalty, and its gradient (M δ / (d_a c)), against the formula;
- each update changes only its own module, and Q's gradient reaches every
  actor;
- the six direct groups start from identical weights;
- resume matches an uninterrupted run exactly, and the frozen modules equal the
  prior run's bit for bit;
- the evaluation protocol is checked;
- all eight groups and the prior stage train, validate and roll out on
  `cube-double-play-v0`. The normalized trace is 0.91–1.04 on training and
  validation batches;
- each group ran 10k GPU steps with finite losses. The critic gain over the data
  rose for A, B, E1 and E2. For C1 and D1 the Q-to-penalty gradient ratio stayed
  at 0.004–0.014, so at 10k their actors are mostly imitating.

Not verified:
- any learning result;
- that the first-order α conversion holds at the deviations reached;
- whether the new latent prior has unit variance (E2's conversion assumes it;
  `latent_prior/std_val` is logged);
- the effect of the seed-42 deterministic source;
- the effect of evaluating bfloat16-trained frozen blocks in float32.
