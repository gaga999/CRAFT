# Does the latent space carry the prior-variance geometry? (Cube Double Play)

**Hypothesis.** The latent actor beats the direct-action actor because the
latent space implicitly holds an action-space geometry like the variance
σ_p² of the CVAE's learned action prior: rigid where demonstrations are precise,
free where they vary.

## Answer

**The geometry is there, and the latent actor behaves accordingly. That it is
the reason the latent actor wins is not established by these checkpoints.**

| Claim | Verdict | Main evidence |
|---|---|---|
| Decoder gain diag(JJᵀ) ranks action entries like σ_p² | **Supported** | Spearman 0.78–0.82 over all entries, 0.73–0.77 non-saturated, 0.30–0.44 saturated; untrained decoder −0.26 |
| The two geometries are the same | **Not supported** | On the precise half of entries the CVAE decoders' gain is over 200× below σ_p² and the rank correlation is only 0.15–0.24 |
| The latent actor protects low-variance entries and moves high-variance ones | **Supported, weaker than CVAE direct** | Displacement ratio uncertain/precise 6–15, against 1.7–2.1 for deterministic direct and 38–46 for CVAE direct |
| This geometry causes the latent actor's advantage | **Not established** | No CRAFT latent actor exists for this task; the available latent actors also have a KL budget and a learned prior; a direct actor without any variance weighting reaches a similar ratio (8.7) |

**Scope.** There is no checkpoint of CRAFT's deterministic latent actor on Cube
Double Play. "Latent actor" below means the CVAE latent actor (6 checkpoints).
For CRAFT itself only the decoder can be measured, so Experiment A covers it
and Experiment B does not.

## Setup

**Data.** 8,192 validation chunks (100 episodes, sampler seed 0) with the goal
distribution of the reference run; 5 steps × 5 coordinates = 204,800 entries.
All 12 checkpoints record the same dataset hashes. Actors use their mean
action. Intervals are 95% bootstraps over episodes and do not cover training
seeds, which are shown separately.

**Checkpoints.** Every available latent checkpoint is used, none was dropped.

| Role | Checkpoint | Step | Success |
|---|---|---:|---:|
| **CVAE direct**, source of the reference prior | `cube_double_ablation/A` seed 0 | 300k | 67.6% |
| CVAE direct, replicate | `prior_ablation` seed 42 | 300k | 34%ᵃ |
| **Deterministic direct**: data MSE, same critic and prior trajectory as the reference | `cvae_mechanism/craft_mse` seed 0 | 300k | 0% |
| Deterministic direct, original CRAFT run | `prior_bc/A` seed 42 | 300k | 0%ᵃ |
| **CVAE latent**, shared critic | `checkpoints_cvae/shared` seeds 0–2 | 200k | 42, 30, 38%ᵇ |
| **CVAE latent**, separate critic | `checkpoints_cvae/separate` seeds 0–2 | 200k | 47, 35, 39%ᵇ |
| Control: direct, tight uniform penalty | `cvae_mechanism/uniform_tight` | 300k | 32.8% |
| Control: direct, precision penalty | `cvae_mechanism/precision` | 300k | 30.4% |
| CRAFT decoder (no latent actor) | `prior_bc/A` seed 42 | 300k | – |

Success is 250 episodes unless marked. ᵃ In-training evaluation, 10 episodes per
task. ᵇ 250-episode re-evaluation in the checkpoint manifest, under an older
protocol (configs execute 2 steps per chunk instead of 5). **Success rates are
not comparable across protocols.** In particular, CVAE direct is not worse than
the latent actors here; the gap to explain is against *deterministic* direct.

**Coordinates.** Decoder and direct actors both end in tanh, a = tanh(u).
σ_p² is defined on u, while J_D = ∂D/∂z is on a. Both sides are therefore put in
one space:

| Space | Decoder | Prior |
|---|---|---|
| Pre-tanh (**primary**) | diag(J_u J_uᵀ), J_u = ∂u/∂z | σ_p² |
| Executed | diag(J_D J_Dᵀ) = (1−a²)² diag(J_u J_uᵀ) | Var[tanh N(μ_p, σ_p²)], by quadrature |

J is evaluated at the latent prior's mean for (s, g). The CRAFT decoder has no
latent prior, so it is evaluated at the encoder's latent of the data chunk, with
the latent LayerNorm inside the Jacobian. An entry is saturated if
|tanh μ_p| > 0.99 (8.5% of entries).

## Experiment A: decoder geometry against prior variance

![Geometry](figures/latent_prior_geometry.png)

Spearman correlation, means over seeds:

| Pre-tanh, against σ_p² | All | Non-saturated | Saturated |
|---|---:|---:|---:|
| CVAE latent, shared critic | 0.78 | 0.73 | 0.41 |
| CVAE latent, separate critic | 0.81 | 0.77 | 0.32 |
| CRAFT decoder | 0.80 | 0.75 | 0.25 |
| *Ceiling: second action prior (seed 42)* | 0.94 | 0.92 | 0.59 |
| *Untrained decoder* | −0.26 | −0.21 | 0.09 |

| Executed, against the prior's executed variance | All | Non-saturated | Saturated |
|---|---:|---:|---:|
| CVAE latent, shared critic | 0.66 | 0.68 | 0.56 |
| CVAE latent, separate critic | 0.70 | 0.73 | 0.61 |
| CRAFT decoder | 0.43 | 0.58 | 0.48 |
| *Ceiling: second action prior* | 0.87 | 0.88 | 0.63 |
| *tanh slope alone, no Jacobian (CVAE latent)* | −0.51 | −0.48 | 0.61 |

**What the agreement is not.** Non-saturated, pre-tanh, CVAE latent decoders:

- *Saturation or |μ_p|:* the partial correlation given |μ_p| is still 0.62–0.65.
  Moving the threshold between 0.9 and 0.999, or excluding entries that either
  model saturates, changes it by at most 0.03 (checked on seed 0 of each family).
- *Fixed differences between steps or coordinates:* within one step and
  coordinate it is 0.67–0.71. Swapping in another state's Jacobian leaves
  0.12–0.14, so the agreement is state-dependent.
- *The evaluation point:* using the actor's or the data's latent instead changes
  ρ by at most 0.06.

**Saturated entries are weak evidence.** In executed space the tanh slope alone
does as well as the full Jacobian there. In pre-tanh space ρ is 0.3–0.4 for the
CVAE decoders, and for CRAFT the partial correlation given |μ_p| is −0.02. Two
action priors agree only at 0.59 on these entries, whose σ_p² is poorly
determined because the data are censored at ±1.

**Similar ranking, different magnitude.** Median per σ_p² bin, pre-tanh:

| σ_p² percentile | <10 | 10–25 | 25–50 | 50–75 | 75–90 | >90 |
|---|---:|---:|---:|---:|---:|---:|
| σ_p² | 0.0063 | 0.0071 | 0.0084 | 0.019 | 0.14 | 15 |
| CVAE latent decoder (shared, seed 0) | 0.00003 | 0.00002 | 0.00004 | 0.0008 | 0.048 | 0.17 |
| CRAFT decoder | 0.013 | 0.015 | 0.018 | 0.040 | 0.12 | 2.3 |

- The CVAE decoder is closer to an on/off gate. Where actions are precise it
  almost ignores z; σ_p² there measures residual spread that z does not encode.
  Among the 50% most precise entries ρ is only 0.15–0.24 (ceiling 0.69).
- CRAFT's decoder ranks entries as well but has much less contrast: about 9×
  between the lowest and the 75–90% bin, against more than 1,000× for the CVAE. A
  unit latent step moves CRAFT's precise entries about as much as σ_p would
  allow. **The CVAE results of Experiment B should not be assumed for CRAFT's
  latent actor.**

**The decoder carries the geometry, not the latent prior.** The latent prior's
std is close to 1 everywhere (5th–95th percentile 0.91–1.03), so weighting by it,
diag(JΣ_zJᵀ), changes ρ by at most 0.02. The latent KL is close to a uniform L2 penalty on
z. Its unequal treatment of actions comes from the decoder.

## Experiment B: where each actor moves

![Displacement](figures/latent_prior_displacement.png)

Entries are binned by the reference σ_p². Displacement is
(tanh μ_π − tanh μ_p)², measured from the common reference prior.

| σ_p² percentile | <10 | 10–25 | 25–50 | 50–75 | 75–90 | >90 | All | Uncertain 25% / precise 75% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deterministic direct (MSE) | 0.068 | 0.067 | 0.070 | 0.078 | 0.10 | 0.15 | 0.085 | 1.7 |
| Deterministic direct, CRAFT run | 0.049 | 0.047 | 0.055 | 0.066 | 0.10 | 0.15 | 0.072 | 2.1 |
| CVAE latent, separate critic | 0.012 | 0.014 | 0.018 | 0.047 | 0.13 | 0.24 | 0.064 | 6.4, 7.6, 6.5 |
| CVAE latent, shared critic | 0.0051 | 0.0041 | 0.0065 | 0.029 | 0.12 | 0.24 | 0.052 | 11.0, 15.0, 12.5 |
| CVAE direct | 0.0008 | 0.0005 | 0.0011 | 0.0095 | 0.090 | 0.30 | 0.046 | 46 (seed 42: 38) |
| *Control: tight uniform* | 0.0042 | 0.0015 | 0.0029 | 0.010 | 0.038 | 0.056 | 0.015 | 8.7 |
| *Control: precision* | 0.0020 | 0.0009 | 0.0018 | 0.015 | 0.12 | 0.46 | 0.069 | 42 |

- **The latent actor has the protective pattern.** It moves uncertain entries as
  much as CVAE direct does, and precise ones 2–6× less than the deterministic
  actors. The total amount does not explain this: the separate-critic actors
  move 0.063–0.065 overall, the CRAFT run 0.072.
- **It protects less than CVAE direct,** by 3–7× on the precise 75%. The
  difference is in the tail. From its own prior, the latent actor moves 8–11% of
  precise entries by more than 0.1 (CVAE direct 6.5%, deterministic MSE 50%),
  and 1% of precise entries carry about half of its displacement there.
- **The pattern follows the decoder.** An actor's displacement from its own
  prior correlates with its own diag(JJᵀ) at 0.68–0.75, and at 0.65–0.71 within
  the precise entries.
- **Geometry alone is protective; optimization erodes it.** Random latent shifts
  of the same size as the actor's have a ratio of 15–22 but move precise entries
  18–35× less than the actor does. Critic guidance finds the few latent directions
  that do change them.

**Robustness.**

| Variation | Latent | Deterministic direct | CVAE direct |
|---|---:|---:|---:|
| Main analysis | 6.4–15.0 | 1.7–2.1 | 38–46 |
| Non-saturated entries only, own percentiles | 6.0–15.4 | 1.6–1.9 | 34–39 |
| Displacement from each actor's own prior | 5.1–11.8 | 1.7 | 25–46 |
| Reference prior from seed 42 | 6.6–15.5 | 1.8–2.1 | 36–41 |
| Uniform-future goals (the latent runs' training goals) | 5.2–13.0 | 1.4–1.9 | 39–47 |

The own-prior row matters most: a different model's prior already differs from
the reference more on uncertain entries (ratio 22–31 for the latent priors), so
the common reference alone could create part of the pattern.

## Confounding factors

1. **Latent space and regularizer change together.** The latent actors have a KL
   budget and a learned prior; the deterministic direct actors have a
   fixed-weight MSE to data. Experiment B cannot separate the two.
2. **The pattern does not require a variance geometry.** The tight uniform
   control has no variance weights and no decoder, yet has a ratio of 8.7 and
   learns (32.8%). It moves far less overall (0.015), so the latent actors are
   distinguished by combining the pattern with large moves on uncertain entries.
3. **Common cause.** σ_p² and the decoder gain both reflect how much actions vary
   given the state in the same dataset. Their correlation is expected of any
   well-fitted pair and does not show that one stands in for the other.
4. **Different training.** Latent runs: 200k steps, cosine critic, 128-d
   embedding, smaller policies, uniform goals, budget 0.15 over 40 dimensions.
   Direct runs: 300k steps, dot-product critic, 256-d, near goals, budget 0.3 over
   25 dimensions. Displacement size depends on all of these.
5. **Geometry does not separate success here.** The CRAFT run at 0% has a decoder
   with similar rank geometry; its direct actor simply does not act through it.
   Across the six latent checkpoints success varies (30–47%) with nearly constant ρ.
6. **diag(JJᵀ) is local and marginal.** The outputs are coupled (mean
   |off-diagonal correlation| of JJᵀ about 0.5), and actor shifts are not
   infinitesimal, as the random-shift comparison shows.
7. **Validation states only.** States visited by the policies are not covered, and
   the reference prior is itself a learned estimate.

## What would test the causal claim

These need training, which was out of scope:

1. **CRAFT's deterministic latent actor on Cube Double Play,** paired with the
   existing direct run (`prior_bc`, same frozen representation). This is the
   missing cell; without it the original latent-versus-direct gap cannot be
   attributed on this task.
2. **A direct actor with the decoder's metric:** penalty ½ Δuᵀ(JJᵀ + εI)⁻¹Δu in
   place of σ_p². If the geometry is the cause, it should recover much of the
   latent actor's success without a latent space.
3. **A latent actor with the geometry removed:** penalize executed displacement
   uniformly at the same total budget. If the geometry is the cause, success
   should fall towards that of the uniform direct actors.

## Numerical checks

| Check | Result |
|---|---|
| Restored latent actors against the original training code (4 of 6 checkpoints) | max action difference 6e-6 |
| Jacobian against central differences (CVAE, CRAFT with LayerNorm) | relative error 5e-4, 1e-4 |
| J_D = (1−a²) J_u, by differentiating through tanh | relative error 2e-7 |
| CVAE direct displacement against the [earlier study](cvae_mechanism.md) | same bins, 0.00085 to 0.295 |
| Executed variance against direct integration | within 0.3% |
| Bootstrap Spearman point estimate against SciPy | equal to 1e-15 |

Estimators are covered by `tests/test_latent_prior_geometry.py`. Jacobians use
float32 mixers even where training used bfloat16.

## Reproduce

```bash
OUT=runs/latent_prior_geometry
JAX_PLATFORMS=cpu .venv/bin/python scripts/latent_prior_geometry.py \
  --output $OUT/measurements.npz
.venv/bin/python scripts/latent_prior_geometry_analysis.py \
  $OUT/measurements.npz --output $OUT/results.json
uv run --no-project --with matplotlib python scripts/plot_latent_prior_geometry.py \
  $OUT/results.json docs/ablation/figures
```

`measurements.json` records every checkpoint's path, SHA-256, step and seed.
