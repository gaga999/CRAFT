# Variance tempering of the precision penalty (Cube Double Play)

[`precision_sampled`](cvae_mechanism.md) constrains a deterministic
direct-action actor with ½ Σ (μ_π − μ_p)² / σ_p² and scores the critic at
tanh(μ_π + sg(σ_p) ε). It reaches 54.8% at 300k, against 25.2% for a tight
uniform penalty. This study asks whether success falls as the learned variance
structure is removed gradually:

  w_i(β) = (σ_p,i²)^(−β) · mean(σ_p^−2) / mean(σ_p^−2β),  β ∈ {0, 0.25, 0.5, 0.75, 1}.

## Answer

- **Partial tempering costs nothing.** β = 0.75 scores 53.6% and 55.2% at 300k
  on two seeds (β = 1: 54.8% and 46.8%). Its actor stays much closer to the
  prior everywhere.
- **Removing the structure in pre-tanh space is not a usable objective.** For
  β ≤ 0.5 the 0.3 budget is infeasible. α grows at Adam's maximum rate, the
  critic's share of the actor gradient falls to about 1e-20, the actor only
  tracks the prior, and every run stops on a nonfinite update (127k, 132k,
  150k). Success at the last snapshot is 2.8–16.8%. The cause is not the trust
  region on informative entries; it is a third job of the learned variance,
  described [below](#why-pre-tanh-flattening-is-infeasible).
- **With saturation handled, flattening costs about 6–10 points, not
  monotonically in β.** When the same tempering is applied to executed actions,
  all β are feasible. Averaged over two seeds and the 250k/300k checkpoints,
  success is 38.2% (β = 0), 46.4% (0.25), 42.1% (0.5), 38.9% (0.75) and 48.3%
  (β = 1). The same configuration differs by up to 10 points between seeds, so
  only the pooled gap (41.4% for the eight β < 1 runs against 48.3%) is
  suggestive, and no trend in β is resolved.
- **Precise entries stay pinned at every β.** The rescaling holds the mean
  weight at E[σ_p⁻²] ≈ 80, roughly the precision of the median precise entry
  (1/0.011). Every feasible arm keeps the deviation on the 75% most precise
  entries at 0.002–0.007, inside the range where earlier arms learned
  (≤ 0.011). Flattening at matched mean weight therefore never removes the
  constraint that the [mechanism study](cvae_mechanism.md#answer) found
  necessary. What it moves is the freedom among the uncertain entries.

The hypothesis "removing the variance structure degrades the policy" is
therefore confirmed only in the trivial sense: β = 0 in pre-tanh space
collapses. Between β = 0.75 and 1 nothing is lost. In executed coordinates the
loss is modest and not graded.

## Design

All arms are `precision_sampled` with one change. Same tuned config, joint
1M schedule stopped at 300k, dual α with target 0.3, guidance noise
sg(σ_p) ε with the prior's own σ_p, deterministic mean-action evaluation
(50 episodes per task, evaluation seed 12345). β = 1 is the existing
`precision_sampled` run: its saved config is identical and its source differs
only by the tempering code. Seed 1 replicates were added for every arm that
reached 300k.

**Normalization.** The weights are rescaled within each actor batch, using the
detached prior, so their mean equals the batch mean of σ_p⁻²; at β = 1 the
factor is exactly 1. Under a dual constraint a constant factor on the weights
is a change of budget. Holding the mean weight fixed keeps the cost of an equal
shift in every entry, and therefore what the 0.3 budget allows in total,
independent of β, so β redistributes the budget rather than loosening it. The
factor is stable (78.6–81.5 for β = 0 across batches of 1,024) and is logged as
`actor/precision_scale_train`. Other normalizations define other experiments.
The geometric mean, for example, gives β = 0 a weight of 29 instead of 80,
which makes the constraint looser.

**Two coordinate systems** (`agent.precision_space`):

| Space | w_i(β) before rescaling | β = 0 | β = 1 |
|---|---|---|---|
| `pre_tanh` (requested) | σ_p^−2β | uniform on (μ_π − μ_p)² | original |
| `executed` | J² (J σ_p)^−2β, J = 1 − tanh² μ_p | uniform on J²(μ_π − μ_p)² ≈ (tanh μ_π − tanh μ_p)² | original |

The executed space was added after the pre-tanh sweep proved infeasible. It
applies the same tempering to the linearized executed action, using the prior's
delta-method variance (J σ_p)². Because J ≈ 0 for saturated entries, it also
leaves the saturated decile almost unconstrained for every β < 1, where β = 1
gives it a small weight (1/σ_p² ≈ 0.02). The two spaces therefore bracket the
treatment of saturated entries: pre-tanh pins them, executed frees them. They
agree, apart from the factor J², on the 90% of entries the prior identifies.

## Results

Success (%) at 300k and the mean of the 250k and 300k checkpoints, per seed.
Standard error from episodes is about 3 points per evaluation.

| Space | β | 300k (s0, s1) | 250–300k (s0, s1) | mean |
|---|---:|---|---|---:|
| both | 1 (original) | 54.8, 46.8 | 53.2, 43.4 | 48.3 |
| pre-tanh | 0.75 | 53.6, 55.2 | 50.8, 53.4 | **52.1** |
| pre-tanh | 0.5 | infeasible: 16.8 at 150k (s0) | — | — |
| pre-tanh | 0.25 | infeasible: 10.8 at 100k (s0) | — | — |
| pre-tanh | 0 | infeasible: 2.8 at 100k (s0) | — | — |
| executed | 0.75 | 38.4, 34.4 | 36.6, 41.2 | 38.9 |
| executed | 0.5 | 48.8, 43.2 | 45.4, 38.8 | 42.1 |
| executed | 0.25 | 54.8, 45.6 | 50.4, 42.4 | 46.4 |
| executed | 0 | 43.2, 39.2 | 39.4, 37.0 | 38.2 |

References from the [mechanism study](cvae_mechanism.md#results) (seed 0, 300k):
`uniform_tight_sampled` 25.2%, `precision` (Q at the mean) 30.4%, the BC prior's
mean action 6.0% (β = 1 run, 300k).

![Success and alpha during training](figures/cvae_tempering_training.png)

### Where each actor departs from the prior

Mean (tanh μ_π − tanh μ_p)² on 8,192 validation chunks, binned by prior
variance (300k, seed 0; bin edges σ_p² = 0.0068, 0.0076, 0.011, 0.048, 2.8).
Seed 1 reproduces every bin within 40%, with the largest differences in the
lowest-variance bin. The infeasible pre-tanh arms are shown at 100k.

| Arm | <10% | 10–25 | 25–50 | 50–75 | 75–90 | >90% |
|---|---:|---:|---:|---:|---:|---:|
| β = 1 | 0.0018 | 0.0010 | 0.0021 | 0.016 | 0.106 | 0.33 |
| pre-tanh 0.75 | 0.0005 | 0.0003 | 0.0007 | 0.006 | 0.040 | 0.089 |
| pre-tanh 0 (100k) | 0.0015 | 0.0012 | 0.0024 | 0.015 | 0.038 | 0.028 |
| executed 0.75 | 0.0024 | 0.0013 | 0.0029 | 0.016 | 0.102 | 0.65 |
| executed 0.5 | 0.0025 | 0.0013 | 0.0027 | 0.012 | 0.081 | 0.59 |
| executed 0.25 | 0.0032 | 0.0014 | 0.0028 | 0.010 | 0.063 | 0.47 |
| executed 0 | 0.0023 | 0.0010 | 0.0019 | 0.008 | 0.045 | 0.34 |
| `uniform_tight_sampled` | 0.0035 | 0.0014 | 0.0026 | 0.010 | 0.039 | 0.052 |

![Success against beta and deviation by prior-variance bin](figures/cvae_tempering_summary.png)

| Arm (251–300k, seed mean) | α | critic gain over data | action MSE / data var. | Q-to-penalty gradient ratio |
|---|---:|---:|---:|---:|
| β = 1 | 0.15 | 0.64 | 0.34 | 0.64 |
| pre-tanh 0.75 | 0.48 | 0.13 | 0.19 | 0.07 |
| executed 0.75 | 0.13 | 0.69 | 0.53 | 0.69 |
| executed 0.5 | 0.13 | 0.61 | 0.47 | 0.69 |
| executed 0.25 | 0.14 | 0.49 | 0.41 | 0.62 |
| executed 0 | 0.20 | 0.30 | 0.34 | 0.38 |
| pre-tanh 0–0.5 (at failure) | 6e16–7e17 | −0.05 to −0.11 | 0.18–0.23 | ~1e-20 |

## Why pre-tanh flattening is infeasible

The top-variance decile consists of censored ±1 commands. There the prior's
pre-tanh mean is not identified: median |μ_p| = 6.0, σ_p² up to 55, and the
prior's own mean moves by Δ² ≈ 3.6 between 250k and 300k. Pre-tanh distance in
these entries has no effect on the executed action (tanh′ ≈ 0), yet a uniform
pre-tanh weight of 80 charges it in full. The learned variance discounts these
coordinates by 1/σ_p². Tempering removes that discount.

Scored under each β-weighting at 300k, the β = 1 actor would cost:

| β | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---:|---:|---:|---:|---:|
| pre-tanh | 111 | 20 | 3.7 | 0.93 | 0.38 |
| executed | 1.8 | 0.93 | 0.59 | 0.42 | 0.38 |

against a budget of 0.3. In executed coordinates, a moderate pull back toward
the prior meets the budget. In pre-tanh coordinates with β ≤ 0.5, even pure
tracking of the drifting prior mean stays above it: 9–11 at β = 0, 1.0 at
β = 0.5. Because Adam's step size does not grow with α, a larger multiplier
cannot close the gap. This is the failure mode of arm E
([mechanism study](cvae_mechanism.md#why-be-fail)).

## Interpretation

What one seed pair can and cannot say:

- **The trust region on precise entries is the robust ingredient.** It holds at
  every feasible β because the mean-weight rescaling keeps precise entries
  expensive. All feasible arms learn (≥ 34% at 300k), far above the prior (6%)
  and above `uniform_tight_sampled` (25%).
- **Proportional freedom on uncertain entries is not required.** Pre-tanh
  β = 0.75 moves the 75–90% bin by 0.04 instead of 0.11, the top decile by 0.09
  instead of 0.33, and has a quarter of the critic gain (0.13 against 0.64). It
  still scores at least as well as β = 1 on both seeds. Freedom in the
  uncertain entries is therefore not the active ingredient in the 25-point gap
  between `precision_sampled` and `uniform_tight_sampled`. The
  [mechanism report](cvae_mechanism.md#mechanism) attributed it there; that is
  not supported at β = 0.75.
- **Freeing the saturated decile is the clearest correlate of lower success.**
  Across the 12 runs that reached 300k, late success correlates with the
  top-decile deviation at Spearman −0.64, against −0.31 for the precise 75% and
  −0.25 for the 75–90% bin. Every executed β < 1 run frees the saturated
  entries more than β = 1 (0.34–0.77 against 0.33) and scores lower on average.
  The executed arms do not decline in order of their top-decile deviation, so
  this remains a correlation among confounded arms, not an intervention.
- `uniform_tight_sampled` (25%) roughly matches executed β = 0 (38%) on the
  identified entries and differs mainly in pinning the saturated decile (0.05
  against 0.34). The two also differ in penalty form (exact tanh distance at
  budget 0.01) and have one and two seeds. The comparison does not isolate
  either factor.

## Limitations

- Two training seeds for the feasible arms; one for the infeasible pre-tanh
  arms, whose failure is structural (the floor is measured above). The same
  configuration (β = 1) differs by 8–10 points between seeds, comparable to the
  differences between executed β.
- The executed family changes two things as β falls: weights on identified
  entries and the near-zero weight on saturated ones. A family that flattens
  only the identified entries was run later: see the
  [saturation-controlled ablation](saturation_controlled_ablation.md), where the
  mask rescues β = 0.5 but not β ≤ 0.25.
- One normalization (mean weight) and one budget (0.3). A looser normalization
  would make low-β pre-tanh arms feasible by loosening the precise entries,
  which the mechanism study already showed fails.
- One task, 300k updates, deterministic actors with prior-noise guidance only.

## Reproduce

```bash
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda MUJOCO_GL=egl
export WANDB_MODE=offline XLA_PYTHON_CLIENT_PREALLOCATE=false
# Arms: precision_sampled_b{000,025,050,075} (pre-tanh) and
# precision_sampled_exec_b{000,025,050,075}; beta = 1 is precision_sampled.
.venv/bin/python scripts/cvae_mechanism.py precision_sampled_exec_b025 [--seed 1]
```

Evaluation follows the [mechanism study](cvae_mechanism.md#reproduce), with
names `<arm>[_seed1]-<k>k`. Results and figures (read-only on runs):

```bash
A=scripts/cvae_mechanism_analysis.py; R=runs/cvae_mechanism/results
JAX_PLATFORMS=cpu .venv/bin/python $A evaluations runs/cvae_mechanism/eval \
  --output $R/evaluations_tempering.json
JAX_PLATFORMS=cpu .venv/bin/python $A curves <arm>=<run> ... --output $R/curves_tempering.json
JAX_PLATFORMS=cpu .venv/bin/python $A displacement <arm>=<run>/snapshot-300000.msgpack ... \
  --output $R/displacement_tempering.json    # also _100k and _seed1
uv run --no-project --with matplotlib python scripts/plot_cvae_tempering.py $R docs/ablation/figures
```

Interrupted seed-1 evaluation attempts are kept in
`runs/cvae_mechanism/eval/interrupted/` and are not used.
