# Saturation-controlled variance ablation (Cube Double Play)

## 1. Executive summary

**Does learned prior variance provide useful adaptive regularization beyond its
role in handling tanh saturation?**

**Yes, beyond saturation of the prior mean at the 0.99 threshold, on the
evidence of one training seed. Its full strength is not needed: β = 0.5 and
0.75 train and score no lower than β = 1. How much of the benefit is softer
tanh compression just below the threshold is not resolved.**

- **The mask rescues β = 0.5, not β = 0.25 or 0.** With saturated entries
  handled identically, C trains to 300k and scores 64.4%; its unmasked
  counterpart failed at 150k. D and E still diverge and stop on a nonfinite
  update at 169k and 134k.
- **Uniform weighting is worse even without the dual instability.** In a
  diagnostic with the same fixed multiplier, β = 0 trains stably and scores
  19.8% (mean of 250k and 300k) against 59.4% for β = 1. The four β = 1 runs
  available score 43–59%.
- **What uniform weighting gets wrong is the uncertain, non-saturated
  entries.** The 10% with the largest prior variance carry 75% of E's penalty.
  Precise entries stay close to the prior in every variant.
- **A, B and C are not separable.** They score 47.2%, 58.2% and 56.2% late,
  within the 16-point range of the β = 1 runs. This is not evidence that they
  are equal.
- **Predicted critic gain does not predict success across variants.**

## 2. Motivation and hypotheses

The [tempering study](cvae_tempering.md) flattened the precision weights of a
deterministic direct-action actor. In pre-tanh space every β ≤ 0.5 collapsed,
but saturated entries were a confounder: their pre-tanh deviations are large
and have almost no effect on the executed action.

- **H1:** learned variance regularizes usefully beyond saturation handling.
- **H2:** its main benefit is accommodating tanh saturation.

If H2 held, uniform weights on the non-saturated entries should perform like
learned precision once saturated entries are treated identically.

## 3. Formulation

With prior N(μ_p, σ_p²) and actor mean μ_π in pre-tanh space, p_i = 1/σ_p,i²
and m_i = 1[|tanh μ_p,i| > 0.99]:

    L_reg = ½ mean_i w_i (μ_π,i − μ_p,i)²
    w_i   = p_i              if m_i = 1
            C_β p_i^β        if m_i = 0
    C_β   = Σ_{m=0} p_i / Σ_{m=0} p_i^β

- **Scope.** C_β is computed over the non-saturated entries of the whole actor
  batch (512 chunks × 25 entries), as in the tempering study.
- **Reduction.** The existing code averages over entries where the request
  writes a sum. The mean is kept so that A equals the baseline and the 0.3
  budget keeps its meaning.
- **Empty groups.** With no non-saturated entry, C_β = 1 and is unused. With no
  saturated entry the weights reduce to the earlier pre-tanh tempering.
- The prior, the mask and C_β are detached. Guidance noise keeps the original
  σ_p at every β.

## 4. Implementation verification

`agent.precision_saturation: 0.99` enables the mask
([precision_weights](../../src/craft/agents/cvae.py)); `null` keeps earlier
behaviour.

| Check | Result |
|---|---|
| β = 1 weights with the mask | bit-identical to 1/σ_p², C = 1 |
| Three updates with and without the mask at β = 1 | bit-identical agent state (CPU) |
| A against the original run on GPU, steps 1,000 and 2,000 | α 0.7541 and 0.5932, training penalty 0.0881 and 0.1062 in both |
| Non-saturated weight total, saturated weights | equal to the original at every β |
| Penalty contributions | groups and percentile bins sum to the regularizer |
| Empty groups, invalid options, prior frozen by actor updates | covered in `tests/test_cvae.py` |

All runs share one source hash (`ef6394d6`).

## 5. Configurations

The base is the [tuned Cube Double config](../../configs/cvae_action_tuned/cube_double_play.yaml)
with the `precision_sampled` objective: dual α, budget 0.3, joint 1M schedule
stopped at 300k, training seed 0. Only the penalty weights differ.

| Variant | Arm | β | α |
|---|---|---:|---|
| A | `sat_b100` | 1 | dual |
| B | `sat_b075` | 0.75 | dual |
| C | `sat_b050` | 0.5 | dual |
| D | `sat_b025` | 0.25 | dual |
| E | `sat_b000` | 0 | dual |
| *Diagnostic* | `sat_b100_fixed`, `sat_b000_fixed` | 1, 0 | fixed at 0.15 |

The diagnostic is not part of the prescribed design. It separates
redistributing the weight from the dual update diverging. 0.15 is the value
A's dual settled at.

Success is the mean over five tasks with 50 episodes each, evaluation seed
12345 and mean actions. The endpoint, fixed before training, is the mean of the
250k and 300k snapshots.

One training seed was run per variant by request. Two seed-1 runs were
interrupted at 62k and are not used.

## 6. Results

Success (%). Episode sampling alone gives a standard error of up to about 3
points per evaluation.

| Variant | Seed | 50k | 100k | 150k | 200k | 250k | 300k | 250–300k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A (β = 1) | 0 | 10.8 | 20.0 | 26.8 | 40.0 | 42.8 | 51.6 | **47.2** |
| B (β = 0.75) | 0 | 14.4 | 25.2 | 42.0 | 55.2 | 54.8 | 61.6 | **58.2** |
| C (β = 0.5) | 0 | 9.2 | 15.6 | 38.0 | 54.4 | 48.0 | 64.4 | **56.2** |
| D (β = 0.25) | 0 | 3.2 | 13.2 | 16.0 | failed at 169k | | | — |
| E (β = 0) | 0 | 4.8 | 10.8 | failed at 134k | | | | — |
| *β = 1, fixed α* | 0 | 12.8 | 16.0 | 38.4 | 42.0 | 57.6 | 61.2 | **59.4** |
| *β = 0, fixed α* | 0 | 2.4 | 9.6 | 13.2 | 20.8 | 22.0 | 17.6 | **19.8** |

Per task at the last snapshot:

| Variant | Snapshot | Single | Double 1 | Double 2 | Swap | Stack |
|---|---|---:|---:|---:|---:|---:|
| A | 300k | 100 | 56 | 64 | 0 | 38 |
| B | 300k | 94 | 88 | 76 | 6 | 44 |
| C | 300k | 86 | 74 | 90 | 16 | 56 |
| D | 150k | 62 | 2 | 0 | 8 | 8 |
| E | 100k | 52 | 0 | 0 | 0 | 2 |
| *β = 1, fixed α* | 300k | 98 | 84 | 78 | 6 | 40 |
| *β = 0, fixed α* | 300k | 56 | 10 | 12 | 0 | 10 |

**Run-to-run noise.** Four runs with β = 1 weights score 53.2 and 43.4 (earlier
study, seeds 0 and 1), 47.2 (A) and 59.4 (fixed α): mean 50.8, SD 7.0. A and
its fixed-α version have nearly identical late diagnostics yet differ by 12
points. β = 0 at fixed α lies 31 points below that mean, outside a 95%
prediction interval of about ±25 points for one new run. That interval pools
two seeds and two α modes, so it is a rough guide.

## 7. Training curves and diagnostics

![Training curves](figures/saturation_training.png)

![Weights, penalty and deviation by group](figures/saturation_groups.png)

Medians over the last 50k updates of each run, so D and E are measured just
before failure. Validation penalties are heavy-tailed: 4 of B's 290 batches
after 10k exceed 3 (maximum 127), driven by entries with very small σ_p.

| | A | B | C | D | E | β=1 fixed | β=0 fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| α | 0.15 | 0.16 | 0.27 | 1e14 | 3e14 | 0.15 | 0.15 |
| Penalty, training | 0.29 | 0.29 | 0.29 | 0.43 | 1.05 | 0.29 | 1.37 |
| Constraint violation | −0.01 | −0.01 | −0.01 | 0.13 | 0.75 | (−0.01) | (1.07) |
| Penalty, saturated | 0.064 | 0.061 | 0.055 | 0.039 | 0.050 | 0.061 | 0.078 |
| Penalty, non-saturated | 0.28 | 0.35 | 0.38 | 0.49 | 1.23 | 0.27 | 1.85 |
| Q-to-penalty gradient ratio | 0.61 | 0.35 | 0.15 | 4e-16 | 6e-17 | 0.62 | 0.14 |
| Q, actor action | 3.11 | 3.00 | 2.78 | 2.29 | 2.32 | 3.14 | 2.79 |
| Q, prior action | 2.46 | 2.46 | 2.51 | 2.27 | 2.32 | 2.49 | 2.50 |
| Critic gain over data | 0.62 | 0.48 | 0.22 | −0.01 | −0.02 | 0.63 | 0.26 |

Constraint violation is the training penalty minus 0.3. It is in parentheses
where α is fixed and the budget is not enforced.

Squared deviation from the prior, pre-tanh / executed:

| Group | A | B | C | D | E | β=1 fixed | β=0 fixed |
|---|---|---|---|---|---|---|---|
| Saturated | 31 / 0.28 | 28 / 0.17 | 28 / 0.067 | 18 / 0.018 | 24 / 0.009 | 30 / 0.29 | 42 / 0.031 |
| Non-saturated | 0.18 / 0.031 | 0.11 / 0.020 | 0.067 / 0.013 | 0.038 / 0.009 | 0.032 / 0.009 | 0.17 / 0.031 | 0.046 / 0.014 |
| Precise (≤ 75%) | 0.0053 / 0.0043 | 0.0043 / 0.0036 | 0.0027 / 0.0022 | 0.0018 / 0.0015 | 0.0024 / 0.0019 | 0.0051 / 0.0043 | 0.0058 / 0.0048 |
| Uncertain (> 75%) | 0.70 / 0.11 | 0.42 / 0.069 | 0.25 / 0.044 | 0.15 / 0.031 | 0.12 / 0.030 | 0.68 / 0.11 | 0.17 / 0.041 |
| 0–25% | 0.0014 / 0.0013 | 0.0016 / 0.0016 | 0.0008 / 0.0008 | 0.0004 / 0.0004 | 0.0005 / 0.0005 | 0.0014 / 0.0014 | 0.0028 / 0.0027 |
| 25–50% | 0.0020 / 0.0018 | 0.0019 / 0.0017 | 0.0012 / 0.0011 | 0.0007 / 0.0006 | 0.0009 / 0.0008 | 0.0021 / 0.0019 | 0.0030 / 0.0027 |
| 50–75% | 0.012 / 0.0097 | 0.0095 / 0.0075 | 0.0061 / 0.0048 | 0.0044 / 0.0034 | 0.0057 / 0.0043 | 0.012 / 0.0094 | 0.012 / 0.0086 |
| 75–90% | 0.076 / 0.041 | 0.056 / 0.025 | 0.029 / 0.015 | 0.026 / 0.013 | 0.032 / 0.016 | 0.076 / 0.041 | 0.047 / 0.023 |
| 90–100% | 1.6 / 0.22 | 0.97 / 0.13 | 0.56 / 0.087 | 0.31 / 0.058 | 0.25 / 0.050 | 1.6 / 0.21 | 0.34 / 0.069 |

Mean penalty weight:

| Group | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| Saturated | 0.11 | 0.15 | 0.11 | 0.12 | 0.12 |
| 0–25% | 150 | 138 | 125 | 107 | 85 |
| 50–75% | 71 | 78 | 85 | 87 | 85 |
| 90–100% | 2.1 | 5.4 | 13 | 30 | 85 |

**Saturation.** 8.5% of entries are saturated in every run. Their mean
|μ_p| is about 8.8 late in training. The prior itself moves by a mean square of
about 4 there between 250k and 300k (0.004 executed). In the top-variance non-saturated bin it moves by
0.5–0.7 (0.04 executed), so that drift does change actions. About 1.4% of
entries cross the threshold between those snapshots.

## 8. Comparison with the tempering study

| β | Pre-tanh, no mask | Pre-tanh, mask | Executed space, no mask |
|---:|---|---|---|
| 1 | 53.2, 43.4 | 47.2 | same as pre-tanh |
| 0.75 | 50.8, 53.4 | 58.2 | 36.6, 41.2 |
| 0.5 | failed at 150k | **56.2** | 45.4, 38.8 |
| 0.25 | failed | failed at 169k | 50.4, 42.4 |
| 0 | failed | failed at 134k (fixed α: 19.8) | 39.4, 37.0 |

Late success (%), one value per seed.

The earlier report attributed the collapse at β ≤ 0.5 to saturated entries.
That holds at β = 0.5. At β ≤ 0.25 it is incomplete: with saturated entries
removed from the tempering, the rest is enough to break the budget.

![Success against beta and against critic gain](figures/saturation_outcome.png)

## 9. Mechanistic interpretation

**1. Does preserving saturated precision prevent the collapse?** At β = 0.5,
yes. At 0.25 and 0, no. E's penalty never comes down to the budget, so α grows
until the critic's share of the gradient vanishes and an update is nonfinite.
Even with the critic silenced, E's actor pays 1.05.

**2. Is uniform weighting comparable to learned precision?** No. Under the dual
it cannot be trained. At equal fixed α it is 40 points lower and behind at every
snapshot.

**3. Is performance monotone in β?** Feasibility is ordered: β ≥ 0.5 trains,
β ≤ 0.25 does not, and E fails before D. Among β ≥ 0.5, success is not ordered
and the differences are within noise.

**4. Does removing the weighting cause excessive deviation in precise
entries?** No. Under the dual E's precise entries move less than A's, because α
explodes. At fixed α the most precise quarter moves twice as far (0.0027 against
0.0014 executed), still an order of magnitude below the ≥ 0.034 of the arms
that failed in the [mechanism study](cvae_mechanism.md#answer).

**5. Does critic gain translate into improvement?** Not across variants. C and
β = 0 at fixed α have similar gains (0.22 and 0.26) and score 56% and 20%; A has
three times C's gain and does not score higher. Within each run, gain falls
while success rises. A gain near zero, as in D and E, does coincide with little
improvement.

**6. Is there regularization beyond saturation handling?** Yes, relative to the
0.99 mask. The intervention changes only non-saturated weights, so the 40-point
gap at fixed α is caused by them, subject to the one-seed caveat.

*Likely mechanism, not established.* A uniform weight of about 85 replaces 2 on
the most uncertain entries. Their prior means are poorly determined and keep
drifting, so the penalty is spent tracking them: they supply about three
quarters of it at β = 0, against about a sixth in A. Success is not explained
by deviation size alone, because C and β = 0 at fixed α have similar freedom on
uncertain entries (0.044 and 0.041).

## 10. Limitations and alternative explanations

- **Soft saturation remains.** Entries with 0.9 < |tanh μ_p| ≤ 0.99 are 2.5% of
  all entries but 41% of the penalty at β = 0 and fixed α. A smooth form of H2
  could explain part of the gap. It does not explain E's infeasibility fully:
  without those entries E's 100k actor would still pay 0.68 against 0.3. The
  estimate drops their cost without retraining.
- **Executed-space tempering is a warning sign.** At β = 0 it discounts tanh
  compression smoothly and scored 38.2%, between the 19.8% here and the 50.8%
  of β = 1. It also frees saturated entries, so the two are not a clean pair.
- **One training seed.** Failures at β ≤ 0.25 match a penalty floor measured
  before training. The performance comparisons are less certain.
- **Equal α is not equal constraint.** At α = 0.15, β = 0 realizes a penalty of
  1.37 against 0.29. The diagnostic matches the multiplier and total weight,
  not the realized penalty. No other α was tried.
- **Mean-matched normalization is a choice.** Another C_β, or a larger budget,
  could make low β feasible by loosening precise entries.
- One task, 300k updates, a deterministic actor with prior-scaled guidance
  noise.

## 11. Recommended next experiment

**Combine the mask with executed-space weights on non-saturated entries, at
fixed α.** Compare w_i ∝ J_i² (uniform in executed action, J = 1 − tanh² μ_p)
with w_i = p_i, both keeping p_i on saturated entries, with three seeds each.

- If the gap to learned precision closes, the remaining benefit is soft tanh
  compression, which favours a smooth H2.
- If it stays large, learned variance carries information beyond the action
  transform, which supports H1 in its strong form.

**Follow-up:** the [soft-saturation ablation](soft_saturation_ablation.md)
(Traditional Chinese) ran a related comparison with the exact tanh distance and
constant weights, on one seed.

The J² version needs `precision_saturation` to accept `precision_space: executed`, which
is currently rejected. A second α for β = 0 would test the matching caveat.

## Reproduce

```bash
scripts/run_saturation_ablation.sh train 4 sat_b100:0 sat_b000:0 sat_b050:0 \
  sat_b025:0 sat_b075:0 sat_b000_fixed:0 sat_b100_fixed:0
scripts/run_saturation_ablation.sh eval 4 sat_b100:0 sat_b000:0 sat_b050:0 \
  sat_b025:0 sat_b075:0 sat_b000_fixed:0 sat_b100_fixed:0
A=scripts/saturation_ablation_analysis.py; R=runs/cvae_mechanism/results
RUNS="sat_b000:0 sat_b025:0 sat_b050:0 sat_b075:0 sat_b100:0 sat_b000_fixed:0 sat_b100_fixed:0"
JAX_PLATFORMS=cpu .venv/bin/python $A summary $RUNS --output $R/saturation_summary.json
JAX_PLATFORMS=cpu .venv/bin/python $A snapshots $RUNS --output $R/saturation_snapshots.json
uv run --no-project --with matplotlib python scripts/plot_saturation_ablation.py $R docs/ablation/figures
```

Predictions recorded before training are in
`runs/cvae_mechanism/results/saturation_predictions.md`: E and D infeasible, C
borderline, A and B feasible.
