# Why the CVAE rescues the direct-action actor (Cube Double Play)

Deterministic CRAFT's direct-action actor scores 0% on `cube-double-play-v0`;
the [tuned direct-action CVAE](../cvae_action_tuning.md) scores 52–68%. This
report isolates the part of the CVAE objective responsible. Everything here
is one training seed on one task; see [limitations](#limitations).

## Answer

The learned prior acts as a **trust region in the prior's own metric**:
its variance tells the actor where it may leave the demonstrations. Two
effects, measured separately, account for most of the original CVAE (A):

1. **Necessary: the actor must stay on the prior where demonstrations are
   precise.** About three quarters of the action entries have a prior
   variance below 0.05 (median 0.011, pre-tanh). There the critic's action
   gradient is largest, and following it is exploitation: every objective
   that lets the actor move these entries by ≥ 0.034 (mean squared executed
   action) reaches 0%, whatever its critic, target or weighting, while every
   objective that keeps them ≤ 0.011 learns. CRAFT's fixed-weight MSE and
   the fixed-variance ablations B–D are in the first group.
2. **A further ~25 points: freedom where the prior is uncertain, used
   against a smoothed critic.** The precision-weighted penalty lets the
   actor move the uncertain quarter of entries 30–45× more than the precise
   ones, and A scores Q at a sample of an actor whose std stays at 0.92–0.97
   of the prior's. Neither ingredient helps alone; together they do:

   | Success at 300k | Q at the mean | Q at μ + σ ε |
   |---|---:|---:|
   | precision penalty (free on uncertain entries) | 30.4% | **54.8%** (σ_p of the state), **56.0%** (σ_p of another state) |
   | tight uniform penalty (pinned everywhere) | 32.8% | 25.2% |

   A itself reaches 67.6%.

The prior's *variance* does both jobs; the prior's *mean* is only the anchor.
State-dependent weighting is not itself required for effect 1: a uniform
constraint that is tight enough works as well as precision weighting
(33% vs 30%), but it also pins the uncertain entries, and then smoothing has
nothing to act on. The smoothing noise does not have to match the state:
noise scales drawn from another sample of the batch work as well.
Stochastic *execution* is not part of the mechanism: A's mean action scores
78.8% at 450k against 56.4% for its samples. The CVAE representation is not
the cause either: CRAFT's objective on the CVAE critic still scores 0%.

## Setup

All runs use the [tuned Cube Double config](../../configs/cvae_action_tuned/cube_double_play.yaml)
(seed 0, batch 1024, joint training on the 1M schedule stopped at 300k or
450k). In action mode the prior and the actor read only (s, g); the actor
affects nothing else. All arms therefore share the critic and the prior:
validation critic loss and prior NLL agree with A to about 1e-4 at every
logged step (GPU nondeterminism). Only the actor's objective changes.

Success is the mean over the five evaluation tasks, **50 episodes per task,
evaluation seed 12345, mean action** unless stated (standard error about
3 points at 50%). In-training evaluations (10 episodes per task) are used
only for monitoring.

Notation: per entry (chunk step × action coordinate) the prior is
N(μ_p, σ_p²) in pre-tanh space; the actor's mean is μ_π; executed actions are
tanh of these. KLs and penalties are means over the 25 entries and the batch.

## Why B–E fail

The A–E code paths implement the table they were designed from (unit tests
in `tests/test_cvae.py`; all A–D runs share the critic and prior
trajectory). The failures come from the designs, not from bugs.

| Arm | What changed | Failure | Evidence |
|---|---|---|---|
| B | prior std replaced by one fixed variance, 2.29 | trust region ~200× looser at the median entry | below |
| C | B + KL mean at atanh(clip(a)) | same as B | same signature |
| D | C + Q at the actor mean | same as B | same signature |
| E | data mean, learned std, KL target 0.3 | infeasible target, α → 1.7e18, nonfinite at 137k | below |
| E_relative | E with dual on KL excess over the prior's | biased target, looser constraint | below |

**B–D.** The fixed variance is the arithmetic mean of σ_p², dominated by the
top decile (σ_p² > 2.5, mostly censored ±1 commands). The median σ_p² is
0.0107, so the KL mean term ½(μ_π − μ_p)²/v is 214× weaker at the median and
the 0.3-nat budget allows an RMS pre-tanh shift of √(0.6 · 2.29) ≈ 1.2 in
*every* entry. Measured at 300k: B–D move the most precise decile of entries
by 0.26–0.38 (A: 0.0009) and the gripper by 0.25–0.43 (A: 0.004); the
critic's predicted gain over the data is 1.7–2.6 (A: 0.50) with action MSE
1.2–2.0× the data variance (A: 0.31). Evaluating the mean action instead of
a sample still gives 0% (300k and 450k), so the failure is in the actor
mean, not in execution noise. B–D are tests of a loose trust region, not of
"fixed versus learned" variance at matched strength.

**E.** With ã = atanh(clip(a, ±0.999)) and a reference N(ã, σ_p²),

  E_{a|s,g} KL(π ‖ N(ã, σ_p²)) = KL(π ‖ N(ā, σ_p²)) + Var(ã | s, g) / (2σ_p²),  ā = E[ã | s, g].

The gradient equals that of a KL to N(ā, σ_p²), but an actor that sees only
(s, g) cannot remove the second term. For a calibrated prior it is about ½
nat per entry: the training KL of E stayed at 0.48–0.52 from the first
thousand steps, above the 0.3 target, so α grew without bound (7.6e6 at 50k,
1.7e18 at 137k) and the run failed.

**E_relative.** The dual instead targets KL(π‖R) − KL(p‖R). In expectation,

  KL(π‖R) − KL(p‖R) = KL(N(μ_π, σ_p²) ‖ p) + (μ_π − μ_p)(μ_p − ā) / σ_p²,

so E_relative equals A only if the prior's mean is ā. It is not, where data
is censored: in the top-variance decile the prior's median |μ_p| is 6.1
while ã is clipped at 3.8, and A-like actors move these entries inward
(μ_π < μ_p), which makes the cross term negative. The constraint is therefore
looser than A's: α 0.07–0.13 (A: 0.20–0.29), critic gain 0.91 (A: 0.50),
deviation on the 75% most precise entries 0.011 (A: 0.0037). Success is
38.8% at 300k and 23.2% at 450k (A: 67.6%, 78.8%).

## Hypotheses and arms

A's actor objective is E_ε Q(tanh(μ_π + σ_π ε)) − α KL(π ‖ p), with the
dual on α. Its KL splits into a mean part ½(μ_π − μ_p)²/σ_p² and a variance
part that holds σ_π ≈ σ_p. The arms remove one ingredient at a time; all are
deterministic at evaluation. The [launcher](../../scripts/cvae_mechanism.py)
holds the exact overrides.

| Arm | Penalty on the actor | Q evaluated at | α | Question |
|---|---|---|---|---|
| A | full KL(π ‖ p) | sample of π | dual, 0.3 | baseline |
| `craft_mse` | (tanh μ_π − a)² | tanh μ_π | fixed 1 | CRAFT's objective on the CVAE critic: is it the critic? |
| `precision` | ½(μ_π − μ_p)²/σ_p² | tanh μ_π | dual, 0.3 | A without stochasticity |
| `uniform` | (tanh μ_π − tanh μ_p)² | tanh μ_π | dual, 0.04 | same prior, equal weights; budget = A's realized mean deviation (0.039–0.046) |
| `uniform_tight` | as `uniform` | tanh μ_π | dual, 0.01 | uniform, tight on precise entries |
| `precision_sampled` | as `precision` | tanh(μ_π + sg(σ_p) ε) | dual, 0.3 | A's critic smoothing without a learned actor std |
| `uniform_tight_sampled` | as `uniform_tight` | tanh(μ_π + sg(σ_p) ε) | dual, 0.01 | smoothing without precision weights |
| `precision_noise_shuffled` | as `precision` | noise scale of another batch sample | dual, 0.3 | does the smoothing scale need to match the state? |
| `uniform_sampled` | as `uniform` | tanh(μ_π + sg(σ_p) ε) | dual, 0.04 | can smoothing rescue the failing uniform budget? |
| `precision_shuffled` | precision weights of another batch sample | tanh μ_π | dual, 0.3 | ill-posed, see below |

`precision_shuffled` is not interpretable. A batch is in random order, so
each state receives a fresh random weight every step; in expectation that is
the batch-mean precision E[1/σ_p²], dominated by the most precise samples,
which makes 0.3 infeasible. α reached 5.5e16 and the run stopped at 127k
with a nonfinite update, after scoring 0% and 5.2% at 50k and 100k.

## Results

| Arm | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---:|---:|---:|---:|---:|---:|
| A (original) | 12.8 | 23.2 | 39.6 | 66.4 | 60.0 | **67.6** |
| `uniform_tight` | 19.6 | 15.6 | 34.0 | 35.6 | 31.6 | **32.8** |
| `precision_noise_shuffled` | 12.4 | 12.0 | 29.6 | 30.0 | 54.8 | **56.0** |
| `precision_sampled` | 9.6 | 11.6 | 33.2 | 37.2 | 51.6 | **54.8** |
| `precision` | 6.8 | 16.8 | 14.0 | 20.8 | 34.8 | **30.4** |
| `uniform_tight_sampled` | 10.4 | 9.6 | 23.2 | 27.6 | 26.8 | **25.2** |
| `uniform_sampled` | 1.6 | 0.4 | 0.4 | 0.4 | 2.4 | **1.6** |
| `uniform` | 4.4 | 1.2 | 0.0 | 0.8 | 0.4 | **0.0** |
| `craft_mse` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** |
| E_relative | — | — | — | — | 32.8 | 38.8 |
| B, C, D | — | — | — | — | — | 0.0 |

Success (%), mean action, 50 episodes per task. A continues to 78.8% at 450k
(sampled actions: 51.6% at 300k, 56.4% at 450k). The BC prior alone scores
7.6% (mean) and 1.6% (sampled) at 450k, so the actor's gain comes from
guidance, not imitation.

![Success curves](figures/cvae_mechanism_curves.png)

### Where each actor departs from the prior

Entries of 8,192 validation chunks (training goal distribution, 300k
snapshots) are binned by the prior's variance. A's mean squared deviation
from the prior's executed action is about 0.001 in the 50% most precise
entries, 0.01 in the next quartile and 0.09–0.30 in the top quartile.
CRAFT's MSE, `uniform` and B move every bin by similar amounts. The right panel shows why that is harmful: the critic's
action gradient at A's actor is largest in the most precise bin (median
squared gradient 0.024 vs 0.008 in the 75–90% bin; Spearman with σ_p² −0.24
for A, −0.37 for B). In the top decile the gradient vanishes because tanh
saturates, so it is omitted.

![Displacement by prior-variance bin](figures/cvae_mechanism_displacement.png)

Plotting success at 300k against the deviation on the 75% most precise
entries separates the arms into two groups an order of magnitude apart:

![Success against deviation on precise entries](figures/cvae_mechanism_dose.png)

| Arm (251k–300k mean) | α | critic gain over data | action MSE / data var. | Q-to-penalty gradient ratio | deviation, precise 75% | deviation, uncertain 25% |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.25 | 0.50 | 0.31 | 0.43 | 0.0037 | 0.17 |
| `precision_sampled` | 0.15 | 0.63 | 0.34 | 0.53 | 0.0063 | 0.20 |
| `precision_noise_shuffled` | 0.13 | 0.70 | 0.43 | 0.66 | 0.0059 | 0.27 |
| `precision` | 0.17 | 0.74 | 0.42 | 0.59 | 0.0060 | 0.26 |
| `uniform_tight` | 9.9 | 0.33 | 0.20 | 0.31 | 0.0054 | 0.045 |
| `uniform_tight_sampled` | 9.2 | 0.28 | 0.21 | 0.40 | 0.0051 | 0.044 |
| E_relative | 0.10 | 0.91 | 0.55 | 1.09 | 0.011 | 0.35 |
| `uniform` | 1.8 | 1.24 | 0.33 | 1.24 | 0.034 | 0.067 |
| `uniform_sampled` | 1.7 | 1.15 | 0.34 | 1.38 | 0.037 | 0.064 |
| `craft_mse` | 1 (fixed) | 1.71 | 0.51 | 1.50 | 0.072 | 0.13 |
| B | 0.54 | 1.70 | 1.22 | 0.46 | 0.23 | 0.14 |
| C | 0.35 | 2.12 | 1.67 | 1.38 | 0.33 | 0.23 |
| D | 0.17 | 2.63 | 2.04 | 2.90 | 0.35 | 0.47 |

Deviations are the mean (tanh μ_π − tanh μ_p)² over the 75% lowest- and the
25% highest-variance entries of the 300k snapshot. `uniform` stays *closer
to the data on average* than `precision` (action MSE 0.33 vs 0.42) and still fails: what
matters is where the deviation goes, not how much there is.

## Mechanism

**Precision metric.** For a deterministic actor with penalty
α Σ_i (μ_i − μ_p,i)² / (2σ_i²), the per-state optimum satisfies, to first
order and ignoring that one network serves all states,

  μ_i − μ_p,i = (σ_i² / α) ∂Q/∂μ_i,

a critic step preconditioned by the prior covariance. With a uniform penalty
the step is (1/α′) ∂Q/∂μ_i. Because |∂Q/∂μ| is largest where σ_p is small,
the uniform step concentrates on precise entries and the precision step on
uncertain ones (the top decile is mostly saturated ±1 translation and yaw
commands with |μ_p| ≈ 6, where A mainly de-saturates: 54% of its actions
there stay saturated versus 83% for the prior; the gripper never falls in
it). Measured at 300k, A's squared shift correlates with
(σ_p² ∂Q/∂μ)² (Spearman 0.38) but not with (∂Q/∂μ)² (−0.15). A uniform
penalty can still keep precise entries small, but only by making α large
(9.9 in `uniform_tight`), which also suppresses the shift in uncertain
entries (0.04–0.06 vs 0.09–0.30 for A).

**Prior-scaled smoothing.** Scoring Q at μ + σ ε optimizes the Gaussian
smoothing of the critic. To second order,

  E_ε Q(tanh(μ + σ ε)) ≈ Q(tanh μ) + ½ Σ_i σ_i² ∂²Q/∂μ_i²,

which penalizes narrow maxima in proportion to the prior's spread: in
uncertain entries the actor must choose actions whose neighbourhood scores
well. A's KL variance term holds σ_π at 0.92–0.97 σ_p, so A performs this
smoothing implicitly; `precision_sampled` reproduces it with a fixed,
detached σ_p.

**Why the two need each other.** Smoothing only changes the solution along
directions the penalty leaves free. Under the tight uniform penalty α is
about 9 and the uncertain entries move by 0.045, so smoothing has little to
act on; the smoothed actor is not better and is 5–10 points lower at every
checkpoint from 150k (23–28% vs 32–36%), which this design does not
explain. Under the precision
penalty the uncertain entries move by 0.20–0.27; without smoothing the actor
picks narrow critic optima there (critic gain 0.74, 30.4%), with smoothing it
picks robust ones (0.63–0.70, 55–56%). Matching the noise scale to the state
is not required: shuffled scales put large noise on some precise entries too,
whose actions the penalty pins regardless.

## Conclusions

Established by intervention (one seed):

- The CVAE critic does not explain the gap: CRAFT's objective on it scores 0%.
- Stochastic execution does not explain it: A's mean action is better than its samples.
- A loose constraint on precise entries is sufficient for failure: B–D, `uniform` and `craft_mse` all score 0% with critic gains 1.2–2.6.
- With deterministic guidance, precision weighting and a tight uniform constraint perform alike (30% vs 33%).
- Scoring the critic at noise of the prior's scale adds about 25 points to a precision-constrained deterministic actor (55–56% vs 30% at 300k; 52–55% vs 35% at 250k), with or without matching the noise to the state, and no gain to a tightly uniform-constrained one (25% vs 33% at 300k, lower at every checkpoint from 150k).
- Smoothing does not rescue a loose constraint: `uniform_sampled` scores 1.6%.

Supported but not established:

- That the freedom on uncertain entries is what smoothing needs. Tempered
  precision weights at β = 0.75 cut that freedom by two thirds and lose
  nothing; see [variance tempering](cvae_tempering.md).
- That precise-entry deviation is the causal variable rather than a correlate of a looser trust region: the arms change it together with α and the overall budget.
- The remaining 13-point gap between `precision_sampled` and A at 300k: it is about three standard errors of the difference from episode sampling, but training seeds of `precision_sampled` alone differ by 8 points (54.8% and 46.8%, [variance tempering](cvae_tempering.md)), and A also learns its std and pays the KL variance term.

Not tested here: other tasks, other seeds, the latent actor, and whether the
same picture explains CRAFT's latent-versus-action gap (the latent actor's
decoder was excluded by request).

## Limitations

- One training seed, one task, 300k updates for the new arms (A also at 450k).
- Training-seed variability is not covered by the reported standard errors. An earlier run on another branch (`runs/cvae_variance`, eval mean, 10 episodes per task) points the same way: an actor with std tied to the prior scored 8–18% with Q at the mean and 18–42% with sampled Q over 50k–300k.
- The uniform budgets were set from A's realized deviation, not searched.
- Earlier deterministic CRAFT actors on a frozen CRAFT critic (`runs/prior_bc`, branch `prior_exp`, seed 42) scored 0% with BC to the data, to the prior mean, and to the prior mean with precision weights (weight 0.009, about 14× weaker than A's α/(2σ_p²) at the median entry, though in a different action parameterization). This agrees with a too-loose constraint but used a different critic.
- `precision_shuffled` was ill-posed and is excluded.

## Reproduce

```bash
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda MUJOCO_GL=egl
export WANDB_MODE=offline XLA_PYTHON_CLIENT_PREALLOCATE=false
# One arm (names in scripts/cvae_mechanism.py ARMS); 300k updates of the 1M schedule.
.venv/bin/python scripts/cvae_mechanism.py precision_sampled
# A-E are scripts/cube_double_ablation.py (docs/cvae_action_tuning.md).

# Evaluation: 50 episodes per task, seed 12345, mean action, fresh output directory.
RUN=runs/cvae_mechanism/precision_sampled-<timestamp>
JAX_PLATFORMS=cpu .venv/bin/python scripts/evaluate.py --config $RUN/config.yaml \
  --restore $RUN/snapshot-300000.msgpack --evaluation-seed 12345 \
  --output-dir runs/cvae_mechanism/eval/precision_sampled-300k \
  evaluation.episodes=50 evaluation.policy=actor evaluation.latent=mean logging.backend=console \
  | grep '^step=' > runs/cvae_mechanism/eval/precision_sampled-300k.log

# Tables and figures (read-only on runs).
JAX_PLATFORMS=cpu .venv/bin/python scripts/cvae_mechanism_analysis.py evaluations \
  runs/cvae_mechanism/eval --output runs/cvae_mechanism/results/evaluations.json
.venv/bin/python scripts/cvae_mechanism_analysis.py displacement \
  A=<A run>/snapshot-300000.msgpack precision=<run>/snapshot-300000.msgpack ... \
  --output runs/cvae_mechanism/results/displacement_300k.json
uv run --no-project --with matplotlib python scripts/plot_cvae_mechanism.py \
  runs/cvae_mechanism/results docs/ablation/figures
```

Evaluation names follow `<arm>-<k>k` for the new arms, `A<k>k-actor-mean`,
`B300k-actor-mean` (also C, D) and `Erel<k>k-actor-mean` for the earlier runs;
the plotting script reads these keys.
