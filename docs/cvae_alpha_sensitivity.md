# CVAE latent-actor regularization sensitivity

This document evaluates how sensitive the latent-space [CVAE actor](method.md#cvae-baseline)
is to its KL regularization weight $\alpha$ under both fixed multipliers and
adaptive dual descent (`target_kl`). Across five valid-ceiling OGBench
manipulation tasks (`α ∈ [0.016, 10.0]`), fixed-$\alpha$ latent policies trace
complete inverted-U curves whose right-hand collapse threshold shifts by more
than 10× across tasks (`α ≈ 0.5–1.0` on `puzzle-4x4` vs. `α ≈ 3.0–10.0` on
`cube-single`). In every task, right-hand collapse aligns with the weighted
actor gradient ratio $\|g_Q\| / (\alpha \|g_{\mathrm{KL}}\|)$ falling near or
below `1.0`.

Unlike action-space CRL+AC baselines—which frequently collapse to single-digit
success at loose regularization—latent CVAE policies retain substantial success
even at very small fixed $\alpha$ (`22.8–76.0%` at `0.3× α*`). Three-seed runs
(`seed = 0, 1, 2`) on three core environments confirm that the equilibrium
$\alpha^*$ shift across tasks is structural (`7.6–10.7×` between
`puzzle-4x4-play` and `cube-single-noisy`) rather than single-seed noise,
making a single cross-task fixed $\alpha$ difficult to transfer without either
collapsing `puzzle-4x4` or slowing early learning on `cube-single-noisy`.

## Methodological scope and caveats

External reference scores for action-space CRL+AC (Appendix F.3, Fig. 14 of
[Three Steps at a Time](https://arxiv.org/abs/2608.30640), digitized from
`arXiv:2608.30640v1` into [crl_ac_alpha_fig14.csv](data/crl_ac_alpha_fig14.csv))
are included strictly as qualitative context for cross-task failure modes and
shared fixed-$\alpha$ grids. We do **not** treat a 10× sweep over `target_kl`
as directly comparable in sensitivity width to a 10× sweep over linear $\alpha$
in CRL+AC for three reasons:

1. **Nonlinear dual reparameterization.** `target_kl` specifies a primal KL
   constraint whose induced dual multiplier $\alpha(\text{target\_kl})$ is
   nonlinear and task-dependent. Over three seeds, a 10× change in `target_kl`
   maps to an `8.7×` change in converged $\alpha^*$ on `puzzle-4x4-play`,
   `6.3×` on `scene-play`, and `6.2×` on `cube-single-noisy`.
2. **Per-task `target_kl` centering.** The adaptive sweeps below center each
   task on its default `target_kl` (`0.25` for `puzzle-4x4`, `0.15` for
   `scene-play` and `cube-single-play`, `0.10` for `cube-single-noisy`),
   whereas CRL+AC `{1, 3, 10}` and CVAE Fixed `{0.3, 1.0, 3.0}` evaluate a
   single cross-task shared grid of linear multipliers.
3. **Training and evaluation protocol differences.** CRL+AC Fig. 14 uses 1M
   updates across 3 seeds (`H = 3, 5`). Our CVAE runs use 300k joint updates,
   `H = 5` open-loop execution, and paired 50-episode evaluations per goal
   (250 episodes per seed).

## Unified benchmark protocol and grouping rules

All six environments use a clean, augmentation-free 300k joint-training setup
([configs/experiment/](../configs/experiment/)): `chunk_length = 5`,
`execution_length = 5`, `latent_dim = 8`, `action_encoder = 128×4`
(`exchange_every = 2`), `decoder = 128×2`, `state_encoder = 256×3`,
`goal_encoder = 256×4`, `head = 128×1`, `embedding_dim = 128`,
`policy = 256×3`, `similarity = cosine` (`max_scale = 30`),
`contrastive_loss = binary_nce`, `batch_size = 1024`, `mixed_precision = true`,
`actor_init = prior`, `initial_alpha = 1.0`, learning rate `3e-4`, and all
goal-side augmentations disabled (`goal_noise`, `goal_consistency`,
`far_fraction`, and `actor_near_fraction` off).

Only three structured hyperparameters vary by task family, together with each
environment's baseline `target_kl` center:

- **`kl_weight` by data regime:** `0.01` for Play datasets, `0.1` for Noisy
  datasets. On `cube-single-noisy`, `kl_weight = 0.1` matched `0.3` on actor
  success (`90.8%` vs. `91.6%` `sample/1`, `p = 0.88`; `100.0%` vs. `98.4%`
  `mean/1`, `p = 0.13`) while preserving `45%` vs. `17%` active latent
  dimensions and raising prior `mean/1` by `+21.2 pp` (`p = 8.4e-9`).
- **Discount $\gamma$ and representation `weight_decay` by horizon:** `γ = 0.98`,
  `wd = 0.3` for `puzzle-4x4`; `γ = 0.95`, `wd = 0.01` for `scene-play`,
  `cube-single`, and `puzzle-3x3-noisy`.
- **Baseline `target_kl` center (`1×tk`):** inherited per task (`0.25`, `0.15`,
  or `0.10`), listed below.

| Environment | Regime | `kl_weight` | $\gamma$ | `wd` | Center `target_kl` | Pass-1 eq. $\alpha^*$ | Note |
|---|---|---:|---:|---:|---:|---:|---|
| [`puzzle-4x4-play`](../configs/experiment/puzzle_4x4_play.yaml) | Play | 0.01 | 0.98 | 0.30 | 0.25 | 0.0535 | Core 3-seed task |
| [`puzzle-4x4-noisy`](../configs/experiment/puzzle_4x4_noisy.yaml) | Noisy | 0.10 | 0.98 | 0.30 | 0.25 | 0.0922 | Valid 5-task set |
| [`scene-play`](../configs/experiment/scene_play.yaml) | Play | 0.01 | 0.95 | 0.01 | 0.15 | 0.1442 | Core 3-seed task |
| [`cube-single-play`](../configs/experiment/cube_single_play.yaml) | Play | 0.01 | 0.95 | 0.01 | 0.15 | 0.3172 | Valid 5-task set |
| [`cube-single-noisy`](../configs/experiment/cube_single_noisy.yaml) | Noisy | 0.10 | 0.95 | 0.01 | 0.10 | 0.5622 | Core 3-seed task |
| [`puzzle-3x3-noisy`](../configs/experiment/puzzle_3x3_noisy.yaml) | Noisy | 0.10 | 0.95 | 0.01 | 0.15* | 0.6146 | Excluded from 5-task means† |

*\*`puzzle_3x3_noisy.yaml` ships with `target_kl = 0.50`; because `prior/kl_val`
is `0.49`, the centered sweep overrides `agent.target_kl=0.15`.*
*†Under unified `binary_nce`, `puzzle-3x3-noisy` has a low critic ceiling
(`auc_100 = 0.746`, peak `19.2%` `sample/1` / `20.0%` `mean/1`, with Tasks 2–5
near 0% even at 500k steps). Five-task aggregates therefore cover the first five
environments.*

Each run trains six actor heads simultaneously on one shared critic, encoder,
decoder, and BC prior (`stop_gradient` isolated from representation and prior).
All 102 trained heads across the three experiment waves—per-task centered sweeps
("Pass 2", 6 tasks × 6 heads, `seed = 0`), high-$\alpha$ / shared-grid probes
("Phase 3A", 5 tasks × 6 heads, `seed = 0`), and 3-seed confirmations
("Phase 3B", 3 tasks × 2 additional seeds × 6 heads)—completed with zero
rejected nonfinite steps (`rejected_steps = 0`). Endpoints at 300k are evaluated
with 50 paired episodes per goal (250 episodes/seed) and intermediate snapshots
(50k–250k) with 10 paired episodes per goal; within-critic p-values use exact
McNemar tests on identical episode seeds.

## Full inverted-U curves and gradient-ratio threshold

Combining the per-task centered sweep (`{0.3×, 1×, 3×} α*`) and the high-$\alpha$
probe (`{0.3, [0.5], 1.0, 3.0, [10.0]}`) reveals the complete left-to-right
inverted-U on all five valid environments at `seed = 0`.

![CVAE full left-to-right inverted-U vs. absolute alpha](figures/cvae_absolute_alpha_curves.png)

### Fixed-$\alpha$ endpoints and gradient diagnostics (`seed = 0`, 300k)

Values are `sample/1` / `mean/1` success percentages over 250 paired episodes
(`mean/8` shown in parentheses for `puzzle-4x4`); `q/(α·BC)` and `cos` are
tail-20% (240k–300k) training medians from the Phase 3A shared-critic runs
(Pass 2 entries marked `P2`).

| Task (BC prior `s1 / m1`) | Loose (`0.3× α*`, P2) | Mid-low (`1× α*`, P2) | `α = 0.3` | `α = 1.0` | `α = 3.0` | `α = 10.0` | Collapse onset (`q/(α·BC)`, `cos`) |
|---|---|---|---|---|---|---|---|
| `puzzle-4x4-play` (`1.6 / 0.0`) | `0.016`: 57.6 / 45.6 (54.4) | `0.054`: 70.0 / 64.0 (64.4) | **77.6 / 74.8** (85.2) | 14.4 / 22.4 (84.0) | 0.8 / 0.0 (51.6) | —* | `α = 0.5→1.0` (`1.35→0.74`, `-0.09→+0.03`) |
| `puzzle-4x4-noisy` (`0.4 / 0.8`) | `0.028`: 40.0 / 29.6 (39.6) | `0.092`: **51.6** / 33.2 (56.4) | 40.4 / **55.2** (78.0) | 1.6 / 10.0 (60.0) | 0.0 / 0.8 (45.6) | 0.0 / 0.4 (44.0) | `α = 1.0→3.0` (`1.27→0.43`, `-0.16→-0.03`) |
| `scene-play` (`9.6 / 12.8`) | `0.043`: 22.8 / 21.2 | `0.144`: **45.2** / 40.8 | 44.4 / 41.2 | 42.8 / **42.4** | 23.2 / 33.2 | 11.6 / 20.4 | `α = 3.0` (`0.32`, `-0.05`) |
| `cube-single-play` (`10.4 / 16.4`) | `0.095`: 76.0 / 74.0 | `0.317`: **95.2** / 87.2 | 83.2 / 71.6 | 94.4 / **95.2** | 68.0 / 90.0 | 16.8 / 34.4 | `α = 3.0→10.0` (`0.62→0.18`, `-0.21→-0.05`) |
| `cube-single-noisy` (`12.8 / 30.4`) | `0.169`: 60.8 / 75.6 | `0.562`: **88.4 / 99.6** | 87.2 / 92.4 | 80.0 / **99.6** | 42.4 / 94.4 | 20.8 / 48.4 | `α = 3.0→10.0` (`0.83→0.24`, `-0.27→0.00`) |

*\*On `puzzle-4x4-play`, `α = 0.5` was probed instead of `10.0` (since `α = 3.0`
already reached `0.8% / 0.0%`), giving `51.6% / 58.8%` (`mean/8 83.6%`,
`p = 1.2e-9` vs. `α = 0.3`). On `puzzle-3x3-noisy` (P2), fixed `{0.184, 0.615,
1.844}` scored `15.6 / 19.2 / 14.4%` (`sample/1`) and `10.0 / 18.0 / 17.6%`
(`mean/1`).*

Four consistent patterns emerge across the absolute-$\alpha$ curves:

1. **Unified gradient-ratio threshold for right-hand collapse.** Although the
   absolute $\alpha$ that collapses single-sample performance spans more than an
   order of magnitude (`0.5–1.0` on `puzzle-4x4`, `3.0` on `scene-play`,
   `3.0–10.0` on `cube-single`), every cliff coincides with the weighted
   gradient ratio $\|g_Q\| / (\alpha \|g_{\mathrm{KL}}\|)$ dropping near or
   below `~1.0` while $\cos(g_Q, g_{\mathrm{KL}})$ relaxes from strong
   opposition (`-0.35` to `-0.71`) toward `0` and validation score gain approaches
   zero—i.e., the actor collapses back onto the BC prior.
2. **Qualitative loose-end robustness (no single-digit OOD collapse).** At the
   loosest fixed points (`0.3× α*`, down to `α = 0.016–0.169`), latent policies
   still score `40.0–76.0%` on four tasks and `22.8%` on `scene-play` (above the
   `14.4%` prior). By contrast, action-space CRL+AC at `α = 1` (`H = 5`) drops
   to `3.1%` on `cube-single-play`, `6.8%` on `puzzle-4x4-play`, and `18.0%` on
   `scene-play` ([crl_ac_alpha_fig14.csv](data/crl_ac_alpha_fig14.csv)). The
   decoder manifold prevents catastrophic single-digit OOD collapse on the left
   end; sensitivity in fixed-$\alpha$ latent CVAE is instead dominated by
   right-hand over-regularization when a shared $\alpha$ is too large for
   low-$\alpha^*$ tasks.
3. **Play vs. Noisy asymmetry and `mean/8` masking.** On Noisy datasets,
   tighter regularization pulls `std_ratio` back toward `0.95–0.99` (inheriting
   the wider noisy prior), depressing stochastic `sample/1` while deterministic
   `mean/1` remains near ceiling (`cube-single-noisy` `99.6%` at `α = 1.0`,
   `94.4%` at `α = 3.0`; `puzzle-4x4-noisy` climbs to `55.2%` at `α = 0.3`). On
   Play datasets (clean priors), tightening to moderate $\alpha$ raises `mean/1`
   without hurting `sample/1`. On both `puzzle-4x4` tasks, best-of-8 critic
   reranking (`mean/8`) masks severe single-sample collapse (`84.0% → 51.6%` on
   Play and `60.0% → 45.6%` on Noisy at `α = 1.0 → 3.0`, where `sample/1` is
   `0–14%`).
4. **Adaptive KL-floor failure mode (`0.1× target_kl`).** When `target_kl` is
   set below a task's irreducible KL floor, dual descent drives $\alpha$ without
   bound. This occurred on `puzzle-4x4-play` at `target_kl = 0.025` (below its
   `~0.030` floor), pushing $\alpha$ to `1.53 × 10¹⁷` and collapsing success to
   `0.0%`. On the other four tasks, the KL floor was much lower (`0.0028–0.0063`),
   so `0.1× target_kl` converged finitely (`α = 0.48–3.78`) while still
   over-regularizing `sample/1` (`6.0%` on `puzzle-4x4-noisy`, `43.2%` on
   `cube-single-play`, `34.4%` on `cube-single-noisy`). A practical safe range
   across all five tasks is `target_kl ∈ [0.05, 0.15]` paired with an explicit
   `max_alpha` cap.

### Full `0 → 300k` learning trajectories (`seed = 0`, 5 valid tasks)

The two matched trajectory figures separate cross-task shared-grid behavior
(Figure 1) from per-task local perturbation around each metric's interior peak
(Figure 2). Note that Figure 1 pairs a **shared** fixed grid `{0.3, 1.0, 3.0}`
against **per-task centered** adaptive targets `{3×, 1×, 0.3×} target_kl`; its
300k spread badges summarize each trajectory family rather than comparing
equivalent linear-multiplier widths.

![Cross-task shared fixed grid vs. per-task adaptive learning curves](figures/cvae_fig14_shared_fixed_3alpha.png)

![Per-task best-centered local sensitivity learning curves](figures/cvae_fig14_best_centered_3alpha.png)

At the loose end of the centered sweep (`adapt_3x` vs. matched `fixed_0p3x`),
adaptive dual descent outperformed fixed $\alpha$ on **6/6 tasks** in both
`sample/1` (`+1.2` to `+14.0 pp`) and `mean/1` (`+0.4` to `+14.8 pp`). Because
fixed heads start at `α = 0.016–0.184` from step 0, their early 1k–10k KL
spikes to `0.75–4.24`, whereas `adapt_3x` starts at `initial_alpha = 1.0` and
shields the actor while the critic warms up. At the centered `1×` point, single-seed
differences between adaptive and oracle-matched fixed $\alpha$ were mixed and
comparable to cross-run `bf16` variance (`±6–12 pp` between independent `seed = 0`
Pass 1 and Pass 2 runs), motivating the multi-seed check below.

## Three-seed confirmation (`seed = 0, 1, 2`)

To test whether the cross-task $\alpha^*$ scale shift and single-setting
transfer behavior hold across seeds, we ran `seed = 1, 2` on three
representative environments (`puzzle-4x4-play`, `scene-play`,
`cube-single-noisy`), updating all six heads (`adapt_{3x,1x,0p3x}` and
`fixed_{0p3,1p0,3p0}`) on one shared critic per seed (750 episodes/task per
head across 3 seeds).

### Structural cross-task scale shift in converged $\alpha^*$

Tail-20% median $\alpha^*$ values across `seed = 0 / 1 / 2` (`Mean ± SD`):

| Environment (center `tk`) | `adapt_3x` (`3×tk`) | `adapt_1x` (`1×tk`) | `adapt_0p3x` (`0.3×tk`) |
|---|---|---|---|
| `puzzle-4x4-play` (`0.25`) | `0.0173 / 0.0204 / 0.0216` (**0.0198 ± 0.0022**) | `0.0547 / 0.0570 / 0.0613` (**0.0577 ± 0.0034**) | `0.1939 / 0.1466 / 0.1739` (**0.1715 ± 0.0237**) |
| `scene-play` (`0.15`) | `0.0528 / 0.0533 / 0.0559` (**0.0540 ± 0.0017**) | `0.1495 / 0.1444 / 0.1455` (**0.1464 ± 0.0027**) | `0.3396 / 0.3375 / 0.3443` (**0.3405 ± 0.0035**) |
| `cube-single-noisy` (`0.10`) | `0.2018 / 0.2127 / 0.2192` (**0.2112 ± 0.0088**) | `0.5628 / 0.5712 / 0.5606` (**0.5649 ± 0.0056**) | `1.2807 / 1.3144 / 1.3184` (**1.3045 ± 0.0207**) |

Within-task variability is small (`1.0–4.2%` CV on `scene-play` and
`cube-single-noisy`; `5.9–13.8%` on `puzzle-4x4-play`), whereas
`cube-single-noisy` and `puzzle-4x4-play` differ by **7.6–10.7×** at every
tier. This confirms that the cross-task $\alpha^*$ offset reflects underlying
gradient geometry (on `puzzle-4x4-play`, unweighted $\|g_{\mathrm{KL}}\|$ is
`~5.3×` larger than $\|g_Q\|$ with near-orthogonal gradients `cos ≈ -0.26`; on
`cube-single-noisy`, $\|g_Q\|$ and $\|g_{\mathrm{KL}}\|$ are comparable and
strongly opposing `cos ≈ -0.69`), not random seed noise.

### Per-head three-seed success (300k, 50 paired episodes/goal/seed)

Values are 3-seed `Mean ± SD` percentages (`sample/1` per-seed `s0, s1, s2` in parentheses):

| Head | `puzzle-4x4-play` (`s1` / `m1`) | `scene-play` (`s1` / `m1`) | `cube-single-noisy` (`s1` / `m1`) |
|---|---|---|---|
| `adapt_3x` | 59.6 ± 24.8 / 48.0 ± 25.6 *(70.4, 31.2, 77.2)* | 28.7 ± 0.8 / 25.2 ± 1.2 *(28.4, 29.6, 28.0)* | 69.3 ± 2.9 / 82.9 ± 1.8 *(71.6, 70.4, 66.0)* |
| `adapt_1x` | 73.5 ± 17.8 / 61.6 ± 18.1 *(86.8, 80.4, 53.2)* | 37.6 ± 5.5 / 35.1 ± 5.9 *(31.2, 40.8, 40.8)* | **88.1 ± 2.7 / 99.2 ± 1.4** *(91.2, 86.8, 86.4)* |
| `adapt_0p3x` | **89.7 ± 3.3 / 84.3 ± 6.6** *(86.0, 92.0, 91.2)* | **44.7 ± 2.3** / 41.9 ± 1.2 *(45.6, 46.4, 42.0)* | 71.6 ± 3.2 / **99.1 ± 0.9** *(70.4, 69.2, 75.2)* |
| `fixed_0p3` | 68.9 ± 7.8 / 60.8 ± 12.3 *(77.6, 62.4, 66.8)* | **45.1 ± 2.7** / 41.3 ± 1.8 *(44.4, 42.8, 48.0)* | 81.7 ± 5.1 / 92.0 ± 2.2 *(87.2, 80.8, 77.2)* |
| `fixed_1p0` | 16.9 ± 2.2 / 22.3 ± 0.6 *(14.4, 18.0, 18.4)* | 42.9 ± 1.8 / **43.3 ± 1.0** *(42.8, 44.8, 41.2)* | 76.8 ± 4.9 / **99.1 ± 0.9** *(80.0, 71.2, 79.2)* |
| `fixed_3p0` | 1.2 ± 0.7 / 0.7 ± 0.6 *(0.8, 2.0, 0.8)* | 22.0 ± 2.8 / 33.9 ± 5.0 *(23.2, 24.0, 18.8)* | 41.5 ± 1.6 / 88.5 ± 6.0 *(42.4, 42.4, 39.6)* |

*(On `puzzle-4x4-play`, `mean/8` 3-seed means are `adapt`: `53.9 ± 22.6 /
70.7 ± 7.9 / 92.1 ± 4.3%`; `fixed`: `83.9 ± 3.0 / 81.3 ± 4.3 / 64.8 ± 11.6%`.)*

Key paired findings across seeds (`s1`, `s2` within-critic McNemar tests):

- **`puzzle-4x4-play`:** `fixed_1p0` collapses on all three seeds (`-44.4 /
  -48.4 pp` vs. `fixed_0p3`, `p ≤ 1.9e-23`), and `fixed_3p0` drops to `~1%`.
  Tightening adaptive control to `adapt_0p3x` (`tk = 0.075`) both removes the
  high seed variance of looser adaptive heads (`SD = 3.3 pp` vs. `17.8–24.8 pp`)
  and beats the best fixed head `fixed_0p3` by `+29.6 / +24.4 pp` (`p ≤ 1.6e-11`).
- **`scene-play`:** `adapt_0p3x` (converged `α* = 0.341`) closely matches
  `fixed_0p3` (`α = 0.300`) in both `sample/1` and `mean/1`; `fixed_3p0` halves
  `sample/1` across all seeds (`-20.8 / -22.4 pp` vs. `fixed_1p0`, `p ≤ 3.1e-8`).
- **`cube-single-noisy`:** `fixed_0p3` hits an early `1k` KL spike
  (`0.42–0.48` vs. `0.10–0.11` for `adapt_1x`) on all three seeds, stalling at
  `20–36%` at 50k (`48–64 pp` behind `adapt_1x`'s `78–84%`) and trailing
  `adapt_1x` at 300k (`81.7% / 92.0%` vs. `88.1% / 99.2%`). `fixed_3p0` drops
  `sample/1` by `-28.8 / -39.6 pp` (`p ≤ 1.1e-10`).

### Single-setting cross-task transfer

Cross-task mean and worst-task floor for each single fixed $\alpha$ choice
transferred across tasks and for each per-task-centered adaptive tier:

| Mode | Setting | Core 3 mean (3 seeds) | Core 3 worst task | Valid 5 mean (`seed = 0`) | Valid 5 worst task |
|---|---|---:|---:|---:|---:|
| `sample/1` | `Fixed α = 0.3` | 65.2% | 45.1% | 66.6% | 40.4% |
| `sample/1` | `Fixed α = 1.0` | 45.6% | 16.9% | 46.6% | 1.6% |
| `sample/1` | `Fixed α = 3.0` | 21.6% | 1.2% | 26.9% | 0.0% |
| `sample/1` | `Adapt 3×tk` *(per-task center)* | 52.5% | 28.7% | 61.4% | 28.4% |
| `sample/1` | `Adapt 1×tk` *(per-task center)* | 66.4% | 37.6% | **69.3%** | 31.2% |
| `sample/1` | `Adapt 0.3×tk` *(per-task center)* | **68.7%** | **44.7%** | 66.6% | **44.4%** |
| `mean/1` | `Fixed α = 0.3` | 64.7% | 41.3% | 67.0% | 41.2% |
| `mean/1` | `Fixed α = 1.0` | 54.9% | 22.3% | 53.9% | 10.0% |
| `mean/1` | `Fixed α = 3.0` | 41.0% | 0.7% | 43.7% | 0.0% |
| `mean/1` | `Adapt 3×tk` *(per-task center)* | 52.0% | 25.2% | 57.4% | 26.4% |
| `mean/1` | `Adapt 1×tk` *(per-task center)* | 65.3% | 35.1% | 66.4% | 28.4% |
| `mean/1` | `Adapt 0.3×tk` *(per-task center)* | **75.1%** | **41.9%** | **73.8%** | **40.8%** |

Two caveats are essential when reading this table and the figures below. First,
`Fixed α = 0.3` lands inside the narrow cross-task overlap band `[0.25, 0.50]`
and remains viable across all five tasks, though it trails `adapt_0p3x` by
`-20.8 pp` on `puzzle-4x4-play` and slows 50k convergence on
`cube-single-noisy`; stepping up to `α = 1.0` immediately collapses both
`puzzle-4x4` tasks. Second, under deterministic `mean/1` on `scene-play` and
`cube-single-noisy`, the fixed `{0.3, 1.0, 3.0}` curves are themselves flat
(`9.5 pp` and `10.5 pp` 3-seed mean-curve ranges, flatter than adaptive's
`16.7 pp` and `16.3 pp` because `adapt_3x` is too loose). Adaptive control's
3-seed advantage is therefore not uniform on `mean/1` spread across all nine
`(task, seed)` pairs; it comes from avoiding the `puzzle-4x4-play` collapse
(`60.1 pp` fixed drop) and raising single-setting cross-task transfer (`75.1%`
vs. `64.7%` best fixed `mean/1`). Note also that the adaptive rows above still
reflect distinct per-task `target_kl` centers (`0.25 / 0.15 / 0.10`), so at
`0.3×tk` the actual targets are `0.075 / 0.045 / 0.03`.

![3-seed sensitivity curves and spread summary across Core 3 tasks](figures/cvae_multiseed_3tasks_sensitivity.png)

*Caption note: In the figure above, CRL+AC `{1, 3, 10}` and CVAE Fixed
`{0.3, 1, 3}` sweep a shared linear multiplier $\alpha$, whereas CVAE Adapt
`{3×, 1×, 0.3×tk}` sweeps per-task centered `target_kl` values. The bottom bars
report each sweep's observed spread and should not be read as an equivalent
linear-multiplier width comparison between `target_kl` and CRL+AC $\alpha$.*

![3-seed evaluation learning curves from 0 to 300k steps](figures/cvae_multiseed_3tasks_eval_curves.png)

## Mechanism attribution and practical guidance

Together, the five-task absolute-$\alpha$ curves and three-seed runs separate
two mechanisms:

1. **Decoder-manifold constraint (latent space).** Guards the loose-regularization
   side: even under fixed low $\alpha$, latent policies avoid the single-digit
   OOD collapse observed in action-space CRL+AC at `α = 1`.
2. **Closed-form Gaussian KL with dual descent (`target_kl`).** Automatically
   absorbs the `~8–11×` structural cross-task shift in equilibrium $\alpha^*$
   and supplies an early-training high-$\alpha$ shield (`initial_alpha = 1.0`)
   against cold-critic KL spikes on loose settings (`6/6` tasks at `0.3× α*`,
   and `3/3` seeds at 50k on `cube-single-noisy` vs. fixed `α = 0.3`).

For practical tuning across manipulation tasks without per-task $\alpha$ search,
`target_kl ∈ [0.05, 0.15]` with an explicit `max_alpha` cap avoids both loose-end
variance and KL-floor divergence.

## Data, W&B logs, and scripts

- **W&B evidence (`LACRL/craft`, group `cvae-latent-alpha-20261224`):**
  [Summary run (figures, 102-head endpoint table, 3-seed summary, and 17-run config index)](https://forge.coreweave.com/wandb/LACRL/craft/runs/cvae-latent-alpha-20261224-summary).
  Each of the 17 multi-head runs (`6` Pass 2 + `5` Phase 3A + `6` Phase 3B) logs
  its full resolved configuration (`heads_summary`, `kl_weight`, `discount`,
  `weight_decay`, `target_kl`, and `agent.extra_actors`), attaches a sanitized
  `resolved_config.yaml`, and merges 50k–300k paired CPU evaluations under
  `paired_eval/*` alongside 300k training/validation diagnostics.
- Digitized CRL+AC Fig. 14 baseline table:
  [docs/data/crl_ac_alpha_fig14.csv](data/crl_ac_alpha_fig14.csv), generated
  from `arXiv:2608.30640v1` via [scripts/read_crl_ac_alpha.py](../scripts/read_crl_ac_alpha.py).
- Paired multi-head checkpoint evaluator (auto-detects `execution_length` and
  supports single- or dual-space CVAE checkpoints):
  [scripts/eval_cvae_dual_paired.py](../scripts/eval_cvae_dual_paired.py).
- Figure reproduction scripts (defaulting to `<repo>/runs`,
  `docs/data/crl_ac_alpha_fig14.csv`, and `docs/figures`):
  [scripts/plot_cvae_vs_crl_ac_fig14.py](../scripts/plot_cvae_vs_crl_ac_fig14.py),
  [scripts/plot_cvae_two_paired_fig14.py](../scripts/plot_cvae_two_paired_fig14.py),
  and [scripts/plot_cvae_multiseed.py](../scripts/plot_cvae_multiseed.py).

```bash
# Reproduce a multi-head run from any downloaded resolved_config.yaml (e.g. from W&B):
python scripts/train.py --config resolved_config.yaml

# Paired independent evaluation of a multi-head checkpoint (50 ep/goal):
python scripts/eval_cvae_dual_paired.py \
  --checkpoint "$RUN/checkpoints/step-00300000.msgpack" \
  --output-dir runs/eval_paired/puzzle_4x4_play --episodes 50 --mean8-all

# Regenerate the five figures in docs/figures/:
python scripts/plot_cvae_vs_crl_ac_fig14.py --runs-dir runs --out-dir docs/figures --plots absolute
python scripts/plot_cvae_two_paired_fig14.py --runs-dir runs --out-dir docs/figures
python scripts/plot_cvae_multiseed.py --runs-dir runs --out-dir docs/figures
```

## Ongoing work and branch notes

- **In-progress dual-space comparison (do not modify running code mid-campaign):**
  A controlled shared-critic comparison between latent and direct-action CVAE
  actors over matched fixed-$\alpha$ grids (with `max_alpha` cap and round-trip
  exploitation diagnostics implemented on `alpha_experiment`) is currently running
  Stage 1. Core code under `src/` and the six unified configs under
  `configs/experiment/` remain frozen until that campaign completes; results
  will be added in a separate report once verified.
- **Branch config layout before merging to `cvae`:** On `alpha_experiment`,
  `configs/experiment/` intentionally keeps only the six clean unified benchmark
  YAMLs plus `smoke.yaml` (so the 12 historical config links for other
  manipulation tasks in [manipulation_analysis.md](manipulation_analysis.md) and
  the locomotion rows in [README.md](../README.md) refer to configs on
  `origin/cvae`). Before merging `alpha_experiment` back into `cvae`, restore
  the upstream `configs/experiment/*.yaml` files and move or separate the
  unified benchmark YAMLs if needed.
