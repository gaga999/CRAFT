# CVAE Regularization Sensitivity and Latent vs. Direct-Action Comparison

**Core takeaway:** Latent CVAE policies are substantially more robust to regularization choices across tasks, while carefully tuned direct-action policies can achieve competitive or even higher peak performance. Across two controlled multi-head studies (300k joint updates, no early stopping, no goal augmentations, 50 paired episodes/goal at 300k), this robustness-vs.-peak tradeoff breaks down into two findings:

1. **Why adaptive `target_kl` matters inside latent space (Part 1):** Fixed-$\alpha$ latent policies avoid severe loose-end collapse on most tasks, but their right-hand over-regularization cliff shifts by >10× across tasks (`7.6–10.7×` in converged $\alpha^*$ across 3 seeds). Adaptive dual descent absorbs this cross-task scale shift and shields loose settings early in training, provided `target_kl` remains above the task's KL floor.
2. **Why latent space matters relative to direct-action (Part 2):** Under a shared critic and identical 5-point regularization grids, Latent beats Direct-Action on 5-point fixed-$\alpha$ mean on **6/6 environments** (both `sample/1` and `mean/1`) and across all multi-seed replications. Direct-Action matches or exceeds Latent at narrow `mean/1` peaks on several tasks (`puzzle-4x4-play`, `antmaze`, `cube-double`), but shows three recurring vulnerabilities: narrow double-sided cliffs, a large `sample/1` penalty, and systematic adaptive divergence at low `target_kl` (`8/8` at `0.05`, `3/8` at `0.15`, `0/24` at `0.30–1.00`).

## Comparison taxonomy and shared protocol

Keep two distinct sensitivity questions separate throughout this report:

- **Cross-task shared grid** (no per-task center): every task is evaluated on the exact same hyperparameter values—used for CVAE Fixed `{0.3, 1.0, 3.0}`, external CRL+AC `{1, 3, 10}` references, and all dual-space fixed-$\alpha$ (`{0.03, 0.1, 0.3, 1.0, 3.0}`) and `target_kl` (`{0.05, 0.15, 0.30, 0.50, 1.00}`) sweeps.
- **Per-task centered sweep** (local perturbation around a task-specific center): used in Part 1 for Latent Adaptive `{3×, 1×, 0.3×}` around each task's inherited `target_kl` center (`0.25 / 0.15 / 0.10`), and in the supplementary peak-centered local sensitivity plot (`~1/3×, peak, ~3×`). Because `target_kl` maps nonlinearly to $\alpha$ (`10×` `target_kl` maps to `6.2–8.7×` converged $\alpha^*$ across 3 seeds) and uses per-task centers in Part 1, Part-1 adaptive spreads are not equivalent linear-$\alpha$ widths.

All runs train multiple actor heads simultaneously on one shared representation and critic (`stop_gradient` isolated from representation and priors), with `chunk_length = 5`, `batch_size = 1024`, `mixed_precision = true`, `actor_init = prior`, `initial_alpha = 1.0`, learning rate `3e-4`, and all goal augmentations disabled. Endpoints use 50 paired episodes/goal (250/seed); intermediate snapshots (50k–250k) use 10 paired episodes/goal.

---

## Part 1 — Latent Space: Fixed $\alpha$ vs. Adaptive `target_kl`

Unified manipulation architecture (`latent_dim = 8`, `action_encoder = 128×4`, `decoder = 128×2`, `state = 256×3`, `goal = 256×4`, `head = 128×1`, `emb = 128`, `policy = 256×3`, `cosine` similarity, `binary_nce`, `execution_length = 5`). Only structured task-family knobs vary: `kl_weight = 0.01` (Play) / `0.1` (Noisy); `γ = 0.98, wd = 0.3` (`puzzle-4x4`) / `0.95, 0.01` (others); plus each task's inherited `target_kl` center (`puzzle-3x3-noisy` overrides `0.50 → 0.15` because `prior/kl_val = 0.49`, and is excluded from 5-task means due to its `19%` `binary_nce` critic ceiling).

### Absolute-$\alpha$ inverted-U (`seed = 0`, 300k)

Combining per-task centered sweeps (`{0.3×, 1×, 3×} α*`, where $\alpha^*$ is each task's converged adaptive $\alpha$ at its default `target_kl`) with shared high-$\alpha$ probes (`{0.3, [0.5], 1.0, 3.0, [10.0]}`) traces the full inverted-U across all five tasks above the critic ceiling (values are `sample/1` / `mean/1` %; `mean/8` in parentheses for `puzzle-4x4`):

| Task (`kl_w`, `γ`, `tk_1x`, baseline $\alpha^*$) | `0.3× α*` | `1× α*` | `α = 0.3` | `α = 1.0` | `α = 3.0` | `α = 10.0` | Cliff onset (`q/(α·BC)`, `cos`) |
|---|---|---|---|---|---|---|---|
| [`puzzle-4x4-play`](../configs/experiment/puzzle_4x4_play.yaml) (`0.01, 0.98, 0.25, 0.054`) | 57.6 / 45.6 (54.4) | 70.0 / 64.0 (64.4) | **77.6 / 74.8** (85.2) | 14.4 / 22.4 (84.0) | 0.8 / 0.0 (51.6) | —* | `0.5→1.0` (`1.35→0.74`, `-0.09→+0.03`) |
| [`puzzle-4x4-noisy`](../configs/experiment/puzzle_4x4_noisy.yaml) (`0.1, 0.98, 0.25, 0.092`) | 40.0 / 29.6 (39.6) | **51.6** / 33.2 (56.4) | 40.4 / **55.2** (78.0) | 1.6 / 10.0 (60.0) | 0.0 / 0.8 (45.6) | 0.0 / 0.4 (44.0) | `1.0→3.0` (`1.27→0.43`, `-0.16→-0.03`) |
| [`scene-play`](../configs/experiment/scene_play.yaml) (`0.01, 0.95, 0.15, 0.144`) | 22.8 / 21.2 | **45.2** / 40.8 | 44.4 / 41.2 | 42.8 / **42.4** | 23.2 / 33.2 | 11.6 / 20.4 | `3.0` (`0.32`, `-0.05`) |
| [`cube-single-play`](../configs/experiment/cube_single_play.yaml) (`0.01, 0.95, 0.15, 0.317`) | 76.0 / 74.0 | **95.2** / 87.2 | 83.2 / 71.6 | 94.4 / **95.2** | 68.0 / 90.0 | 16.8 / 34.4 | `3.0→10.0` (`0.62→0.18`, `-0.21→-0.05`) |
| [`cube-single-noisy`](../configs/experiment/cube_single_noisy.yaml) (`0.1, 0.95, 0.10, 0.562`) | 60.8 / 75.6 | **88.4 / 99.6** | 87.2 / 92.4 | 80.0 / **99.6** | 42.4 / 94.4 | 20.8 / 48.4 | `3.0→10.0` (`0.83→0.24`, `-0.27→0.00`) |

*\*On `puzzle-4x4-play`, `α = 0.5` was probed instead of `10.0`, scoring `51.6 / 58.8%` (`mean/8 83.6%`). On `puzzle-3x3-noisy` (`α* = 0.615`), fixed `{0.184, 0.615, 1.844}` scored `15.6 / 19.2 / 14.4%` (`sample/1`).*

![CVAE full inverted-U across absolute alpha](figures/cvae_absolute_alpha_curves.png)

- **Unified right-hand collapse threshold:** Despite a >10× shift in absolute collapse $\alpha$, every cliff occurs as weighted gradient ratio $\|g_Q\| / (\alpha \|g_{\mathrm{KL}}\|)$ drops near or below `1.0` and $\cos(g_Q, g_{\mathrm{KL}}) \to 0$ (actor collapses onto the BC prior).
- **Left-side protection & Play/Noisy split:** Even at `α = 0.016–0.169`, latent policies stay at `22.8–76.0%`, whereas action-space CRL+AC (`H = 5`, `α = 1`) drops to `3.1%` on `cube-single-play` and `6.8%` on `puzzle-4x4-play` (scoring `18.0%`, `42.5%`, and `65.3%` on `scene-play`, `puzzle-4x4-noisy`, and `cube-single-noisy`; [crl_ac_alpha_fig14.csv](data/crl_ac_alpha_fig14.csv)). On Noisy tasks, tightening $\alpha$ depresses `sample/1` while `mean/1` stays near ceiling; on `puzzle-4x4`, `mean/8` reranking masks single-sample collapse (`84.0%` at `α = 1.0` where `sample/1 = 14.4%`).
- **Adaptive KL-floor failure (`0.1× target_kl`):** On `puzzle-4x4-play`, `target_kl = 0.025` fell below its `~0.030` KL floor, driving $\alpha \to 1.53 \times 10^{17}$ (`0.0%`). The other four tasks had lower floors (`0.0028–0.0063`) and converged finitely, though over-regularized on `sample/1`.

### Three-seed confirmation (`seed = 0, 1, 2`, 3 representative tasks)

Six heads (`fixed_{0p3,1p0,3p0}` on a shared grid and `adapt_{3x,1x,0p3x}` around each task's `target_kl`) were evaluated across 3 seeds (750 episodes/head/task). On `seed = 0`, the shared fixed-$\alpha$ heads and the per-task adaptive heads come from two separate runs; on `seed = 1, 2`, all six heads share one critic in a single run. Converged $\alpha^*$ is tightly reproducible within each task (`1.0–13.8%` CV) while shifting **`7.6–10.7×`** between `puzzle-4x4-play` (`0.058 ± 0.003` at `1×`) and `cube-single-noisy` (`0.565 ± 0.006` at `1×`), consistent with a structural cross-task gradient-scale shift.

| Head (`sample/1` / `mean/1` 3-seed mean %) | `puzzle-4x4-play` | `scene-play` | `cube-single-noisy` | 3-task mean (`s1` / `m1`) | Worst task (`s1` / `m1`) |
|---|---|---|---|---|---|
| Shared Fixed `α = 0.3` | 68.9 / 60.8 | **45.1** / 41.3 | 81.7 / 92.0 | 65.2 / 64.7 | 45.1 / 41.3 |
| Shared Fixed `α = 1.0` | 16.9 / 22.3 | 42.9 / **43.3** | 76.8 / **99.1** | 45.6 / 54.9 | 16.9 / 22.3 |
| Shared Fixed `α = 3.0` | 1.2 / 0.7 | 22.0 / 33.9 | 41.5 / 88.5 | 21.6 / 41.0 | 1.2 / 0.7 |
| Per-Task Adaptive `3×tk` *(loose)* | 59.6 / 48.0 | 28.7 / 25.2 | 69.3 / 82.9 | 52.5 / 52.0 | 28.7 / 25.2 |
| Per-Task Adaptive `1×tk` *(default)* | 73.5 / 61.6 | 37.6 / 35.1 | **88.1 / 99.2** | 66.4 / 65.3 | 37.6 / 35.1 |
| Per-Task Adaptive `0.3×tk` *(tight)* | **89.7 / 84.3** | 44.7 / 41.9 | 71.6 / 99.1 | **68.7 / 75.1** | **44.7 / 41.9** |

![3-seed regularization sensitivity across 3 representative tasks](figures/cvae_multiseed_3tasks_sensitivity.png)

*Shaded bands and whiskers show the min–max range around the 3-seed mean. CRL+AC `{1, 3, 10}` and CVAE Fixed `{0.3, 1, 3}` use shared cross-task grids; CVAE Adaptive uses per-task `target_kl` centers (`0.25 / 0.15 / 0.10`).*

- `Fixed α = 0.3` sits inside the narrow cross-task overlap `[0.25, 0.50]` but trails `adapt_0p3x` by `-20.8 pp` on `puzzle-4x4-play` and stalls at 50k on `cube-single-noisy` (`20–36%` vs. `78–84%` for `adapt_1x`, due to early `1k` KL spikes `0.42–0.48`). Stepping to `α = 1.0` collapses `puzzle-4x4-play` on all three seeds (`p ≤ 1.9e-23`).
- Under `mean/1` on `scene-play` and `cube-single-noisy`, shared fixed `{0.3, 1, 3}` is already flat (`9.5` and `11.2 pp` per-seed mean range); adaptive control's cross-task advantage comes primarily from avoiding the `puzzle-4x4-play` collapse (`60.1 pp` fixed drop) and raising cross-task transfer (`75.1%` vs. `64.7%`).
- Supplementary Part-1 trajectory plots: [per-task peak-centered `~1/3×, peak, ~3×` local sensitivity](figures/cvae_fig14_best_centered_3alpha.png), [shared-grid 5-task `seed=0` curves](figures/cvae_fig14_shared_fixed_3alpha.png), and [3-seed learning curves](figures/cvae_multiseed_3tasks_eval_curves.png).

---

## Part 2 — Latent vs. Direct-Action Dual-Space Comparison

To isolate the actor output space without cross-run critic drift or early-stopping bias, each 300k joint run trains **one shared CVAE representation and critic** together with two isolated policy branches:

- **Latent branch:** `prior_latent` (`KL(sg q || p)`) + latent actor heads decoded by `D(s, z)` (`256×3` manipulation, `512×3` `antmaze`).
- **Direct-Action branch:** `action_prior` (`action_nll` in pre-tanh space; [action_prior.py](../src/craft/losses/action_prior.py)) + action actor heads mapped by `tanh`, capacity-matched to `Latent + decoder` (`262–265×7` manipulation, `519×7` `antmaze`).
- **Symmetric grids (no per-task selected $\alpha$):** Both branches sweep the **same 5-point fixed-$\alpha$ grid** `{0.03, 0.1, 0.3, 1.0, 3.0}` (shifted together to `{0.1, 0.3, 1.0, 3.0, 10.0}` for the multi-seed `antmaze` replication, where Latent peaked on the `3.0` boundary) and the **same 5-point `target_kl` grid** `{0.05, 0.15, 0.30, 0.50, 1.00}` (`{0.15..2.0}` in the single-seed `antmaze` run; the single-seed `cube-double-play` and `puzzle-3x3-play` runs used an earlier 13-head layout with 2 Action adaptive heads).

### Single-seed 6-environment sweep and multi-seed replication

| Environment (`exec`, setup) | 5-pt Fixed `s1` (Lat / Act) | 5-pt Fixed `m1` (Lat / Act) | Best Head `s1` (Lat / Act) | Best Head `m1` (Lat / Act) | `prior:s/8` (Lat / Act) | `rt_gap @ α=0.03` (Lat / Act / data) |
|---|---:|---:|---:|---:|---:|---|
| `cube-double-play` (`5`, `kl_w=0.1`) | **33.0** / 13.8 | **34.9** / 27.0 | **52.8** / 40.8 | 49.2 / **66.4** | **22.0** / 14.0 | 0.35 / 0.99 / 0.029 |
| `puzzle-3x3-play` (`5`, `γ=0.98, bal. NCE`) | **39.3** / 21.1 | **35.8** / 18.7 | **71.2** / 41.2 | **67.6** / 39.6 | **59.2** / 22.8 | 0.35 / 0.72 / 0.004 |
| `puzzle-4x4-play` (`5`, `γ=0.98, wd=0.3`) | **44.2** / 32.9 | **42.3** / 35.4 | 86.4 / **96.0** | 82.0 / **95.6** | **52.0** / 16.4 | 0.11 / 1.13 / 0.006 |
| `antmaze-large-nav` (`1`, `γ=0.99, bal. NCE`) | **36.0** / 13.0 | **35.1** / 28.7 | **62.8** / 47.6 | 63.2 / **77.2** | **60.4** / 0.8 | 1.63 / 2.97 / −0.047 |
| `scene-noisy` (`5`, `kl_w=1.0`) | **29.8** / 6.6 | **24.6** / 10.5 | **39.2** / 18.8 | **36.8** / 30.8 | **28.8** / 5.6 | 0.24 / 0.89 / 0.054 |
| `scene-play` (`5`, `kl_w=0.01`) | **34.8** / 16.6 | **33.4** / 21.8 | **49.6** / 43.2 | **45.6** / 43.6 | **45.2** / 29.2 | 0.27 / 0.64 / 0.007 |

![Single-seed 6-environment dual-space fixed-alpha and target_kl sensitivity](figures/cvae_lat_vs_act_fixed_alpha.png)

**Multi-seed replication** across three representative tasks (`antmaze-shift n=3`, `scene-noisy n=3`, `puzzle-4x4-play n=2/3` with `seed = 2` evaluation finishing, `cube-double-play s1/s2` training in progress):

| Task (seeds) | 5-pt Fixed `s1` (Lat / Act) | 5-pt Fixed `m1` (Lat / Act) | Peak Fixed `s1` (Lat / Act) | Peak Fixed `m1` (Lat / Act) | `target_kl` Div. (Lat / Act) | `prior:s/8` (Lat / Act) |
|---|---:|---:|---:|---:|---:|---:|
| `antmaze-large-nav` shifted (`n=3`) | **45.0** / 12.2 | **44.4** / 34.6 | **60.1** / 38.3 | 61.2 / **64.8** | **0/15** / 3/15 | **57.3** / 0.7 |
| `scene-noisy` (`n=3`) | **31.4** / 7.7 | **26.1** / 12.2 | **39.5** / 17.6 | **34.9** / 32.8 | **0/15** / 6/15 | **31.1** / 8.7 |
| `puzzle-4x4-play` (`n=2/3`) | **44.4** / 36.8 | **41.4** / 37.9 | 76.2 / **97.0** | 69.0 / **96.8** | **0/10** / 2/10 | **50.8** / 17.6 |

![Multi-seed dual-space sensitivity](figures/cvae_lat_vs_act_multiseed_sensitivity.png)

### Diagnostic mechanisms and open ablations

The diagnostics below come from observational logging on the shared-critic runs rather than controlled single-factor ablations; we therefore state what the evidence strongly suggests alongside the remaining open controls.

1. **Late-stage adaptive Action collapse is concentrated at low `target_kl` and is consistent with `action_prior` overfitting:** Well-tuned **fixed-$\alpha$ Action** heads are generally stable through 300k (`puzzle-4x4` `α = 0.1` climbs to `96–98%` across seeds; `antmaze` `α = 1.0` holds `61–77%` `mean/1` without late collapse). Severe late drops (`−17` to `−82 pp`) and `α > 1e19` blowups occur specifically on **adaptive `target_kl` Action** heads—and are tightly concentrated at low `target_kl` across the multi-seed shared 5-point grid (`0/40` Latent divergences overall):

   | `target_kl` | `0.05` | `0.15` | `0.30` | `0.50` | `1.00` | Total |
   |---|---:|---:|---:|---:|---:|---:|
   | Action divergences (`α > 1e19`) | **8 / 8** | **3 / 8** | 0 / 8 | 0 / 8 | 0 / 8 | 11 / 40 |

   Even where `target_kl = 0.15` stays below float32 overflow, all three `antmaze` seeds still run away to `α = 1.4–7.4 × 10^9` and collapse `sample/1` to `0.8–2.8%` (mean `1.6%`), while `puzzle-4x4 s0` spikes to `α = 23` (`0%`). Training logs strongly suggest an `action_prior` overfitting ratchet behind this threshold: `action_prior`'s `prior/nll` val − train gap at 300k grows to `+0.24..+1.29 nats/dim` (vs. `≤ 0.02` for `prior_latent`), while pure-BC (`α = 3.0`) Action heads sit on a `4–66×` higher training KL floor (`200k–300k` median `kl_train = 0.10–0.18`, vs. `0.003–0.030` for Latent; validation KL median `0.11–0.38`, `4–105×` Latent, with late spikes up to `41.1`). Because dual descent compares `kl_train` directly against `target_kl`, `0.05` sits below every task's floor (`8/8` overflow), `0.15` sits below `scene-noisy` (`0.18`, `3/3` overflow) and `antmaze` (`0.17`, `3/3` runaway) and near `puzzle-4x4` (`0.12`), while `0.30–1.00` clears all floors (`0/24` overflow). *(Open controls: whether a shallow 3-layer or regularized `action_prior`, or an explicit `max_alpha` cap, eliminates this late-stage adaptive ratchet has not yet been tested under this shared-critic protocol.)*

![Fixed-300k stability and action_prior overfitting](figures/cvae_lat_vs_act_learning_curves.png)

2. **OOD exploitation at low $\alpha$ and sampling manifold drift (`mean/1 >> sample/1`):** At `α = 0.03`, shared critic `auc_100` (`0.866–0.995`) and `prior_latent:sample/8` (`22–60%`) remain healthy while `60–93%` of Action's critic score gain vanishes after a single `E → D` round-trip (`rt_score_gap` `16–188×` data baseline `|data_rt_score_gap|`), providing strong diagnostic evidence of OOD exploitation. Latent widens the safe buffer substantially, though it is not immune (`antmaze` at `α = 0.03` still collapses to `0%` with `rt_score_gap = 1.63`). At sweet-spot $\alpha$, Action's `sample_rt_mse` jumps `2.7–7.7×` over mean `rt_mse` while decoded Latent samples remain close to their mean (`sample/1 ≈ mean/1`), which is consistent with independent diagonal Gaussian noise in 25–40D action space knocking sampled chunks off-manifold and driving the large `mean/1 − sample/1` gap (up to `+31 pp` at peak $\alpha$, and `+41 pp` on tighter `antmaze` heads).

![OOD critic exploitation and sampling manifold drift](figures/cvae_lat_vs_act_ood_diagnostics.png)

3. **Prior candidate quality and right-hand gradient suppression:** Single-draw imitation (`prior:sample/1`) is low for both spaces on manipulation (`0–10%`), whereas **`prior_latent:sample/8` outperforms `prior_action:sample/8` on 6/6 tasks** (`22–60%` vs. `0.8–29%`), consistent with the decoder producing more coherent multi-modal chunk candidates. On manipulation's tight end, Action's effective gradient ratio `r = ‖g_Q‖ / (α ‖g_KL‖)` drops to `0.015–0.18` at `α = 1.0` (below `0.1` on `cube-double`, `scene-play`, and `scene-noisy`, and `0.11–0.18` on `puzzle-4x4` and `puzzle-3x3`) and to `0.005–0.058` across all five manipulation tasks at `α = 3.0` (vs. `0.96–2.95` at `α = 1.0` and `0.33–0.96` at `α = 3.0` for Latent), matching Action's earlier right-hand cutoff; on `antmaze`, both stay larger (`1.33 → 0.50` Action vs. `2.65 → 2.27` Latent), consistent with its higher optimal $\alpha$. See supplementary [prior decomposition & gradient ratio](figures/cvae_lat_vs_act_prior_decomp.png) and [multi-seed learning curves](figures/cvae_lat_vs_act_multiseed_curves.png).

---

## Practical guidance and reproduction

- **Latent CVAE default:** Use `target_kl ∈ [0.05, 0.15]` with an explicit `max_alpha` cap to avoid both loose-end seed variance and KL-floor blowup.
- **If using Direct-Action:** Avoid adaptive `target_kl` unless `action_prior` overfitting is controlled; tune fixed $\alpha$ narrowly per task (`~0.1–0.3` manipulation, `~1.0` `antmaze`) and evaluate with deterministic `mean/1`.
- **W&B Part-1 evidence (`LACRL/craft`, group `cvae-latent-alpha-20261224`):** [summary run](https://forge.coreweave.com/wandb/LACRL/craft/runs/cvae-latent-alpha-20261224-summary) (17 multi-head runs, 102 heads, `resolved_config.yaml`, `paired_eval/*`). Digitized CRL+AC Fig. 14 table: [crl_ac_alpha_fig14.csv](data/crl_ac_alpha_fig14.csv) ([read_crl_ac_alpha.py](../scripts/read_crl_ac_alpha.py)).
- **W&B Part-2 evidence (`LACRL/craft`, group `cvae-latent-vs-action-20261227`):** [summary run](https://forge.coreweave.com/wandb/LACRL/craft/runs/cvae-latent-vs-action-20261227-summary) (12 dual-space multi-head runs: 6 single-seed + 6 multi-seed replications, 229 heads, `resolved_config.yaml`, `paired_eval/*`, curated tables & figures).

```bash
# Paired multi-head evaluation (auto-detects execution_length & single/dual space):
python scripts/eval_cvae_dual_paired.py \
  --checkpoint "$RUN/checkpoints/step-00300000.msgpack" \
  --output-dir runs/eval_paired/run --episodes 50

# Regenerate Part-1 and Part-2 figures into docs/figures/:
python scripts/plot_cvae_vs_crl_ac_fig14.py --runs-dir runs --out-dir docs/figures --plots absolute
python scripts/plot_cvae_two_paired_fig14.py --runs-dir runs --out-dir docs/figures
python scripts/plot_cvae_multiseed.py --runs-dir runs --out-dir docs/figures
python scripts/plot_cvae_dual_stage1.py --runs-dir runs --out-dir docs/figures
python scripts/plot_cvae_dual_multiseed.py --runs-dir runs --out-dir docs/figures
```
