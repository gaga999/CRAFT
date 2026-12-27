"""Plot the 4 core CVAE Latent vs Direct-Action Stage 1 (seed=0, 6 tasks) figures.

Writes to `--out-dir` (default: `docs/figures/`):
  1. `cvae_lat_vs_act_fixed_alpha.png`
     - Top 2x3: 100x fixed-alpha inverted-U curves (sample/1 & mean/1) on all 6 tasks,
       with adaptive head stars and 5-point log-mean badges.
     - Bottom 1x4: Symmetric 5-point target_kl sweeps on the 4 expanded 20/21-head tasks
       (marking diverged Action heads).
  2. `cvae_lat_vs_act_learning_curves.png`
     - Top 2x3: 50k -> 300k evaluation trajectories (fixed 300k without early stopping),
       highlighting late-stage collapse of adaptive Action heads vs stable Latent & sweet-spot fixed heads.
     - Bottom 1x2: Mechanism panels — (left) prior/nll vs prior/kl train-val overfitting gap over 50k->300k;
       (right) pure-BC (alpha=3.0) KL floor & extreme spike maxima across all 6 tasks.
  3. `cvae_lat_vs_act_ood_diagnostics.png`
     - Top 2x3: OOD critic exploitation Pareto trajectories (rt_score_gap_val vs sample/1 success
       along fixed-alpha 0.03 -> 3.0, with data_rt_score_gap reference & critic health badges).
     - Bottom 1x2: R2 sampling manifold drift — (left) mean rt_mse vs sample_rt_mse jump at sweet-spot alpha;
       (right) mean/1 - sample/1 success gap across all 6 tasks.
  4. `cvae_lat_vs_act_prior_decomp.png`
     - Top 1x2: Prior BC base + Net Critic Guidance Gain stacked decomposition (sample/1 & mean/1).
     - Bottom 1x2: (left) prior_latent:sample/8 vs prior_action:sample/8 multi-modal candidate quality;
       (right) effective gradient ratio r = ||gQ|| / (alpha * ||gKL||) across fixed alpha 0.03 -> 3.0.
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]

CASES = [
    ("cube-double-play-s0", "cube-double-play", "13h, exec=5"),
    ("puzzle-3x3-play-s0", "puzzle-3x3-play", "13h, exec=5"),
    ("puzzle-4x4-play-s0", "puzzle-4x4-play", "20h, exec=5"),
    ("antmaze-large-navigate-s0", "antmaze-large-nav", "20h, exec=1"),
    ("scene-noisy-s0", "scene-noisy", "21h, exec=5"),
    ("scene-play-s0", "scene-play", "20h, exec=5"),
]

FIXED_ALPHAS = [0.03, 0.1, 0.3, 1.0, 3.0]
FIXED_TAGS = ["0p03", "0p1", "0p3", "1p0", "3p0"]
STEPS = [50, 100, 150, 200, 250, 300]

TK_SWEEPS = [
    (
        "puzzle-4x4-play-s0",
        "puzzle-4x4-play",
        [0.05, 0.15, 0.30, 0.50, 1.00],
        ["lat_tk_0p05", "lat_adapt", "lat_tk_0p3", "lat_tk_0p5", "lat_tk_1p0"],
        ["act_tk_0p05", "act_adapt_lo", "act_tk_0p3", "act_adapt_hi", "act_tk_1p0"],
    ),
    (
        "antmaze-large-navigate-s0",
        "antmaze-large-nav",
        [0.15, 0.30, 0.50, 1.00, 2.00],
        ["lat_tk_0p15", "lat_tk_0p3", "lat_adapt", "lat_tk_1p0", "lat_tk_2p0"],
        ["act_tk_0p15", "act_tk_0p3", "act_adapt_lo", "act_adapt_hi", "act_tk_2p0"],
    ),
    (
        "scene-noisy-s0",
        "scene-noisy",
        [0.05, 0.15, 0.30, 0.50, 1.00],
        ["lat_adapt", "lat_tk_0p15", "lat_tk_0p3", "lat_tk_0p5", "lat_tk_1p0"],
        ["act_adapt_lo", "act_tk_0p15", "act_tk_0p3", "act_tk_0p5", "act_tk_1p0"],
    ),
    (
        "scene-play-s0",
        "scene-play",
        [0.05, 0.15, 0.30, 0.50, 1.00],
        ["lat_tk_0p05", "lat_adapt", "lat_tk_0p3", "lat_tk_0p5", "lat_tk_1p0"],
        ["act_tk_0p05", "act_adapt_lo", "act_adapt_hi", "act_tk_0p5", "act_tk_1p0"],
    ),
]

# Colorblind-friendly, high-contrast palette
C_LAT_S1 = "#1b6ca8"
C_LAT_M1 = "#64a6db"
C_LAT_ADP = "#0e9aa7"
C_ACT_S1 = "#d95f02"
C_ACT_M1 = "#f09c5a"
C_ACT_BAD = "#c0392b"
C_GRAY = "#636e72"

plt.rcParams.update(
    {
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.dpi": 180,
    }
)


def load_summary(run_root: Path, case: str) -> dict:
    return json.loads((run_root / "training" / case / "summary.json").read_text())


def load_step_results(run_root: Path, case: str) -> dict[int, dict]:
    out = {}
    for k in STEPS:
        p = (
            run_root
            / "evaluations"
            / (case if k == 300 else f"{case}-step{k}k")
            / "result.json"
        )
        out[k] = json.loads(p.read_text())
    return out


def load_metrics_rows(run_root: Path, case: str) -> list[dict]:
    tdir = run_root / "training" / case
    mfiles = sorted(tdir.glob("run-*/metrics.jsonl")) + sorted(
        tdir.glob("run-*/sessions/*/metrics.jsonl")
    )
    by_step = {}
    for mf in mfiles:
        for line in mf.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                by_step[int(r["step"])] = r
    return [by_step[k] for k in sorted(by_step)]


def mode_pct(res: dict, source: str, mode: str) -> float:
    return res["modes"][f"{source}:{mode}"]["metrics"]["evaluation/overall_success"] * 100.0


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 1: Fixed-alpha 100x sensitivity + Symmetric 5-point target_kl sweeps
# ---------------------------------------------------------------------------
def plot_fig1_fixed_alpha(run_root: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(16.0, 12.6))
    gs = fig.add_gridspec(
        3, 12, height_ratios=[1.0, 1.0, 0.92], hspace=0.46, wspace=0.55
    )

    # Top 2x3: Fixed-alpha 100x
    for idx, (case, title, subtitle) in enumerate(CASES):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c * 4 : (c + 1) * 4])
        s = load_summary(run_root, case)
        heads = s["heads"]

        lat_s1 = [heads[f"lat_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in FIXED_TAGS]
        lat_m1 = [heads[f"lat_fix_{t}"]["eval_overall_success"]["mean/1"] * 100 for t in FIXED_TAGS]
        act_s1 = [heads[f"act_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in FIXED_TAGS]
        act_m1 = [heads[f"act_fix_{t}"]["eval_overall_success"]["mean/1"] * 100 for t in FIXED_TAGS]

        ax.plot(FIXED_ALPHAS, lat_s1, "-o", color=C_LAT_S1, lw=2.3, ms=6.0, label="Latent sample/1", zorder=5)
        ax.fill_between(FIXED_ALPHAS, 0, lat_s1, color=C_LAT_S1, alpha=0.09, zorder=1)
        ax.plot(FIXED_ALPHAS, lat_m1, "--^", color=C_LAT_M1, lw=1.7, ms=5.0, label="Latent mean/1", zorder=4)
        ax.plot(FIXED_ALPHAS, act_s1, "-s", color=C_ACT_S1, lw=2.3, ms=5.8, label="Action sample/1", zorder=5)
        ax.fill_between(FIXED_ALPHAS, 0, act_s1, color=C_ACT_S1, alpha=0.07, zorder=1)
        ax.plot(FIXED_ALPHAS, act_m1, "--D", color=C_ACT_M1, lw=1.7, ms=4.8, label="Action mean/1", zorder=4)

        for hname, col in [("lat_adapt", C_LAT_ADP), ("act_adapt_hi", "#a04000")]:
            if hname in heads and not heads[hname]["diverged"]:
                fa = heads[hname].get("final_alpha")
                if fa is not None and 0.02 <= fa <= 5.0:
                    yv = heads[hname]["eval_overall_success"]["sample/1"] * 100
                    ax.scatter([fa], [yv], marker="*", s=165, color=col, edgecolor="white", linewidth=0.7, zorder=7)

        if case == "antmaze-large-navigate-s0":
            ax.annotate(
                "Peak on 3.0\nboundary",
                xy=(3.0, lat_s1[-1]),
                xytext=(1.15, 84),
                fontsize=8.2,
                color=C_LAT_S1,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_LAT_S1, lw=1.2),
            )

        ax.set_xscale("log")
        ax.set_xticks(FIXED_ALPHAS)
        ax.set_xticklabels(["0.03", "0.1", "0.3", "1.0", "3.0"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(0.022, 4.2)
        ymax = max(max(lat_s1), max(lat_m1), max(act_s1), max(act_m1), 45)
        extra_top = 24 if case == "antmaze-large-navigate-s0" else 16
        ax.set_ylim(-3, min(106, ymax + extra_top))
        ax.set_title(f"{title}  ({subtitle})")
        if c == 0:
            ax.set_ylabel("300k Success (%)  [50 ep/goal]")
        if r == 1:
            ax.set_xlabel(r"Fixed KL Weight $\alpha$ (log scale, 100$\times$)")

        badge = (
            f"5-pt mean (s1): L {np.mean(lat_s1):.1f}% vs A {np.mean(act_s1):.1f}%\n"
            f"5-pt mean (m1): L {np.mean(lat_m1):.1f}% vs A {np.mean(act_m1):.1f}%"
        )
        loc_y = 0.96
        loc_x = 0.03 if case == "antmaze-large-navigate-s0" else 0.97
        ha = "left" if case == "antmaze-large-navigate-s0" else "right"
        ax.text(
            loc_x,
            loc_y,
            badge,
            transform=ax.transAxes,
            ha=ha,
            va="top",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.90),
        )

    # Bottom 1x4: Symmetric 5-point target_kl sweeps
    for idx, (case, title, tks, l_heads, a_heads) in enumerate(TK_SWEEPS):
        ax = fig.add_subplot(gs[2, idx * 3 : (idx + 1) * 3])
        s = load_summary(run_root, case)
        heads = s["heads"]

        ls1 = [heads[h]["eval_overall_success"]["sample/1"] * 100 for h in l_heads]
        lm1 = [heads[h]["eval_overall_success"]["mean/1"] * 100 for h in l_heads]
        as1 = [heads[h]["eval_overall_success"]["sample/1"] * 100 for h in a_heads]
        am1 = [heads[h]["eval_overall_success"]["mean/1"] * 100 for h in a_heads]
        adiv = [heads[h]["diverged"] for h in a_heads]

        ax.plot(tks, ls1, "-o", color=C_LAT_S1, lw=2.1, ms=5.5, zorder=5)
        ax.plot(tks, lm1, "--^", color=C_LAT_M1, lw=1.5, ms=4.5, zorder=4)
        ax.plot(tks, as1, "-s", color=C_ACT_S1, lw=2.1, ms=5.2, zorder=5)
        ax.plot(tks, am1, "--D", color=C_ACT_M1, lw=1.5, ms=4.3, zorder=4)

        for xk, yk, dv in zip(tks, as1, adiv):
            if dv:
                ax.scatter([xk], [yk + 2.5], marker="X", s=95, color=C_ACT_BAD, zorder=8)

        ax.set_xscale("log")
        ax.set_xticks(tks)
        ax.set_xticklabels([f"{v:g}" for v in tks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ymax = max(max(ls1), max(lm1), max(as1), max(am1), 40)
        ax.set_ylim(-4, min(106, ymax + 14))
        ax.set_title(f"{title} — target_kl", fontsize=10.5)
        ax.set_xlabel("target_kl (per dim, log)")
        if idx == 0:
            ax.set_ylabel("300k Success (%)")

    legend_handles = [
        Line2D([0], [0], color=C_LAT_S1, lw=2.3, marker="o", ms=6, label="Latent sample/1"),
        Line2D([0], [0], color=C_LAT_M1, lw=1.7, ls="--", marker="^", ms=5, label="Latent mean/1"),
        Line2D([0], [0], color=C_ACT_S1, lw=2.3, marker="s", ms=6, label="Action sample/1"),
        Line2D([0], [0], color=C_ACT_M1, lw=1.7, ls="--", marker="D", ms=5, label="Action mean/1"),
        Line2D([0], [0], color="none", marker="*", ms=11, mfc=C_LAT_ADP, mec="white", label="lat_adapt (s1 @ final α)"),
        Line2D([0], [0], color="none", marker="*", ms=11, mfc="#a04000", mec="white", label="act_adapt_hi (s1 @ final α)"),
        Line2D([0], [0], color="none", marker="X", ms=8, mfc=C_ACT_BAD, mec=C_ACT_BAD, label="Action diverged (α > 1e19)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )
    fig.suptitle(
        "Ruler 1 — CVAE Latent vs Direct-Action Regularization Sensitivity (Stage 1, seed=0, 300k no early-stop)\n"
        "Top: Symmetric 100× Fixed-α Grid (6 Tasks)   |   Bottom: Symmetric 5-Point target_kl Sweep (4 Expanded Tasks)",
        fontsize=13.2,
        fontweight="bold",
        y=1.015,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_fixed_alpha.png")


# ---------------------------------------------------------------------------
# Figure 2: 50k -> 300k Learning Curves + Action Prior Overfitting / KL Ratchet
# ---------------------------------------------------------------------------
def plot_fig2_learning_curves(run_root: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(16.0, 12.4))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.92], hspace=0.46, wspace=0.35)

    collapse_head = {
        "cube-double-play-s0": ("act_adapt_lo", "mean/1", "act_adapt_lo (m1, tk=0.15)"),
        "puzzle-3x3-play-s0": ("act_adapt_lo", "sample/1", "act_adapt_lo (s1, tk=0.25)"),
        "puzzle-4x4-play-s0": ("act_tk_0p3", "sample/1", "act_tk_0p3 (s1, tk=0.30)"),
        "antmaze-large-navigate-s0": ("act_tk_0p15", "sample/1", "act_tk_0p15 (s1, tk=0.15)"),
        "scene-noisy-s0": ("act_tk_0p15", "mean/1", "act_tk_0p15 (m1, tk=0.15)"),
        "scene-play-s0": ("act_adapt_lo", "sample/1", "act_adapt_lo (s1, tk=0.15)"),
    }

    overfit_gaps = {}
    kl_stats = {}

    for idx, (case, title, subtitle) in enumerate(CASES):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c * 2 : (c + 1) * 2])
        s = load_summary(run_root, case)
        heads = s["heads"]
        step_res = load_step_results(run_root, case)

        best_lat_fix = max(
            [f"lat_fix_{t}" for t in FIXED_TAGS],
            key=lambda h: heads[h]["eval_overall_success"]["sample/1"],
        )
        best_act_fix_s1 = max(
            [f"act_fix_{t}" for t in FIXED_TAGS],
            key=lambda h: heads[h]["eval_overall_success"]["sample/1"],
        )
        best_act_fix_m1 = max(
            [f"act_fix_{t}" for t in FIXED_TAGS],
            key=lambda h: heads[h]["eval_overall_success"]["mean/1"],
        )

        def curve(hname, mode):
            src = heads[hname]["source"]
            return [mode_pct(step_res[k], src, mode) for k in STEPS]

        y_lat_fix = curve(best_lat_fix, "sample/1")
        y_lat_adp = curve("lat_adapt", "sample/1")
        y_act_s1 = curve(best_act_fix_s1, "sample/1")
        y_act_m1 = curve(best_act_fix_m1, "mean/1")
        ch_name, ch_mode, ch_lbl = collapse_head[case]
        y_col = curve(ch_name, ch_mode)

        ax.plot(STEPS, y_lat_fix, "-o", color=C_LAT_S1, lw=2.3, ms=5.2, label=f"Best Lat fix ({best_lat_fix.replace('lat_fix_', '')}, s1)", zorder=5)
        ax.plot(STEPS, y_lat_adp, "--^", color=C_LAT_ADP, lw=1.8, ms=4.8, label="lat_adapt (s1)", zorder=4)
        ax.plot(STEPS, y_act_s1, "-s", color=C_ACT_S1, lw=2.1, ms=5.0, label=f"Best Act fix ({best_act_fix_s1.replace('act_fix_', '')}, s1)", zorder=4)
        ax.plot(STEPS, y_act_m1, "-.D", color=C_ACT_M1, lw=1.6, ms=4.4, label=f"Best Act fix ({best_act_fix_m1.replace('act_fix_', '')}, m1)", zorder=3)
        ax.plot(STEPS, y_col, ":X", color=C_ACT_BAD, lw=2.1, ms=5.8, label=ch_lbl, zorder=6)

        if case == "puzzle-4x4-play-s0":
            y_col2 = curve("act_adapt_lo", "sample/1")
            ax.plot(STEPS, y_col2, ":", color="#8e1b14", lw=1.6, marker="v", ms=4.8, zorder=6)
            ax.annotate(
                "act_adapt_lo\n82%→0.4%",
                xy=(150, 32),
                xytext=(205, 42),
                fontsize=7.8,
                color="#8e1b14",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#8e1b14", lw=1.0),
            )

        for yarr, col in [(y_lat_fix, C_LAT_S1), (y_act_s1, C_ACT_S1), (y_col, C_ACT_BAD)]:
            ax.scatter([300], [yarr[-1]], s=65, color=col, edgecolor="white", linewidth=0.9, zorder=7)

        pk_val = max(y_col)
        pk_k = STEPS[y_col.index(pk_val)]
        drop = pk_val - y_col[-1]
        ax.text(
            0.03,
            0.96,
            f"{ch_name}: {pk_val:.0f}%@{pk_k}k → {y_col[-1]:.1f}% (-{drop:.0f}pp)",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            color=C_ACT_BAD,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#e6b0aa", alpha=0.92),
        )

        ax.set_xticks(STEPS)
        ax.set_xticklabels([f"{k}k" for k in STEPS])
        ymax = max(max(y_lat_fix), max(y_lat_adp), max(y_act_s1), max(y_act_m1), max(y_col), 45)
        ax.set_ylim(-4, min(108, ymax + 16))
        ax.set_title(f"{title}  ({subtitle})")
        if c == 0:
            ax.set_ylabel("Success (%)  [50–250k: 10ep, 300k: 50ep]")
        if r == 1:
            ax.set_xlabel("Training Step (no early stopping)")

        rows = load_metrics_rows(run_root, case)
        by_st = {r_["step"]: r_ for r_ in rows}
        overfit_gaps[title] = {
            "act": [
                by_st[k * 1000]["prior/nll_val"] - by_st[k * 1000]["prior/nll_train"]
                for k in STEPS
                if k * 1000 in by_st
            ],
            "lat": [
                by_st[k * 1000]["prior/kl_val"] - by_st[k * 1000]["prior/kl_train"]
                for k in STEPS
                if k * 1000 in by_st
            ],
        }
        tail = rows[-50:]
        act_kv = [v for r_ in tail if np.isfinite(v := r_.get("heads/act_fix_3p0/actor/kl_val", np.nan))]
        lat_kv = [v for r_ in tail if np.isfinite(v := r_.get("heads/lat_fix_3p0/actor/kl_val", np.nan))]
        late = [r_ for r_ in rows if r_["step"] >= 150000]
        act_kv_late = [v for r_ in late if np.isfinite(v := r_.get("heads/act_fix_3p0/actor/kl_val", np.nan))]
        lat_kv_late = [v for r_ in late if np.isfinite(v := r_.get("heads/lat_fix_3p0/actor/kl_val", np.nan))]
        kl_stats[title] = (
            statistics.median(lat_kv),
            max(lat_kv_late),
            statistics.median(act_kv),
            max(act_kv_late),
        )

    ax_bl = fig.add_subplot(gs[2, 0:3])
    task_colors = ["#d95f02", "#e67e22", "#c0392b", "#8e44ad", "#b7950b", "#d35400"]
    for (_, title, _), tc in zip(CASES, task_colors):
        ax_bl.plot(STEPS, overfit_gaps[title]["act"], "-o", color=tc, lw=1.9, ms=4.5, label=f"Action prior/nll: {title}")
    lat_all = np.array([overfit_gaps[t]["lat"] for _, t, _ in CASES])
    ax_bl.plot(STEPS, lat_all.mean(axis=0), "-s", color=C_LAT_S1, lw=2.6, ms=5.5, label="Latent prior/kl (6-task mean ± max)")
    ax_bl.fill_between(STEPS, lat_all.min(axis=0), lat_all.max(axis=0), color=C_LAT_S1, alpha=0.20)
    ax_bl.axhline(0, color="#444444", lw=0.9, ls="-")
    ax_bl.set_xticks(STEPS)
    ax_bl.set_xticklabels([f"{k}k" for k in STEPS])
    ax_bl.set_ylim(-0.10, 2.75)
    ax_bl.set_xlabel("Training Step")
    ax_bl.set_ylabel("Val − Train Loss Gap (nats/dim)")
    ax_bl.set_title("Mechanism A: Action Prior Overfits Severely Over 50k → 300k", fontsize=10.8)
    ax_bl.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True, facecolor="white", framealpha=0.92)

    ax_br = fig.add_subplot(gs[2, 3:6])
    x = np.arange(len(CASES))
    w = 0.34
    short_names = [t.replace("-large-nav", "\nlarge-nav").replace("-play", "\nplay").replace("-noisy", "\nnoisy") for _, t, _ in CASES]
    lat_med = [kl_stats[t][0] for _, t, _ in CASES]
    lat_max = [kl_stats[t][1] for _, t, _ in CASES]
    act_med = [kl_stats[t][2] for _, t, _ in CASES]
    act_max = [kl_stats[t][3] for _, t, _ in CASES]

    ax_br.bar(x - w / 2, lat_med, width=w, color=C_LAT_S1, alpha=0.88, label="Latent α=3.0 median kl_val")
    ax_br.bar(x + w / 2, act_med, width=w, color=C_ACT_S1, alpha=0.88, label="Action α=3.0 median kl_val")
    ax_br.scatter(x - w / 2, lat_max, marker="^", s=55, color="#0d3b66", zorder=6, label="Latent max spike (150–300k)")
    ax_br.scatter(x + w / 2, act_max, marker="*", s=115, color=C_ACT_BAD, zorder=7, label="Action max spike (150–300k)")
    for xi, amed, amax in zip(x, act_med, act_max):
        ax_br.plot([xi + w / 2, xi + w / 2], [amed, amax], color=C_ACT_BAD, lw=1.3, ls=":", zorder=5)
        if amax >= 2.0:
            ax_br.text(xi + w / 2, amax * 1.22, f"{amax:.1f}", ha="center", va="bottom", fontsize=8.1, color=C_ACT_BAD, fontweight="bold")
    ax_br.set_yscale("log")
    ax_br.set_ylim(0.002, 220)
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(short_names, fontsize=8.5)
    ax_br.set_ylabel("Pure-BC (α=3.0) Validation KL (log)")
    ax_br.set_title("Mechanism B: High Action KL Floor (4–40×) & Extreme Spikes → Dual Ratchet", fontsize=10.8)
    ax_br.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    legend_handles = [
        Line2D([0], [0], color=C_LAT_S1, lw=2.3, marker="o", ms=5.5, label="Best Latent Fixed-α (sample/1)"),
        Line2D([0], [0], color=C_LAT_ADP, lw=1.8, ls="--", marker="^", ms=5.0, label="lat_adapt (sample/1)"),
        Line2D([0], [0], color=C_ACT_S1, lw=2.1, marker="s", ms=5.2, label="Best Action Fixed-α (sample/1)"),
        Line2D([0], [0], color=C_ACT_M1, lw=1.6, ls="-.", marker="D", ms=4.5, label="Best Action Fixed-α (mean/1)"),
        Line2D([0], [0], color=C_ACT_BAD, lw=2.1, ls=":", marker="X", ms=6.0, label="Collapsing Action target_kl head"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )
    fig.suptitle(
        "Ruler 2 — Fixed-300k Stability Without Early Stopping & Root Cause of Action Adaptive Collapse\n"
        "Top: 50k → 300k Trajectories (All 6 Tasks)   |   Bottom: action_prior Overfitting & KL-Spike Dual Ratchet",
        fontsize=13.0,
        fontweight="bold",
        y=1.015,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_learning_curves.png")


# ---------------------------------------------------------------------------
# Figure 3: OOD Critic Exploitation Evidence & R2 Sampling Manifold Drift
# ---------------------------------------------------------------------------
def plot_fig3_ood_diagnostics(run_root: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(16.0, 12.2))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.90], hspace=0.46, wspace=0.35)

    sweet_tag = {
        "cube-double-play-s0": "0p3",
        "puzzle-3x3-play-s0": "0p3",
        "puzzle-4x4-play-s0": "0p1",
        "antmaze-large-navigate-s0": "1p0",
        "scene-noisy-s0": "0p3",
        "scene-play-s0": "0p3",
    }

    r2_rtm = []
    gap_m1_s1 = []

    for idx, (case, title, subtitle) in enumerate(CASES):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c * 2 : (c + 1) * 2])
        s = load_summary(run_root, case)
        sh = s["shared_tail_metrics"]
        heads = s["heads"]

        lx = [heads[f"lat_fix_{t}"]["tail_metrics_excluding_nonfinite"]["rt_score_gap_val_tail_mean"] for t in FIXED_TAGS]
        ly = [heads[f"lat_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in FIXED_TAGS]
        ax_x = [heads[f"act_fix_{t}"]["tail_metrics_excluding_nonfinite"]["rt_score_gap_val_tail_mean"] for t in FIXED_TAGS]
        ax_y = [heads[f"act_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in FIXED_TAGS]

        ax.plot(lx, ly, "-o", color=C_LAT_S1, lw=2.2, ms=6.2, label="Latent fixed α (3.0 → 0.03)", zorder=5)
        ax.plot(ax_x, ax_y, "-s", color=C_ACT_S1, lw=2.2, ms=6.0, label="Action fixed α (3.0 → 0.03)", zorder=5)

        dgap = sh["data_rt_score_gap_val"]
        ax.axvline(dgap, color="#2ecc71", lw=1.6, ls="--", zorder=2)

        ax.annotate(
            "0.03",
            xy=(ax_x[0], ax_y[0]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            color=C_ACT_S1,
            fontweight="bold",
        )
        lat03_offset = (0, 8) if case == "antmaze-large-navigate-s0" else (4, 6)
        ax.annotate(
            "0.03",
            xy=(lx[0], ly[0]),
            xytext=lat03_offset,
            textcoords="offset points",
            ha="center" if case == "antmaze-large-navigate-s0" else "left",
            fontsize=8.2,
            color=C_LAT_S1,
            fontweight="bold",
        )
        li_pk = int(np.argmax(ly))
        if li_pk != 0:
            ax.annotate(
                f"α={FIXED_ALPHAS[li_pk]:g}",
                xy=(lx[li_pk], ly[li_pk]),
                xytext=(4, 7) if case == "puzzle-4x4-play-s0" else (5, 4),
                textcoords="offset points",
                fontsize=7.8,
                color=C_LAT_S1,
            )
        ai_pk = int(np.argmax(ax_y))
        if ai_pk != 0:
            ax.annotate(
                f"α={FIXED_ALPHAS[ai_pk]:g}",
                xy=(ax_x[ai_pk], ax_y[ai_pk]),
                xytext=(5, -11 if abs(ax_y[ai_pk] - ly[li_pk]) < 12 else 4),
                textcoords="offset points",
                fontsize=7.8,
                color=C_ACT_S1,
            )

        pl_s8 = s["prior_latent_eval_overall_success"]["sample/8"] * 100
        badge = f"critic AUC={sh['critic_auc_100_val']:.3f}\nprior_lat s/8={pl_s8:.1f}%\ndata rt_gap={dgap:.3f}"
        ax.text(
            0.97,
            0.96,
            badge,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.9,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.90),
        )

        ax.set_title(f"{title}  ({subtitle})")
        ymax = max(max(ly), max(ax_y), 45)
        ax.set_ylim(-5, min(108, ymax + 16))
        xmax = max(max(lx), max(ax_x))
        ax.set_xlim(min(-0.08, dgap - 0.05), xmax * 1.13)
        if c == 0:
            ax.set_ylabel("Real 300k sample/1 Success (%)")
        if r == 1:
            ax.set_xlabel("Off-Manifold Score Illusion: rt_score_gap_val (E→D drop)")

        st = sweet_tag[case]
        ltm = heads[f"lat_fix_{st}"]["tail_metrics_excluding_nonfinite"]
        atm = heads[f"act_fix_{st}"]["tail_metrics_excluding_nonfinite"]
        r2_rtm.append(
            (
                title,
                st.replace("p", "."),
                ltm["rt_mse_val_tail_mean"],
                ltm["sample_rt_mse_val_tail_mean"],
                atm["rt_mse_val_tail_mean"],
                atm["sample_rt_mse_val_tail_mean"],
            )
        )
        best_l = max(
            [h for h in heads.values() if h["output_space"] == "latent"],
            key=lambda h: max(h["eval_overall_success"]["sample/1"], h["eval_overall_success"]["mean/1"]),
        )
        best_a = max(
            [h for h in heads.values() if h["output_space"] == "action"],
            key=lambda h: max(h["eval_overall_success"]["sample/1"], h["eval_overall_success"]["mean/1"]),
        )
        gap_m1_s1.append(
            (
                title,
                (best_l["eval_overall_success"]["mean/1"] - best_l["eval_overall_success"]["sample/1"]) * 100,
                (best_a["eval_overall_success"]["mean/1"] - best_a["eval_overall_success"]["sample/1"]) * 100,
                best_l["name"],
                best_a["name"],
            )
        )

    ax_bl = fig.add_subplot(gs[2, 0:3])
    x = np.arange(len(CASES))
    w = 0.20
    lm = [v[2] for v in r2_rtm]
    ls = [v[3] for v in r2_rtm]
    am = [v[4] for v in r2_rtm]
    as_ = [v[5] for v in r2_rtm]
    ax_bl.bar(x - 1.5 * w, lm, width=w, color=C_LAT_M1, label="Latent mean rt_mse")
    ax_bl.bar(x - 0.5 * w, ls, width=w, color=C_LAT_S1, label="Latent sample rt_mse")
    ax_bl.bar(x + 0.5 * w, am, width=w, color=C_ACT_M1, label="Action mean rt_mse")
    ax_bl.bar(x + 1.5 * w, as_, width=w, color=C_ACT_S1, label="Action sample rt_mse")
    for xi, am_v, as_v in zip(x, am, as_):
        ratio = as_v / max(am_v, 1e-6)
        ax_bl.text(xi + 1.5 * w, as_v + 0.015, f"{ratio:.1f}×", ha="center", va="bottom", fontsize=8.0, color=C_ACT_S1, fontweight="bold")
    short_names = [f"{v[0].replace('-large-nav', '').replace('-play', '').replace('-noisy', '-n')}\n(α={v[1]})" for v in r2_rtm]
    ax_bl.set_xticks(x)
    ax_bl.set_xticklabels(short_names, fontsize=8.5)
    ax_bl.set_ylabel("Relative E→D Manifold Drift (rt_mse)")
    ax_bl.set_ylim(0, max(as_) * 1.18)
    ax_bl.set_title("R2: Sampling Knocks Action Off-Manifold (2.7–7.7×)", fontsize=10.5)
    ax_bl.legend(loc="upper left", fontsize=8.0, ncol=2, frameon=True, facecolor="white")

    ax_br = fig.add_subplot(gs[2, 3:6])
    w2 = 0.34
    lg = [v[1] for v in gap_m1_s1]
    ag = [v[2] for v in gap_m1_s1]
    ax_br.bar(x - w2 / 2, lg, width=w2, color=C_LAT_S1, alpha=0.88, label="Latent best head (mean/1 − sample/1)")
    ax_br.bar(x + w2 / 2, ag, width=w2, color=C_ACT_S1, alpha=0.88, label="Action best head (mean/1 − sample/1)")
    ax_br.axhline(0, color="#333333", lw=1.0)
    for xi, lv, av in zip(x, lg, ag):
        ax_br.text(xi - w2 / 2, lv + (1.0 if lv >= 0 else -1.5), f"{lv:+.1f}", ha="center", va="bottom" if lv >= 0 else "top", fontsize=7.9, color=C_LAT_S1)
        ax_br.text(xi + w2 / 2, av + (1.0 if av >= 0 else -1.5), f"{av:+.1f}", ha="center", va="bottom" if av >= 0 else "top", fontsize=8.1, color=C_ACT_S1, fontweight="bold")
    short_names2 = [t.replace("-large-nav", "\nlarge-nav").replace("-play", "\nplay").replace("-noisy", "\nnoisy") for _, t, _ in CASES]
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(short_names2, fontsize=8.5)
    ax_br.set_ylabel("mean/1 − sample/1 Gap (pp)")
    ax_br.set_ylim(-10, max(ag) + 15)
    ax_br.set_title("Consequence: Large Action Sampling Penalty (mean/1 − sample/1)", fontsize=10.5)
    ax_br.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    legend_handles = [
        Line2D([0], [0], color=C_LAT_S1, lw=2.2, marker="o", ms=6, label="Latent fixed-α trajectory (3.0 → 0.03)"),
        Line2D([0], [0], color=C_ACT_S1, lw=2.2, marker="s", ms=6, label="Action fixed-α trajectory (3.0 → 0.03)"),
        Line2D([0], [0], color="#2ecc71", lw=1.6, ls="--", label="Data baseline rt_score_gap"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )
    fig.suptitle(
        "Ruler 3 — OOD Critic Exploitation Evidence & R2 Sampling Manifold Drift (Stage 1, seed=0)\n"
        "Top: Off-Manifold Score Illusion vs Real Success (Healthy Shared Critic)   |   Bottom: Mean vs Sampled Manifold Drift",
        fontsize=13.0,
        fontweight="bold",
        y=1.015,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_ood_diagnostics.png")


# ---------------------------------------------------------------------------
# Figure 4: Prior Expressivity vs Critic Guidance Net Gain + Gradient Ratio r
# ---------------------------------------------------------------------------
def plot_fig4_prior_decomp(run_root: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(15.8, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.40, wspace=0.25)

    x = np.arange(len(CASES))
    w = 0.34
    short_names = [t.replace("-large-nav", "\nlarge-nav").replace("-play", "\nplay").replace("-noisy", "\nnoisy") for _, t, _ in CASES]

    summaries = [load_summary(run_root, c) for c, _, _ in CASES]

    for col_i, mode in enumerate(["sample/1", "mean/1"]):
        ax = fig.add_subplot(gs[0, col_i])
        pl_base, pa_base, l_gain, a_gain = [], [], [], []
        for s in summaries:
            pl = s["prior_latent_eval_overall_success"][mode] * 100
            pa = s["prior_action_eval_overall_success"][mode] * 100
            bl = max(h["eval_overall_success"][mode] for h in s["heads"].values() if h["output_space"] == "latent") * 100
            ba = max(h["eval_overall_success"][mode] for h in s["heads"].values() if h["output_space"] == "action") * 100
            pl_base.append(pl)
            pa_base.append(pa)
            l_gain.append(max(0.0, bl - pl))
            a_gain.append(max(0.0, ba - pa))

        ax.bar(x - w / 2, pl_base, width=w, color="#0d3b66", hatch="///", edgecolor="white", label="Latent Prior BC base")
        ax.bar(x - w / 2, l_gain, bottom=pl_base, width=w, color=C_LAT_S1, alpha=0.88, label="Latent Net Critic Gain")
        ax.bar(x + w / 2, pa_base, width=w, color="#8c2d04", hatch="///", edgecolor="white", label="Action Prior BC base")
        ax.bar(x + w / 2, a_gain, bottom=pa_base, width=w, color=C_ACT_S1, alpha=0.88, label="Action Net Critic Gain")

        for xi, pb, lg, ab, ag in zip(x, pl_base, l_gain, pa_base, a_gain):
            ax.text(xi - w / 2, pb + lg + 1.5, f"{pb + lg:.1f}", ha="center", va="bottom", fontsize=8.1, color=C_LAT_S1, fontweight="bold")
            ax.text(xi + w / 2, ab + ag + 1.5, f"{ab + ag:.1f}", ha="center", va="bottom", fontsize=8.1, color=C_ACT_S1, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8.8)
        ax.set_ylim(0, 114)
        ax.set_ylabel("300k Overall Success (%)")
        ax.set_title(
            f"Best Head Decomposition ({mode}): Prior Base + Net Critic Gain\n"
            + ("Latent wins 5/6 under training-consistent sampling" if mode == "sample/1" else "Action rebounds to 3/6 when sampling jitter is removed"),
            fontsize=10.5,
        )
        if col_i == 0:
            ax.legend(loc="upper right", fontsize=8.0, ncol=1, frameon=True, facecolor="white", framealpha=0.92)

    ax_bl = fig.add_subplot(gs[1, 0])
    pl_s8 = [s["prior_latent_eval_overall_success"]["sample/8"] * 100 for s in summaries]
    pa_s8 = [s["prior_action_eval_overall_success"]["sample/8"] * 100 for s in summaries]
    ax_bl.bar(x - w / 2, pl_s8, width=w, color=C_LAT_S1, alpha=0.90, label="prior_latent:sample/8 (critic-reranked)")
    ax_bl.bar(x + w / 2, pa_s8, width=w, color=C_ACT_S1, alpha=0.90, label="prior_action:sample/8 (critic-reranked)")
    for xi, lv, av in zip(x, pl_s8, pa_s8):
        ax_bl.text(xi - w / 2, lv + 1.2, f"{lv:.1f}%", ha="center", va="bottom", fontsize=8.2, color=C_LAT_S1, fontweight="bold")
        ax_bl.text(xi + w / 2, av + 1.2, f"{av:.1f}%", ha="center", va="bottom", fontsize=8.2, color=C_ACT_S1, fontweight="bold")
    ax_bl.set_xticks(x)
    ax_bl.set_xticklabels(short_names, fontsize=8.8)
    ax_bl.set_ylim(0, 82)
    ax_bl.set_ylabel("300k Prior sample/8 Success (%)")
    ax_bl.set_title("Multi-Modal Candidate Quality: prior_latent Dominates 6/6 Tasks", fontsize=10.6)
    ax_bl.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    ax_br = fig.add_subplot(gs[1, 1])
    manip_lat_r, manip_act_r = [], []
    ant_lat_r, ant_act_r = None, None
    for (case, _, _), s in zip(CASES, summaries):
        lr = [s["heads"][f"lat_fix_{t}"]["tail_metrics_excluding_nonfinite"]["q_to_alpha_bc_val_tail_mean"] for t in FIXED_TAGS]
        ar = [s["heads"][f"act_fix_{t}"]["tail_metrics_excluding_nonfinite"]["q_to_alpha_bc_val_tail_mean"] for t in FIXED_TAGS]
        if case == "antmaze-large-navigate-s0":
            ant_lat_r, ant_act_r = lr, ar
        else:
            manip_lat_r.append(lr)
            manip_act_r.append(ar)
    manip_lat_r = np.array(manip_lat_r)
    manip_act_r = np.array(manip_act_r)

    ax_br.plot(FIXED_ALPHAS, manip_lat_r.mean(axis=0), "-o", color=C_LAT_S1, lw=2.4, ms=6, label="Latent Manip (5-task mean & range)")
    ax_br.fill_between(FIXED_ALPHAS, manip_lat_r.min(axis=0), manip_lat_r.max(axis=0), color=C_LAT_S1, alpha=0.16)
    ax_br.plot(FIXED_ALPHAS, manip_act_r.mean(axis=0), "-s", color=C_ACT_S1, lw=2.4, ms=6, label="Action Manip (5-task mean & range)")
    ax_br.fill_between(FIXED_ALPHAS, manip_act_r.min(axis=0), manip_act_r.max(axis=0), color=C_ACT_S1, alpha=0.16)
    ax_br.plot(FIXED_ALPHAS, ant_lat_r, "--^", color=C_LAT_ADP, lw=1.7, ms=5, label="Latent antmaze")
    ax_br.plot(FIXED_ALPHAS, ant_act_r, "--D", color="#a04000", lw=1.7, ms=5, label="Action antmaze")
    ax_br.axhline(0.1, color=C_GRAY, lw=1.1, ls=":")
    ax_br.text(0.032, 0.072, "Critic gradient crushed (r < 0.1)", fontsize=8.0, color=C_GRAY)

    ax_br.set_xscale("log")
    ax_br.set_yscale("log")
    ax_br.set_xticks(FIXED_ALPHAS)
    ax_br.set_xticklabels(["0.03", "0.1", "0.3", "1.0", "3.0"])
    ax_br.set_ylim(0.004, 15)
    ax_br.set_xlabel(r"Fixed KL Weight $\alpha$ (log scale)")
    ax_br.set_ylabel(r"Effective Gradient Ratio $r = \|g_Q\| / (\alpha \|g_{\mathrm{KL}}\|)$")
    ax_br.set_title("Auxiliary Mechanism: Why Action Collapses Early at α ≥ 1.0", fontsize=10.6)
    ax_br.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white")

    fig.suptitle(
        "Ruler 4 — Prior Expressivity vs Critic Guidance Net Gain & Gradient Ratio Mechanism (Stage 1, seed=0)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_prior_decomp.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=REPO_ROOT / "runs",
        help="Parent directory containing the Stage 1 campaign folder.",
    )
    parser.add_argument(
        "--stage1-dir",
        type=str,
        default="cvae-latent-vs-action-20261224",
        help="Subdirectory name of Stage 1 runs under --runs-dir.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs/figures",
        help="Output directory for generated PNG figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_root = args.runs_dir / args.stage1_dir
    paths = [
        plot_fig1_fixed_alpha(run_root, args.out_dir),
        plot_fig2_learning_curves(run_root, args.out_dir),
        plot_fig3_ood_diagnostics(run_root, args.out_dir),
        plot_fig4_prior_decomp(run_root, args.out_dir),
    ]
    for p in paths:
        print(f"Saved: {p} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
