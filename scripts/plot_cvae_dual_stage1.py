"""Plot the 4 core CVAE Latent vs Direct-Action Stage 1 (seed=0, 6 tasks) figures.

Writes to `--out-dir` (default: `docs/figures/`):
  1. `cvae_lat_vs_act_fixed_alpha.png`
     - Top 2x3: Shared 100x fixed-alpha curves (sample/1 & mean/1) across 6 tasks.
     - Bottom 1x4: Shared 5-point target_kl sweeps on the 4 expanded tasks
       (marking diverged Action heads).
  2. `cvae_lat_vs_act_learning_curves.png`
     - Top 2x3: 50k -> 300k sample/1 evaluation trajectories without early stopping.
     - Bottom 1x2: Mechanism panels — (left) prior/nll vs prior/kl overfitting gap;
       (right) pure-BC (alpha=3.0) validation KL median & max spikes.
  3. `cvae_lat_vs_act_ood_diagnostics.png`
     - Top 2x3: OOD critic exploitation trajectories (rt_score_gap_val vs sample/1
       along fixed-alpha 3.0 -> 0.03, with data baseline reference).
     - Bottom 1x2: Mean vs sampled E->D manifold drift (rt_mse) and sampling penalty.
  4. `cvae_lat_vs_act_prior_decomp.png`
     - Top 1x2: Prior BC base + Net Critic Guidance Gain stacked decomposition.
     - Bottom 1x2: prior_latent vs prior_action sample/8 quality and effective
       gradient ratio r = ||gQ|| / (alpha * ||gKL||).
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
    ("cube-double-play-s0", "cube-double-play"),
    ("puzzle-3x3-play-s0", "puzzle-3x3-play"),
    ("puzzle-4x4-play-s0", "puzzle-4x4-play"),
    ("antmaze-large-navigate-s0", "antmaze-large-nav (exec=1)"),
    ("scene-noisy-s0", "scene-noisy"),
    ("scene-play-s0", "scene-play"),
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
# Figure 1: Shared 100x Fixed-alpha Grid + Shared 5-Point target_kl Sweeps
# ---------------------------------------------------------------------------
def plot_fig1_fixed_alpha(run_root: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(15.6, 11.8))
    gs = fig.add_gridspec(
        3, 12, height_ratios=[1.0, 1.0, 0.94], hspace=0.44, wspace=0.52
    )

    # Top 2x3: Shared 100x Fixed-alpha
    for idx, (case, title) in enumerate(CASES):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c * 4 : (c + 1) * 4])
        s = load_summary(run_root, case)
        heads = s["heads"]

        lat_s1 = [heads[f"lat_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in FIXED_TAGS]
        lat_m1 = [heads[f"lat_fix_{t}"]["eval_overall_success"]["mean/1"] * 100 for t in FIXED_TAGS]
        act_s1 = [heads[f"act_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in FIXED_TAGS]
        act_m1 = [heads[f"act_fix_{t}"]["eval_overall_success"]["mean/1"] * 100 for t in FIXED_TAGS]

        ax.plot(FIXED_ALPHAS, lat_s1, "-o", color=C_LAT_S1, lw=2.3, ms=5.8, zorder=5)
        ax.fill_between(FIXED_ALPHAS, 0, lat_s1, color=C_LAT_S1, alpha=0.07, zorder=1)
        ax.plot(FIXED_ALPHAS, lat_m1, "--^", color=C_LAT_M1, lw=1.7, ms=4.8, zorder=4)
        ax.plot(FIXED_ALPHAS, act_s1, "-s", color=C_ACT_S1, lw=2.3, ms=5.6, zorder=5)
        ax.fill_between(FIXED_ALPHAS, 0, act_s1, color=C_ACT_S1, alpha=0.06, zorder=1)
        ax.plot(FIXED_ALPHAS, act_m1, "--D", color=C_ACT_M1, lw=1.7, ms=4.6, zorder=4)

        ax.set_xscale("log")
        ax.set_xticks(FIXED_ALPHAS)
        ax.set_xticklabels(["0.03", "0.1", "0.3", "1.0", "3.0"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(0.022, 4.2)
        ax.set_ylim(-3, 105)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, pad=6)
        if c == 0:
            ax.set_ylabel("Success Rate (%)")
        if r == 1:
            ax.set_xlabel(r"Fixed KL Weight $\alpha$ (log scale)")

    # Bottom 1x4: Shared 5-point target_kl sweeps
    for idx, (case, title, tks, l_heads, a_heads) in enumerate(TK_SWEEPS):
        ax = fig.add_subplot(gs[2, idx * 3 : (idx + 1) * 3])
        s = load_summary(run_root, case)
        heads = s["heads"]

        ls1 = [heads[h]["eval_overall_success"]["sample/1"] * 100 for h in l_heads]
        lm1 = [heads[h]["eval_overall_success"]["mean/1"] * 100 for h in l_heads]
        as1 = [heads[h]["eval_overall_success"]["sample/1"] * 100 for h in a_heads]
        am1 = [heads[h]["eval_overall_success"]["mean/1"] * 100 for h in a_heads]
        adiv = [heads[h]["diverged"] for h in a_heads]

        ax.plot(tks, ls1, "-o", color=C_LAT_S1, lw=2.2, ms=5.4, zorder=5)
        ax.plot(tks, lm1, "--^", color=C_LAT_M1, lw=1.6, ms=4.5, zorder=4)
        ax.plot(tks, as1, "-s", color=C_ACT_S1, lw=2.2, ms=5.2, zorder=5)
        ax.plot(tks, am1, "--D", color=C_ACT_M1, lw=1.6, ms=4.3, zorder=4)

        for xk, yk, dv in zip(tks, as1, adiv):
            if dv:
                ax.scatter([xk], [yk + 2.5], marker="X", s=90, color=C_ACT_BAD, zorder=8)

        ax.set_xscale("log")
        ax.set_xticks(tks)
        ax.set_xticklabels([f"{v:g}" for v in tks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_ylim(-3, 105)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, fontsize=10.6, pad=6)
        ax.set_xlabel("target_kl (per dim, log scale)")
        if idx == 0:
            ax.set_ylabel("Success Rate (%)")

    legend_handles = [
        Line2D([0], [0], color=C_LAT_S1, lw=2.3, marker="o", ms=5.8, label="Latent sample/1"),
        Line2D([0], [0], color=C_LAT_M1, lw=1.7, ls="--", marker="^", ms=5.0, label="Latent mean/1"),
        Line2D([0], [0], color=C_ACT_S1, lw=2.3, marker="s", ms=5.6, label="Action sample/1"),
        Line2D([0], [0], color=C_ACT_M1, lw=1.7, ls="--", marker="D", ms=4.8, label="Action mean/1"),
        Line2D([0], [0], color="none", marker="X", ms=8, mfc=C_ACT_BAD, mec=C_ACT_BAD, label="Action diverged (α > 1e19)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.962),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )
    fig.suptitle(
        "CVAE Latent vs. Direct-Action Regularization Sensitivity (300k, seed=0)\n"
        "Top: Shared 100× Fixed-α Grid (6 Tasks)  |  Bottom: Shared 5-Point target_kl Sweep (4 Tasks)",
        fontsize=12.6,
        fontweight="bold",
        y=1.012,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_fixed_alpha.png")


# ---------------------------------------------------------------------------
# Figure 2: 50k -> 300k Learning Curves (sample/1) + Action Prior Overfitting
# ---------------------------------------------------------------------------
def plot_fig2_learning_curves(run_root: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(15.6, 11.8))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.94], hspace=0.46, wspace=0.34)

    collapse_head = {
        "cube-double-play-s0": "act_adapt_lo",
        "puzzle-3x3-play-s0": "act_adapt_lo",
        "puzzle-4x4-play-s0": "act_adapt_lo",
        "antmaze-large-navigate-s0": "act_tk_0p15",
        "scene-noisy-s0": "act_tk_0p15",
        "scene-play-s0": "act_adapt_lo",
    }

    overfit_gaps = {}
    kl_stats = {}

    for idx, (case, title) in enumerate(CASES):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c * 2 : (c + 1) * 2])
        s = load_summary(run_root, case)
        heads = s["heads"]
        step_res = load_step_results(run_root, case)

        best_lat_fix = max(
            [f"lat_fix_{t}" for t in FIXED_TAGS],
            key=lambda h: heads[h]["eval_overall_success"]["sample/1"],
        )
        best_lat_adp = max(
            [h for h in heads if h.startswith("lat_") and not h.startswith("lat_fix_")],
            key=lambda h: heads[h]["eval_overall_success"]["sample/1"],
        )
        best_act_fix = max(
            [f"act_fix_{t}" for t in FIXED_TAGS],
            key=lambda h: heads[h]["eval_overall_success"]["sample/1"],
        )
        ch_name = collapse_head[case]

        def curve(hname):
            src = heads[hname]["source"]
            return [mode_pct(step_res[k], src, "sample/1") for k in STEPS]

        y_lat_fix = curve(best_lat_fix)
        y_lat_adp = curve(best_lat_adp)
        y_act_fix = curve(best_act_fix)
        y_act_col = curve(ch_name)

        ax.plot(STEPS, y_lat_fix, "-o", color=C_LAT_S1, lw=2.3, ms=5.2, zorder=5)
        ax.plot(STEPS, y_lat_adp, "--^", color=C_LAT_ADP, lw=1.9, ms=4.8, zorder=4)
        ax.plot(STEPS, y_act_fix, "-s", color=C_ACT_S1, lw=2.2, ms=5.0, zorder=4)
        ax.plot(STEPS, y_act_col, ":X", color=C_ACT_BAD, lw=2.2, ms=5.8, zorder=6)

        ax.set_xticks(STEPS)
        ax.set_xticklabels([f"{k}k" for k in STEPS])
        ax.set_xlim(42, 308)
        ax.set_ylim(-3, 105)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, pad=6)
        if c == 0:
            ax.set_ylabel("Success Rate (%) — sample/1")
        if r == 1:
            ax.set_xlabel("Training Step")

        rows = load_metrics_rows(run_root, case)
        by_st = {r_["step"]: r_ for r_ in rows}
        short_key = title.replace(" (exec=1)", "")
        overfit_gaps[short_key] = {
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
        kl_stats[short_key] = (
            statistics.median(lat_kv),
            max(lat_kv_late),
            statistics.median(act_kv),
            max(act_kv_late),
        )

    short_keys = [t.replace(" (exec=1)", "") for _, t in CASES]
    ax_bl = fig.add_subplot(gs[2, 0:3])
    task_colors = ["#d95f02", "#e67e22", "#c0392b", "#8e44ad", "#b7950b", "#d35400"]
    for sk, tc in zip(short_keys, task_colors):
        ax_bl.plot(STEPS, overfit_gaps[sk]["act"], "-o", color=tc, lw=1.8, ms=4.2, label=f"Action: {sk}")
    lat_all = np.array([overfit_gaps[sk]["lat"] for sk in short_keys])
    ax_bl.plot(STEPS, lat_all.mean(axis=0), "-s", color=C_LAT_S1, lw=2.5, ms=5.2, label="Latent (6-task mean & min–max)")
    ax_bl.fill_between(STEPS, lat_all.min(axis=0), lat_all.max(axis=0), color=C_LAT_S1, alpha=0.18)
    ax_bl.axhline(0, color="#444444", lw=0.9, ls="-")
    ax_bl.set_xticks(STEPS)
    ax_bl.set_xticklabels([f"{k}k" for k in STEPS])
    ax_bl.set_ylim(-0.10, 3.05)
    ax_bl.set_xlabel("Training Step")
    ax_bl.set_ylabel("Val − Train Loss Gap (nats/dim)")
    ax_bl.set_title("Prior Overfitting Gap Over Training", fontsize=10.8, pad=6)
    ax_bl.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True, facecolor="white", framealpha=0.94)

    ax_br = fig.add_subplot(gs[2, 3:6])
    x = np.arange(len(CASES))
    w = 0.34
    short_names = [sk.replace("-large-nav", "\nlarge-nav").replace("-play", "\nplay").replace("-noisy", "\nnoisy") for sk in short_keys]
    lat_med = [kl_stats[sk][0] for sk in short_keys]
    lat_max = [kl_stats[sk][1] for sk in short_keys]
    act_med = [kl_stats[sk][2] for sk in short_keys]
    act_max = [kl_stats[sk][3] for sk in short_keys]

    ax_br.bar(x - w / 2, lat_med, width=w, color=C_LAT_S1, alpha=0.88, label="Latent α=3.0 median kl_val")
    ax_br.bar(x + w / 2, act_med, width=w, color=C_ACT_S1, alpha=0.88, label="Action α=3.0 median kl_val")
    ax_br.scatter(x - w / 2, lat_max, marker="^", s=52, color="#0d3b66", zorder=6, label="Latent max spike (150–300k)")
    ax_br.scatter(x + w / 2, act_max, marker="*", s=110, color=C_ACT_BAD, zorder=7, label="Action max spike (150–300k)")
    for xi, amed, amax in zip(x, act_med, act_max):
        ax_br.plot([xi + w / 2, xi + w / 2], [amed, amax], color=C_ACT_BAD, lw=1.2, ls=":", zorder=5)
        if amax >= 5.0:
            ax_br.text(xi + w / 2, amax * 1.22, f"{amax:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_ACT_BAD, fontweight="bold")
    ax_br.set_yscale("log")
    ax_br.set_ylim(0.002, 220)
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(short_names, fontsize=8.6)
    ax_br.set_ylabel("Validation KL at α = 3.0 (log)")
    ax_br.set_title("Pure-BC Validation KL Floor & Late Spikes", fontsize=10.8, pad=6)
    ax_br.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)

    legend_handles = [
        Line2D([0], [0], color=C_LAT_S1, lw=2.3, marker="o", ms=5.5, label="Latent Best Fixed α (sample/1)"),
        Line2D([0], [0], color=C_LAT_ADP, lw=1.9, ls="--", marker="^", ms=5.0, label="Latent Best Adaptive target_kl (sample/1)"),
        Line2D([0], [0], color=C_ACT_S1, lw=2.2, marker="s", ms=5.2, label="Action Best Fixed α (sample/1)"),
        Line2D([0], [0], color=C_ACT_BAD, lw=2.2, ls=":", marker="X", ms=6.0, label="Action Collapsing Adaptive target_kl (sample/1)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.962),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )
    fig.suptitle(
        "Fixed-300k Training Stability & Action Prior Overfitting (seed=0)",
        fontsize=12.8,
        fontweight="bold",
        y=1.005,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_learning_curves.png")


# ---------------------------------------------------------------------------
# Figure 3: OOD Critic Exploitation & Action Sampling Manifold Drift
# ---------------------------------------------------------------------------
def plot_fig3_ood_diagnostics(run_root: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(15.6, 11.6))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.90], hspace=0.46, wspace=0.34)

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

    for idx, (case, title) in enumerate(CASES):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c * 2 : (c + 1) * 2])
        s = load_summary(run_root, case)
        sh = s["shared_tail_metrics"]
        heads = s["heads"]

        lx = [heads[f"lat_fix_{t}"]["tail_metrics_excluding_nonfinite"]["rt_score_gap_val_tail_mean"] for t in FIXED_TAGS]
        ly = [heads[f"lat_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in FIXED_TAGS]
        ax_x = [heads[f"act_fix_{t}"]["tail_metrics_excluding_nonfinite"]["rt_score_gap_val_tail_mean"] for t in FIXED_TAGS]
        ax_y = [heads[f"act_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in FIXED_TAGS]

        ax.plot(lx, ly, "-o", color=C_LAT_S1, lw=2.2, ms=6.0, zorder=5)
        ax.plot(ax_x, ax_y, "-s", color=C_ACT_S1, lw=2.2, ms=5.8, zorder=5)

        dgap = sh["data_rt_score_gap_val"]
        ax.axvline(dgap, color="#2ecc71", lw=1.5, ls="--", zorder=2)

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
        lat03_offset = (6, 4) if case == "antmaze-large-navigate-s0" else (4, 6)
        ax.annotate(
            "0.03",
            xy=(lx[0], ly[0]),
            xytext=lat03_offset,
            textcoords="offset points",
            ha="left",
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
            ai_off = (
                (6, -11)
                if case == "puzzle-3x3-play-s0"
                else (5, -11 if abs(ax_y[ai_pk] - ly[li_pk]) < 12 else 4)
            )
            ax.annotate(
                f"α={FIXED_ALPHAS[ai_pk]:g}",
                xy=(ax_x[ai_pk], ax_y[ai_pk]),
                xytext=ai_off,
                textcoords="offset points",
                fontsize=7.8,
                color=C_ACT_S1,
            )

        ax.set_title(title, pad=6)
        ax.set_ylim(-4, 105)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        xmax = max(max(lx), max(ax_x))
        ax.set_xlim(min(-0.08, dgap - 0.05), xmax * 1.13)
        if c == 0:
            ax.set_ylabel("Success Rate (%) — sample/1")
        if r == 1:
            ax.set_xlabel("Off-Manifold Score Illusion (rt_score_gap_val)")

        short_key = title.replace(" (exec=1)", "")
        st = sweet_tag[case]
        ltm = heads[f"lat_fix_{st}"]["tail_metrics_excluding_nonfinite"]
        atm = heads[f"act_fix_{st}"]["tail_metrics_excluding_nonfinite"]
        r2_rtm.append(
            (
                short_key,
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
                short_key,
                (best_l["eval_overall_success"]["mean/1"] - best_l["eval_overall_success"]["sample/1"]) * 100,
                (best_a["eval_overall_success"]["mean/1"] - best_a["eval_overall_success"]["sample/1"]) * 100,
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
    ax_bl.set_ylabel("Relative E→D Drift (rt_mse)")
    ax_bl.set_ylim(0, max(as_) * 1.18)
    ax_bl.set_title("Mean vs. Sampled E→D Manifold Drift", fontsize=10.6, pad=6)
    ax_bl.legend(loc="upper left", fontsize=8.0, ncol=2, frameon=True, facecolor="white", framealpha=0.94)

    ax_br = fig.add_subplot(gs[2, 3:6])
    w2 = 0.34
    lg = [v[1] for v in gap_m1_s1]
    ag = [v[2] for v in gap_m1_s1]
    ax_br.bar(x - w2 / 2, lg, width=w2, color=C_LAT_S1, alpha=0.88, label="Latent best head")
    ax_br.bar(x + w2 / 2, ag, width=w2, color=C_ACT_S1, alpha=0.88, label="Action best head")
    ax_br.axhline(0, color="#333333", lw=1.0)
    for xi, lv, av in zip(x, lg, ag):
        ax_br.text(xi - w2 / 2, lv + (1.0 if lv >= 0 else -1.5), f"{lv:+.1f}", ha="center", va="bottom" if lv >= 0 else "top", fontsize=7.9, color=C_LAT_S1)
        ax_br.text(xi + w2 / 2, av + (1.0 if av >= 0 else -1.5), f"{av:+.1f}", ha="center", va="bottom" if av >= 0 else "top", fontsize=8.1, color=C_ACT_S1, fontweight="bold")
    short_names2 = [v[0].replace("-large-nav", "\nlarge-nav").replace("-play", "\nplay").replace("-noisy", "\nnoisy") for v in gap_m1_s1]
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(short_names2, fontsize=8.5)
    ax_br.set_ylabel("mean/1 − sample/1 Gap (pp)")
    ax_br.set_ylim(-10, max(ag) + 14)
    ax_br.set_title("Sampling Penalty (mean/1 − sample/1)", fontsize=10.6, pad=6)
    ax_br.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94)

    legend_handles = [
        Line2D([0], [0], color=C_LAT_S1, lw=2.2, marker="o", ms=5.8, label="Latent fixed-α trajectory (3.0 → 0.03)"),
        Line2D([0], [0], color=C_ACT_S1, lw=2.2, marker="s", ms=5.6, label="Action fixed-α trajectory (3.0 → 0.03)"),
        Line2D([0], [0], color="#2ecc71", lw=1.5, ls="--", label="Data baseline rt_score_gap"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.962),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )
    fig.suptitle(
        "OOD Critic Exploitation & Action Sampling Manifold Drift (300k, seed=0)",
        fontsize=12.8,
        fontweight="bold",
        y=1.005,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_ood_diagnostics.png")


# ---------------------------------------------------------------------------
# Figure 4: Prior Expressivity vs Critic Guidance Net Gain + Gradient Ratio r
# ---------------------------------------------------------------------------
def plot_fig4_prior_decomp(run_root: Path, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(15.4, 9.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.24)

    x = np.arange(len(CASES))
    w = 0.34
    short_keys = [t.replace(" (exec=1)", "") for _, t in CASES]
    short_names = [sk.replace("-large-nav", "\nlarge-nav").replace("-play", "\nplay").replace("-noisy", "\nnoisy") for sk in short_keys]

    summaries = [load_summary(run_root, c) for c, _ in CASES]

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
            ax.text(xi - w / 2, pb + lg + 1.5, f"{pb + lg:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_LAT_S1, fontweight="bold")
            ax.text(xi + w / 2, ab + ag + 1.5, f"{ab + ag:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_ACT_S1, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8.8)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(f"Best Actor Decomposition — {mode}", fontsize=10.8, pad=6)
        if col_i == 0:
            ax.legend(loc="upper right", fontsize=8.0, ncol=1, frameon=True, facecolor="white", framealpha=0.94)

    ax_bl = fig.add_subplot(gs[1, 0])
    pl_s8 = [s["prior_latent_eval_overall_success"]["sample/8"] * 100 for s in summaries]
    pa_s8 = [s["prior_action_eval_overall_success"]["sample/8"] * 100 for s in summaries]
    ax_bl.bar(x - w / 2, pl_s8, width=w, color=C_LAT_S1, alpha=0.90, label="prior_latent:sample/8")
    ax_bl.bar(x + w / 2, pa_s8, width=w, color=C_ACT_S1, alpha=0.90, label="prior_action:sample/8")
    for xi, lv, av in zip(x, pl_s8, pa_s8):
        ax_bl.text(xi - w / 2, lv + 1.2, f"{lv:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_LAT_S1, fontweight="bold")
        ax_bl.text(xi + w / 2, av + 1.2, f"{av:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_ACT_S1, fontweight="bold")
    ax_bl.set_xticks(x)
    ax_bl.set_xticklabels(short_names, fontsize=8.8)
    ax_bl.set_ylim(0, 78)
    ax_bl.set_ylabel("Prior sample/8 Success (%)")
    ax_bl.set_title("Multi-Modal Prior Candidate Quality (sample/8)", fontsize=10.8, pad=6)
    ax_bl.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94)

    ax_br = fig.add_subplot(gs[1, 1])
    manip_lat_r, manip_act_r = [], []
    ant_lat_r, ant_act_r = None, None
    for (case, _), s in zip(CASES, summaries):
        lr = [s["heads"][f"lat_fix_{t}"]["tail_metrics_excluding_nonfinite"]["q_to_alpha_bc_val_tail_mean"] for t in FIXED_TAGS]
        ar = [s["heads"][f"act_fix_{t}"]["tail_metrics_excluding_nonfinite"]["q_to_alpha_bc_val_tail_mean"] for t in FIXED_TAGS]
        if case == "antmaze-large-navigate-s0":
            ant_lat_r, ant_act_r = lr, ar
        else:
            manip_lat_r.append(lr)
            manip_act_r.append(ar)
    manip_lat_r = np.array(manip_lat_r)
    manip_act_r = np.array(manip_act_r)

    ax_br.plot(FIXED_ALPHAS, manip_lat_r.mean(axis=0), "-o", color=C_LAT_S1, lw=2.3, ms=5.8, label="Latent manip (5-task mean & min–max)")
    ax_br.fill_between(FIXED_ALPHAS, manip_lat_r.min(axis=0), manip_lat_r.max(axis=0), color=C_LAT_S1, alpha=0.14)
    ax_br.plot(FIXED_ALPHAS, manip_act_r.mean(axis=0), "-s", color=C_ACT_S1, lw=2.3, ms=5.6, label="Action manip (5-task mean & min–max)")
    ax_br.fill_between(FIXED_ALPHAS, manip_act_r.min(axis=0), manip_act_r.max(axis=0), color=C_ACT_S1, alpha=0.14)
    ax_br.plot(FIXED_ALPHAS, ant_lat_r, "--^", color=C_LAT_ADP, lw=1.7, ms=4.8, label="Latent antmaze")
    ax_br.plot(FIXED_ALPHAS, ant_act_r, "--D", color="#a04000", lw=1.7, ms=4.6, label="Action antmaze")
    ax_br.axhline(0.1, color=C_GRAY, lw=1.1, ls=":", label="r = 0.1 reference")

    ax_br.set_xscale("log")
    ax_br.set_yscale("log")
    ax_br.set_xticks(FIXED_ALPHAS)
    ax_br.set_xticklabels(["0.03", "0.1", "0.3", "1.0", "3.0"])
    ax_br.set_ylim(0.004, 15)
    ax_br.set_xlabel(r"Fixed KL Weight $\alpha$ (log scale)")
    ax_br.set_ylabel(r"Effective Gradient Ratio $r = \|g_Q\| / (\alpha \|g_{\mathrm{KL}}\|)$")
    ax_br.set_title("Effective Actor Gradient Ratio Across α", fontsize=10.8, pad=6)
    ax_br.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle(
        "Prior Expressivity vs. Critic Guidance Gain (300k, seed=0)",
        fontsize=12.8,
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
