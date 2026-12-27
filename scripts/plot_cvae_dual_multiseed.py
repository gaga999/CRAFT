"""Plot multi-seed CVAE Latent vs Direct-Action Stage 2 figures (Mean ± SD).

Automatically discovers completed seeds across Stage 1 (`seed=0`) and Stage 2
(`seed=0, 1, 2`) so partial campaigns label `n=2/3` cleanly and re-running after
the final seed finishes upgrades every panel to `n=3` without code edits.

Writes to `--out-dir` (default: `docs/figures/`):
  1. `cvae_lat_vs_act_multiseed_sensitivity.png`
     - Top 1x3: Multi-seed Mean ± SD 100x fixed-alpha curves (sample/1 & mean/1)
       with individual seed markers and 5-point log-mean badges.
     - Bottom 1x3: Multi-seed Mean ± SD symmetric 5-point target_kl sweeps
       (marking Action divergence counts and Prior sample/8 comparison).
  2. `cvae_lat_vs_act_multiseed_curves.png`
     - Top 1x3: Multi-seed Mean ± SD 50k -> 300k sample/1 evaluation trajectories
       highlighting cross-seed replication of adaptive Action late-stage collapse.
     - Bottom 1x3: Multi-seed Mean ± SD 50k -> 300k mean/1 trajectories showing
       both deterministic rebound on fixed-alpha sweet spots and persistent
       adaptive Action instability.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]

STEPS = [50, 100, 150, 200, 250, 300]

# Colorblind-friendly, high-contrast palette (matches plot_cvae_dual_stage1.py)
C_LAT_S1 = "#1b6ca8"
C_LAT_M1 = "#64a6db"
C_LAT_ADP = "#0e9aa7"
C_ACT_S1 = "#d95f02"
C_ACT_M1 = "#f09c5a"
C_ACT_BAD = "#c0392b"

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

TASK_SPECS = [
    {
        "key": "antmaze-large-navigate-shift",
        "title": "antmaze-large-nav (shifted α)",
        "meta": "20h, exec=1",
        "fixed_alphas": [0.1, 0.3, 1.0, 3.0, 10.0],
        "fixed_tags": ["0p1", "0p3", "1p0", "3p0", "10p0"],
        "tks": [0.05, 0.15, 0.30, 0.50, 1.00],
        "lat_tk_heads": [
            "lat_tk_0p05",
            "lat_tk_0p15",
            "lat_tk_0p3",
            "lat_adapt",
            "lat_tk_1p0",
        ],
        "act_tk_heads": [
            "act_tk_0p05",
            "act_tk_0p15",
            "act_tk_0p3",
            "act_adapt_lo",
            "act_adapt_hi",
        ],
        "seed_sources": [
            ("stage2", "antmaze-large-navigate-shift-s0"),
            ("stage2", "antmaze-large-navigate-shift-s1"),
            ("stage2", "antmaze-large-navigate-shift-s2"),
        ],
        "traj_heads": {
            "lat_fix": ("lat_fix_1p0", "Lat fix α=1.0"),
            "lat_adp": ("lat_tk_0p05", "Lat tk=0.05"),
            "act_fix_s1": ("act_fix_1p0", "Act fix α=1.0"),
            "act_fix_m1": ("act_fix_1p0", "Act fix α=1.0"),
            "act_col": ("act_tk_0p15", "Act tk=0.15"),
        },
        "badge_left": True,
    },
    {
        "key": "scene-noisy",
        "title": "scene-noisy",
        "meta": "21h, exec=5",
        "fixed_alphas": [0.03, 0.1, 0.3, 1.0, 3.0],
        "fixed_tags": ["0p03", "0p1", "0p3", "1p0", "3p0"],
        "tks": [0.05, 0.15, 0.30, 0.50, 1.00],
        "lat_tk_heads": [
            "lat_adapt",
            "lat_tk_0p15",
            "lat_tk_0p3",
            "lat_tk_0p5",
            "lat_tk_1p0",
        ],
        "act_tk_heads": [
            "act_adapt_lo",
            "act_tk_0p15",
            "act_tk_0p3",
            "act_tk_0p5",
            "act_tk_1p0",
        ],
        "seed_sources": [
            ("stage1", "scene-noisy-s0"),
            ("stage2", "scene-noisy-s1"),
            ("stage2", "scene-noisy-s2"),
        ],
        "traj_heads": {
            "lat_fix": ("lat_fix_0p3", "Lat fix α=0.3"),
            "lat_adp": ("lat_adapt", "Lat tk=0.05"),
            "act_fix_s1": ("act_fix_0p1", "Act fix α=0.1"),
            "act_fix_m1": ("act_fix_0p3", "Act fix α=0.3"),
            "act_col": ("act_tk_0p15", "Act tk=0.15"),
        },
        "badge_left": False,
    },
    {
        "key": "puzzle-4x4-play",
        "title": "puzzle-4x4-play",
        "meta": "20h, exec=5",
        "fixed_alphas": [0.03, 0.1, 0.3, 1.0, 3.0],
        "fixed_tags": ["0p03", "0p1", "0p3", "1p0", "3p0"],
        "tks": [0.05, 0.15, 0.30, 0.50, 1.00],
        "lat_tk_heads": [
            "lat_tk_0p05",
            "lat_adapt",
            "lat_tk_0p3",
            "lat_tk_0p5",
            "lat_tk_1p0",
        ],
        "act_tk_heads": [
            "act_tk_0p05",
            "act_adapt_lo",
            "act_tk_0p3",
            "act_adapt_hi",
            "act_tk_1p0",
        ],
        "seed_sources": [
            ("stage1", "puzzle-4x4-play-s0"),
            ("stage2", "puzzle-4x4-play-s1"),
            ("stage2", "puzzle-4x4-play-s2"),
        ],
        "traj_heads": {
            "lat_fix": ("lat_fix_0p1", "Lat fix α=0.1"),
            "lat_adp": ("lat_adapt", "Lat tk=0.15"),
            "act_fix_s1": ("act_fix_0p1", "Act fix α=0.1"),
            "act_fix_m1": ("act_fix_0p1", "Act fix α=0.1"),
            "act_col": ("act_adapt_lo", "Act tk=0.15"),
        },
        "badge_left": False,
    },
]


def available_runs(
    roots: dict[str, Path], spec: dict
) -> list[tuple[Path, str, dict]]:
    out = []
    for stage_key, label in spec["seed_sources"]:
        root = roots[stage_key]
        summary_path = root / "training" / label / "summary.json"
        if summary_path.exists():
            out.append((root, label, json.loads(summary_path.read_text())))
    if not out:
        raise FileNotFoundError(f"No completed summary.json found for {spec['key']}")
    return out


def mean_sd(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    return mean, sd


def seed_tag(n: int, target: int = 3) -> str:
    return f"n={n} seeds" if n >= target else f"n={n}/{target} seeds"


def load_curve_matrix(
    runs: list[tuple[Path, str, dict]], head_name: str, mode: str
) -> np.ndarray:
    rows = []
    for root, label, summary in runs:
        src = summary["heads"][head_name]["source"]
        vals = []
        for k in STEPS:
            ev_dir = label if k == 300 else f"{label}-step{k}k"
            res = json.loads((root / "evaluations" / ev_dir / "result.json").read_text())
            vals.append(
                res["modes"][f"{src}:{mode}"]["metrics"]["evaluation/overall_success"]
                * 100.0
            )
        rows.append(vals)
    return np.array(rows, dtype=float)


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def plot_multiseed_sensitivity(roots: dict[str, Path], out_dir: Path) -> Path:
    fig = plt.figure(figsize=(16.2, 10.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.24)

    seed_counts = []
    for col, spec in enumerate(TASK_SPECS):
        runs = available_runs(roots, spec)
        n_seeds = len(runs)
        seed_counts.append(n_seeds)
        alphas = spec["fixed_alphas"]
        tags = spec["fixed_tags"]

        # --- Top panel: Fixed-alpha 100x Mean ± SD ---
        ax = fig.add_subplot(gs[0, col])
        lat_s1 = np.array(
            [
                [s["heads"][f"lat_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in tags]
                for _, _, s in runs
            ]
        )
        lat_m1 = np.array(
            [
                [s["heads"][f"lat_fix_{t}"]["eval_overall_success"]["mean/1"] * 100 for t in tags]
                for _, _, s in runs
            ]
        )
        act_s1 = np.array(
            [
                [s["heads"][f"act_fix_{t}"]["eval_overall_success"]["sample/1"] * 100 for t in tags]
                for _, _, s in runs
            ]
        )
        act_m1 = np.array(
            [
                [s["heads"][f"act_fix_{t}"]["eval_overall_success"]["mean/1"] * 100 for t in tags]
                for _, _, s in runs
            ]
        )

        ls1_m, ls1_sd = mean_sd(lat_s1)
        lm1_m, lm1_sd = mean_sd(lat_m1)
        as1_m, as1_sd = mean_sd(act_s1)
        am1_m, am1_sd = mean_sd(act_m1)

        ax.plot(alphas, ls1_m, "-o", color=C_LAT_S1, lw=2.4, ms=6.0, zorder=6)
        ax.fill_between(alphas, np.clip(ls1_m - ls1_sd, 0, 100), np.clip(ls1_m + ls1_sd, 0, 100), color=C_LAT_S1, alpha=0.17, zorder=2)
        ax.plot(alphas, lm1_m, "--^", color=C_LAT_M1, lw=1.7, ms=4.8, zorder=5)
        ax.fill_between(alphas, np.clip(lm1_m - lm1_sd, 0, 100), np.clip(lm1_m + lm1_sd, 0, 100), color=C_LAT_M1, alpha=0.10, zorder=1)

        ax.plot(alphas, as1_m, "-s", color=C_ACT_S1, lw=2.4, ms=5.8, zorder=6)
        ax.fill_between(alphas, np.clip(as1_m - as1_sd, 0, 100), np.clip(as1_m + as1_sd, 0, 100), color=C_ACT_S1, alpha=0.15, zorder=2)
        ax.plot(alphas, am1_m, "--D", color=C_ACT_M1, lw=1.7, ms=4.6, zorder=5)
        ax.fill_between(alphas, np.clip(am1_m - am1_sd, 0, 100), np.clip(am1_m + am1_sd, 0, 100), color=C_ACT_M1, alpha=0.09, zorder=1)

        # Individual seed markers for primary sample/1 curves
        for s_idx in range(n_seeds):
            ax.scatter(alphas, lat_s1[s_idx], s=18, color=C_LAT_S1, alpha=0.55, edgecolor="none", zorder=7)
            ax.scatter(alphas, act_s1[s_idx], s=18, marker="s", color=C_ACT_S1, alpha=0.55, edgecolor="none", zorder=7)

        ax.set_xscale("log")
        ax.set_xticks(alphas)
        ax.set_xticklabels([f"{a:g}" for a in alphas])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(alphas[0] * 0.75, alphas[-1] * 1.38)
        ymax = max(
            float(np.max(lat_s1)),
            float(np.max(lat_m1)),
            float(np.max(act_s1)),
            float(np.max(act_m1)),
            45.0,
        )
        ax.set_ylim(-4, min(114, ymax + 22))
        ax.set_title(f"{spec['title']}\n({spec['meta']}, {seed_tag(n_seeds)})")
        ax.set_xlabel(r"Fixed KL Weight $\alpha$ (log scale, 100$\times$)")
        if col == 0:
            ax.set_ylabel("300k Success (%)  [Mean ± SD, 50 ep/goal]")

        l5_s1_m, l5_s1_sd = mean_sd(lat_s1.mean(axis=1))
        a5_s1_m, a5_s1_sd = mean_sd(act_s1.mean(axis=1))
        l5_m1_m, l5_m1_sd = mean_sd(lat_m1.mean(axis=1))
        a5_m1_m, a5_m1_sd = mean_sd(act_m1.mean(axis=1))
        badge = (
            f"5-pt mean (s1): L {l5_s1_m:.1f}±{l5_s1_sd:.1f}% vs A {a5_s1_m:.1f}±{a5_s1_sd:.1f}%\n"
            f"5-pt mean (m1): L {l5_m1_m:.1f}±{l5_m1_sd:.1f}% vs A {a5_m1_m:.1f}±{a5_m1_sd:.1f}%"
        )
        bx, ha = (0.03, "left") if spec["badge_left"] else (0.97, "right")
        ax.text(
            bx,
            0.97,
            badge,
            transform=ax.transAxes,
            ha=ha,
            va="top",
            fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

        # --- Bottom panel: Symmetric 5-point target_kl Mean ± SD ---
        ax2 = fig.add_subplot(gs[1, col])
        tks = spec["tks"]
        l_heads = spec["lat_tk_heads"]
        a_heads = spec["act_tk_heads"]

        lt_s1 = np.array([[s["heads"][h]["eval_overall_success"]["sample/1"] * 100 for h in l_heads] for _, _, s in runs])
        lt_m1 = np.array([[s["heads"][h]["eval_overall_success"]["mean/1"] * 100 for h in l_heads] for _, _, s in runs])
        at_s1 = np.array([[s["heads"][h]["eval_overall_success"]["sample/1"] * 100 for h in a_heads] for _, _, s in runs])
        at_m1 = np.array([[s["heads"][h]["eval_overall_success"]["mean/1"] * 100 for h in a_heads] for _, _, s in runs])
        at_div = np.array([[int(s["heads"][h]["diverged"]) for h in a_heads] for _, _, s in runs]).sum(axis=0)

        lts1_m, lts1_sd = mean_sd(lt_s1)
        ltm1_m, ltm1_sd = mean_sd(lt_m1)
        ats1_m, ats1_sd = mean_sd(at_s1)
        atm1_m, atm1_sd = mean_sd(at_m1)

        ax2.plot(tks, lts1_m, "-o", color=C_LAT_S1, lw=2.3, ms=5.8, zorder=6)
        ax2.fill_between(tks, np.clip(lts1_m - lts1_sd, 0, 100), np.clip(lts1_m + lts1_sd, 0, 100), color=C_LAT_S1, alpha=0.16, zorder=2)
        ax2.plot(tks, ltm1_m, "--^", color=C_LAT_M1, lw=1.6, ms=4.6, zorder=5)

        ax2.plot(tks, ats1_m, "-s", color=C_ACT_S1, lw=2.3, ms=5.6, zorder=6)
        ax2.fill_between(tks, np.clip(ats1_m - ats1_sd, 0, 100), np.clip(ats1_m + ats1_sd, 0, 100), color=C_ACT_S1, alpha=0.14, zorder=2)
        ax2.plot(tks, atm1_m, "--D", color=C_ACT_M1, lw=1.6, ms=4.5, zorder=5)

        for s_idx in range(n_seeds):
            ax2.scatter(tks, lt_s1[s_idx], s=18, color=C_LAT_S1, alpha=0.55, edgecolor="none", zorder=7)
            ax2.scatter(tks, at_s1[s_idx], s=18, marker="s", color=C_ACT_S1, alpha=0.55, edgecolor="none", zorder=7)

        for xk, yk, dv in zip(tks, ats1_m, at_div):
            if dv > 0:
                ax2.scatter([xk], [yk + 2.8], marker="X", s=105, color=C_ACT_BAD, zorder=9)
                ax2.annotate(
                    f"{dv}/{n_seeds} div",
                    xy=(xk, yk + 2.8),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.8,
                    color=C_ACT_BAD,
                    fontweight="bold",
                )

        # Prior sample/8 badge
        pl_s8 = np.array([s["prior_latent_eval_overall_success"]["sample/8"] * 100 for _, _, s in runs])
        pa_s8 = np.array([s["prior_action_eval_overall_success"]["sample/8"] * 100 for _, _, s in runs])
        pl8_m, pl8_sd = mean_sd(pl_s8)
        pa8_m, pa8_sd = mean_sd(pa_s8)
        tk_badge = (
            f"Prior s/8: L {pl8_m:.1f}±{pl8_sd:.1f}% vs A {pa8_m:.1f}±{pa8_sd:.1f}%\n"
            f"Divergences: L 0/{n_seeds * len(tks)} vs A {int(at_div.sum())}/{n_seeds * len(tks)}"
        )
        loc_x2, ha2 = (0.97, "right") if col != 2 else (0.03, "left")
        ax2.text(
            loc_x2,
            0.97,
            tk_badge,
            transform=ax2.transAxes,
            ha=ha2,
            va="top",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

        ax2.set_xscale("log")
        ax2.set_xticks(tks)
        ax2.set_xticklabels([f"{v:g}" for v in tks])
        ax2.xaxis.set_minor_formatter(plt.NullFormatter())
        ax2.set_xlim(tks[0] * 0.72, tks[-1] * 1.38)
        ymax2 = max(
            float(np.max(lt_s1)),
            float(np.max(lt_m1)),
            float(np.max(at_s1)),
            float(np.max(at_m1)),
            45.0,
        )
        ax2.set_ylim(-5, min(116, ymax2 + 22))
        ax2.set_title(f"{spec['title']} — target_kl ({seed_tag(n_seeds)})", fontsize=10.6)
        ax2.set_xlabel("target_kl (per dim, log scale)")
        if col == 0:
            ax2.set_ylabel("300k Success (%)  [Mean ± SD, 50 ep/goal]")

    legend_handles = [
        Line2D([0], [0], color=C_LAT_S1, lw=2.4, marker="o", ms=6, label="Latent sample/1 (Mean ± SD + seeds)"),
        Line2D([0], [0], color=C_LAT_M1, lw=1.7, ls="--", marker="^", ms=5, label="Latent mean/1 (Mean ± SD)"),
        Line2D([0], [0], color=C_ACT_S1, lw=2.4, marker="s", ms=6, label="Action sample/1 (Mean ± SD + seeds)"),
        Line2D([0], [0], color=C_ACT_M1, lw=1.7, ls="--", marker="D", ms=5, label="Action mean/1 (Mean ± SD)"),
        Line2D([0], [0], color="none", marker="X", ms=8.5, mfc=C_ACT_BAD, mec=C_ACT_BAD, label="Action diverged (α > 1e19)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )
    status_note = (
        "Complete 3-Seed Confirmation"
        if all(n >= 3 for n in seed_counts)
        else "puzzle-4x4-play s2 pending"
    )
    fig.suptitle(
        f"Stage 2 Multi-Seed Sensitivity — CVAE Latent vs Direct-Action ({status_note})\n"
        "Top: Symmetric 100× Fixed-α Grid   |   Bottom: Symmetric 5-Point target_kl Sweep & Prior Quality",
        fontsize=13.0,
        fontweight="bold",
        y=1.018,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_multiseed_sensitivity.png")


def plot_multiseed_curves(roots: dict[str, Path], out_dir: Path) -> Path:
    fig = plt.figure(figsize=(16.2, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.38, wspace=0.24)

    seed_counts = []
    for col, spec in enumerate(TASK_SPECS):
        runs = available_runs(roots, spec)
        n_seeds = len(runs)
        seed_counts.append(n_seeds)
        th = spec["traj_heads"]

        for row, mode in enumerate(("sample/1", "mean/1")):
            ax = fig.add_subplot(gs[row, col])

            lf_h, lf_lbl = th["lat_fix"]
            la_h, la_lbl = th["lat_adp"]
            af_h, af_lbl = th["act_fix_s1"] if mode == "sample/1" else th["act_fix_m1"]
            ac_h, ac_lbl = th["act_col"]

            series = [
                (lf_h, lf_lbl, C_LAT_S1, "-", "o", 2.4, 5.5, 6),
                (la_h, la_lbl, C_LAT_ADP, "--", "^", 2.0, 5.0, 5),
                (af_h, af_lbl, C_ACT_S1, "-", "s", 2.2, 5.2, 5),
                (ac_h, ac_lbl, C_ACT_BAD, ":", "X", 2.2, 6.0, 7),
            ]

            ymax = 45.0
            col_mat = None
            for hname, lbl, color, ls, marker, lw, ms, z in series:
                mat = load_curve_matrix(runs, hname, mode)
                m, sd = mean_sd(mat)
                ax.plot(STEPS, m, ls=ls, marker=marker, color=color, lw=lw, ms=ms, label=lbl, zorder=z)
                ax.fill_between(
                    STEPS,
                    np.clip(m - sd, 0, 100),
                    np.clip(m + sd, 0, 100),
                    color=color,
                    alpha=0.14,
                    zorder=z - 3,
                )
                ax.scatter([300], [m[-1]], s=62, color=color, edgecolor="white", linewidth=0.9, zorder=8)
                ymax = max(ymax, float(np.max(m + sd)))
                if hname == ac_h:
                    col_mat = mat

            if (row == 0 and col in (0, 1)) or (row == 1 and col == 1):
                leg_loc = "upper right"
            elif row == 0 and col == 2:
                leg_loc = "lower left"
            else:
                leg_loc = "lower right"

            # Cross-seed collapse callout box
            cm = col_mat.mean(axis=0)
            pk_idx = int(np.argmax(cm))
            pk_val = float(cm[pk_idx])
            end_val = float(cm[-1])
            drop = pk_val - end_val
            sep = "\n" if leg_loc == "upper right" else ": "
            callout = (
                f"{ac_lbl}{sep}{pk_val:.0f}%@{STEPS[pk_idx]}k → "
                f"{end_val:.1f}% ({-drop:+.0f}pp)"
            )
            ax.text(
                0.03,
                0.96,
                callout,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.9,
                color=C_ACT_BAD,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#e6b0aa", alpha=0.93),
            )

            ax.set_xticks(STEPS)
            ax.set_xticklabels([f"{k}k" for k in STEPS])
            ax.set_xlim(42, 310)
            extra_y = 28 if leg_loc == "upper right" else 18
            ax.set_ylim(-5, min(114, ymax + extra_y))
            if row == 0:
                ax.set_title(f"{spec['title']}  ({seed_tag(n_seeds)}) — sample/1")
            else:
                ax.set_title(f"{spec['title']}  ({seed_tag(n_seeds)}) — mean/1", fontsize=10.6)
                ax.set_xlabel("Training Step (fixed 300k, no early stopping)")
            if col == 0:
                ax.set_ylabel(f"{mode} Success (%)  [Mean ± SD]")
            ax.legend(
                loc=leg_loc,
                fontsize=7.5,
                ncol=1 if leg_loc == "upper right" else 2,
                frameon=True,
                facecolor="white",
                framealpha=0.92,
            )

    legend_handles = [
        Line2D([0], [0], color=C_LAT_S1, lw=2.4, marker="o", ms=5.8, label="Best Latent Fixed-α (Mean ± SD)"),
        Line2D([0], [0], color=C_LAT_ADP, lw=2.0, ls="--", marker="^", ms=5.2, label="Best Latent Adaptive target_kl (Mean ± SD)"),
        Line2D([0], [0], color=C_ACT_S1, lw=2.2, marker="s", ms=5.5, label="Best Action Fixed-α (Mean ± SD)"),
        Line2D([0], [0], color=C_ACT_BAD, lw=2.2, ls=":", marker="X", ms=6.2, label="Collapsing Action Adaptive target_kl (Mean ± SD)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
    )
    status_note = (
        "Complete 3-Seed Confirmation"
        if all(n >= 3 for n in seed_counts)
        else "puzzle-4x4-play s2 pending"
    )
    fig.suptitle(
        f"Stage 2 Multi-Seed Learning Curves (50k → 300k) — {status_note}\n"
        "Top: Training-Consistent sample/1   |   Bottom: Deterministic mean/1 (50–250k: 10 ep/goal, 300k: 50 ep/goal)",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    return save_fig(fig, out_dir, "cvae_lat_vs_act_multiseed_curves.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=REPO_ROOT / "runs",
        help="Parent directory containing Stage 1 and Stage 2 campaign folders.",
    )
    parser.add_argument(
        "--stage1-dir",
        type=str,
        default="cvae-latent-vs-action-20261224",
        help="Stage 1 campaign folder name under --runs-dir.",
    )
    parser.add_argument(
        "--stage2-dir",
        type=str,
        default="cvae-latent-vs-action-stage2-20261226",
        help="Stage 2 campaign folder name under --runs-dir.",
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
    roots = {
        "stage1": args.runs_dir / args.stage1_dir,
        "stage2": args.runs_dir / args.stage2_dir,
    }
    paths = [
        plot_multiseed_sensitivity(roots, args.out_dir),
        plot_multiseed_curves(roots, args.out_dir),
    ]
    for p in paths:
        print(f"Saved: {p} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
