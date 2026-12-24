"""Generate the matched pair of 0->300k Fig. 14-style evaluation learning curves.

Writes to `--out-dir` (default: `docs/figures/`):
  1. `cvae_fig14_shared_fixed_3alpha.png`
     Cross-task shared 3-point fixed grid {0.3, 1.0, 3.0} vs. per-task centered
     CVAE Adaptive {3x, 1x, 0.3x target_kl} across all 5 valid tasks (seed=0),
     top=sample/1, bottom=mean/1.
  2. `cvae_fig14_best_centered_3alpha.png`
     Per-task best-centered local sensitivity [Left (~1/3x), Best, Right (~3x)]
     for both CVAE Fixed alpha and CVAE Adaptive target_kl (each row centered on
     that metric's interior peak with both left and right measured neighbors),
     across all 5 valid tasks (seed=0), top=sample/1, bottom=mean/1.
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
XS = np.array([0] + STEPS)

VALID5_TASKS = [
    (
        "puzzle-4x4-play-v0",
        "puzzle-4x4-play-p2-s0",
        "puzzle-4x4-play-hi-s0",
        "puzzle-4x4-play",
    ),
    (
        "puzzle-4x4-noisy-v0",
        "puzzle-4x4-noisy-p2-s0",
        "puzzle-4x4-noisy-hi-s0",
        "puzzle-4x4-noisy",
    ),
    ("scene-play-v0", "scene-play-p2-s0", "scene-play-hi-s0", "scene-play"),
    (
        "cube-single-play-v0",
        "cube-single-play-p2-s0",
        "cube-single-play-hi-s0",
        "cube-single-play",
    ),
    (
        "cube-single-noisy-v0",
        "cube-single-noisy-p2-s0",
        "cube-single-noisy-hi-s0",
        "cube-single-noisy",
    ),
]

# Unified color + linestyle grammar shared by both figures:
# Blue family = CVAE Fixed alpha; Emerald/Teal family = CVAE Adaptive target_kl
# Dotted = Left (Looser), Solid thick = Center (Mid or Best), Dashed = Right (Tighter)
STYLES = {
    "fix_L": ("#60a5fa", ":", 1.9),
    "fix_C": ("#1d4ed8", "-", 2.5),
    "fix_R": ("#1e3a8a", "--", 2.0),
    "adp_L": ("#34d399", ":", 1.9),
    "adp_C": ("#059669", "-", 2.5),
    "adp_R": ("#064e3b", "--", 2.0),
}


def load_curve(runs_dir: Path, run_group: str, label: str, src: str, ev_mode: str):
    base = runs_dir / run_group / "evaluations"
    ys = [0.0]
    for st in STEPS:
        sub = label if st == 300 else f"{label}-step{st}k"
        ev = json.loads((base / sub / "result.json").read_text())["modes"]
        ys.append(
            float(ev[f"{src}:{ev_mode}"]["metrics"]["evaluation/overall_success"])
            * 100.0
        )
    return np.array(ys)


def spread(vals):
    return max(vals) - min(vals)


def plot_shared_grid_fig14(runs_dir: Path, out_path: Path):
    """Figure 1: Cross-task shared fixed {0.3, 1.0, 3.0} vs. Adaptive {3x, 1x, 0.3x}."""
    fig, axes = plt.subplots(2, 5, figsize=(18.4, 8.2), sharex=True)

    fix_ranges = {"sample/1": [], "mean/1": []}
    adp_ranges = {"sample/1": [], "mean/1": []}

    for col, (_ds, p2_lbl, hi_lbl, short) in enumerate(VALID5_TASKS):
        for row, ev_mode in enumerate(("sample/1", "mean/1")):
            ax = axes[row, col]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle="--", alpha=0.40, linewidth=0.75)
            ax.set_xlim(0, 310)
            ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
            ax.tick_params(axis="x", labelsize=8.5)

            curves = {
                "fix_L": load_curve(
                    runs_dir, "cvae-alpha-high-20261221", hi_lbl, "head:fixed_0p3", ev_mode
                ),
                "fix_C": load_curve(
                    runs_dir, "cvae-alpha-high-20261221", hi_lbl, "head:fixed_1p0", ev_mode
                ),
                "fix_R": load_curve(
                    runs_dir, "cvae-alpha-high-20261221", hi_lbl, "head:fixed_3p0", ev_mode
                ),
                "adp_L": load_curve(
                    runs_dir,
                    "cvae-alpha-pass2-20261219",
                    p2_lbl,
                    "head:adapt_3x",
                    ev_mode,
                ),
                "adp_C": load_curve(
                    runs_dir, "cvae-alpha-pass2-20261219", p2_lbl, "actor", ev_mode
                ),
                "adp_R": load_curve(
                    runs_dir,
                    "cvae-alpha-pass2-20261219",
                    p2_lbl,
                    "head:adapt_0p3x",
                    ev_mode,
                ),
            }

            ymax = 10.0
            for key in ("fix_L", "fix_C", "fix_R", "adp_L", "adp_C", "adp_R"):
                col_hex, ls, lw = STYLES[key]
                ys = curves[key]
                ax.plot(XS, ys, color=col_hex, linestyle=ls, linewidth=lw)
                ymax = max(ymax, float(np.max(ys)))

            f_r = spread([curves["fix_L"][-1], curves["fix_C"][-1], curves["fix_R"][-1]])
            a_r = spread([curves["adp_L"][-1], curves["adp_C"][-1], curves["adp_R"][-1]])
            fix_ranges[ev_mode].append(f_r)
            adp_ranges[ev_mode].append(a_r)

            top = min(118.0, max(58.0, ymax * 1.18))
            ax.set_ylim(-3.0, top)
            if top > 100.0:
                ax.set_yticks([0, 20, 40, 60, 80, 100])
            if row == 0:
                ax.set_title(
                    short,
                    fontsize=11.0,
                    fontweight="bold",
                    fontfamily="monospace",
                    pad=7,
                )
            if col == 0:
                ax.set_ylabel(
                    f"Success Rate (%) — {ev_mode}", fontsize=10.2, fontweight="bold"
                )
            if row == 1:
                ax.set_xlabel("Training Step (k)", fontsize=9.8)

            badge = f"300k spread\nFix: {f_r:.1f} | Adp: {a_r:.1f} pp"
            ax.text(
                0.03,
                0.97,
                badge,
                transform=ax.transAxes,
                fontsize=7.9,
                va="top",
                ha="left",
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor="white",
                    edgecolor="#cccccc",
                    alpha=0.92,
                ),
            )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=STYLES["fix_L"][0],
            ls=STYLES["fix_L"][1],
            lw=2.2,
            label="Fixed α = 0.3 (Loose)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["fix_C"][0],
            ls=STYLES["fix_C"][1],
            lw=2.6,
            label="Fixed α = 1.0 (Mid)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["fix_R"][0],
            ls=STYLES["fix_R"][1],
            lw=2.2,
            label="Fixed α = 3.0 (Tight)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_L"][0],
            ls=STYLES["adp_L"][1],
            lw=2.2,
            label="Adaptive 3×tk (Loose)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_C"][0],
            ls=STYLES["adp_C"][1],
            lw=2.6,
            label="Adaptive 1×tk (Mid)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_R"][0],
            ls=STYLES["adp_R"][1],
            lw=2.2,
            label="Adaptive 0.3×tk (Tight)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=6,
        frameon=True,
        edgecolor="#cccccc",
        fontsize=8.8,
    )
    fig.suptitle(
        "Figure 1 — Cross-Task Shared 10× Grid (0→300k): CVAE Fixed α ∈ {0.3, 1.0, 3.0} "
        "vs. Adaptive target_kl (5 Valid Tasks, seed=0)",
        fontsize=12.8,
        fontweight="bold",
        y=0.986,
    )
    fig.text(
        0.5,
        0.011,
        f"300k Max−Min spread (5-task mean) — Shared fixed α {{0.3, 1, 3}}: "
        f"{np.mean(fix_ranges['sample/1']):.1f} pp (s1) / "
        f"{np.mean(fix_ranges['mean/1']):.1f} pp (m1) "
        "[CRL+AC {1,3,10} ref: 44.1–46.5 pp]; "
        f"per-task target_kl {{3×, 1×, 0.3×}}: {np.mean(adp_ranges['sample/1']):.1f} pp "
        f"(s1) / {np.mean(adp_ranges['mean/1']):.1f} pp (m1).\n"
        "Note: target_kl uses per-task centers and maps nonlinearly to α, so its spread "
        "is not directly equated to linear-α grids. 50k–250k: 10 ep/goal; 300k: "
        "50 ep/goal paired CPU eval (Phase 3A Fixed / Pass 2 Adaptive).",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    plt.tight_layout(rect=[0.008, 0.048, 0.994, 0.892])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# Per-task interior best-centered [Left (~1/3x), Best, Right (~3x)] triples.
# Each entry is (run_group, label_suffix, source, short_val_str).
P2 = "cvae-alpha-pass2-20261219"
HI = "cvae-alpha-high-20261221"

BEST_TRIPLES = {
    "sample/1": {
        "puzzle-4x4-play-v0": {
            "fix": [
                (P2, "p2", "head:fixed_3x", "0.16"),
                (HI, "hi", "head:fixed_0p3", "0.30*"),
                (HI, "hi", "head:fixed_1p0", "1.0"),
            ],
            "adp": [
                (P2, "p2", "head:adapt_3x", "0.75"),
                (P2, "p2", "actor", "0.25*"),
                (P2, "p2", "head:adapt_0p3x", "0.075"),
            ],
            "cross_run": "Fix mixes P2/3A",
        },
        "puzzle-4x4-noisy-v0": {
            "fix": [
                (P2, "p2", "head:fixed_0p3x", "0.028"),
                (P2, "p2", "head:fixed_1x", "0.092*"),
                (P2, "p2", "head:fixed_3x", "0.28"),
            ],
            "adp": [
                (P2, "p2", "head:adapt_3x", "0.75"),
                (P2, "p2", "actor", "0.25*"),
                (P2, "p2", "head:adapt_0p3x", "0.075"),
            ],
            "cross_run": "",
        },
        "scene-play-v0": {
            "fix": [
                (P2, "p2", "head:fixed_1x", "0.14"),
                (P2, "p2", "head:fixed_3x", "0.43*"),
                (HI, "hi", "head:fixed_1p0", "1.0"),
            ],
            "adp": [
                (P2, "p2", "actor", "0.15"),
                (P2, "p2", "head:adapt_0p3x", "0.045*"),
                (HI, "hi", "head:adapt_0p1x", "0.015"),
            ],
            "cross_run": "R from 3A",
        },
        "cube-single-play-v0": {
            "fix": [
                (P2, "p2", "head:fixed_0p3x", "0.095"),
                (P2, "p2", "head:fixed_1x", "0.32*"),
                (P2, "p2", "head:fixed_3x", "0.95"),
            ],
            "adp": [
                (P2, "p2", "head:adapt_3x", "0.45"),
                (P2, "p2", "actor", "0.15*"),
                (P2, "p2", "head:adapt_0p3x", "0.045"),
            ],
            "cross_run": "",
        },
        "cube-single-noisy-v0": {
            "fix": [
                (P2, "p2", "head:fixed_0p3x", "0.17"),
                (P2, "p2", "head:fixed_1x", "0.56*"),
                (P2, "p2", "head:fixed_3x", "1.69"),
            ],
            "adp": [
                (P2, "p2", "head:adapt_3x", "0.30"),
                (P2, "p2", "actor", "0.10*"),
                (P2, "p2", "head:adapt_0p3x", "0.03"),
            ],
            "cross_run": "",
        },
    },
    "mean/1": {
        "puzzle-4x4-play-v0": {
            "fix": [
                (P2, "p2", "head:fixed_3x", "0.16"),
                (HI, "hi", "head:fixed_0p3", "0.30*"),
                (HI, "hi", "head:fixed_1p0", "1.0"),
            ],
            "adp": [
                (P2, "p2", "actor", "0.25"),
                (P2, "p2", "head:adapt_0p3x", "0.075*"),
                (HI, "hi", "head:adapt_0p1x", "0.025†"),
            ],
            "cross_run": "†KL floor→0%",
        },
        "puzzle-4x4-noisy-v0": {
            "fix": [
                (P2, "p2", "head:fixed_1x", "0.092"),
                (HI, "hi", "head:fixed_0p3", "0.30*"),
                (HI, "hi", "head:fixed_1p0", "1.0"),
            ],
            "adp": [
                (P2, "p2", "actor", "0.25"),
                (P2, "p2", "head:adapt_0p3x", "0.075*"),
                (HI, "hi", "head:adapt_0p1x", "0.025"),
            ],
            "cross_run": "Mixes P2/3A",
        },
        "scene-play-v0": {
            "fix": [
                (P2, "p2", "head:fixed_1x", "0.14"),
                (P2, "p2", "head:fixed_3x", "0.43*"),
                (HI, "hi", "head:fixed_1p0", "1.0"),
            ],
            "adp": [
                (P2, "p2", "actor", "0.15"),
                (P2, "p2", "head:adapt_0p3x", "0.045*"),
                (HI, "hi", "head:adapt_0p1x", "0.015"),
            ],
            "cross_run": "R from 3A",
        },
        "cube-single-play-v0": {
            "fix": [
                (P2, "p2", "head:fixed_1x", "0.32"),
                (P2, "p2", "head:fixed_3x", "0.95*"),
                (HI, "hi", "head:fixed_3p0", "3.0"),
            ],
            "adp": [
                (P2, "p2", "actor", "0.15"),
                (P2, "p2", "head:adapt_0p3x", "0.045*"),
                (HI, "hi", "head:adapt_0p1x", "0.015"),
            ],
            "cross_run": "R from 3A",
        },
        "cube-single-noisy-v0": {
            "fix": [
                (P2, "p2", "head:fixed_0p3x", "0.17"),
                (P2, "p2", "head:fixed_1x", "0.56*"),
                (P2, "p2", "head:fixed_3x", "1.69"),
            ],
            "adp": [
                (P2, "p2", "head:adapt_3x", "0.30"),
                (P2, "p2", "actor", "0.10*"),
                (P2, "p2", "head:adapt_0p3x", "0.03"),
            ],
            "cross_run": "",
        },
    },
}


def plot_best_centered_fig14(runs_dir: Path, out_path: Path):
    """Figure 2: Per-task best-centered [Left (~1/3x), Best, Right (~3x)] curves."""
    fig, axes = plt.subplots(2, 5, figsize=(18.4, 8.6), sharex=True)

    fix_ranges = {"sample/1": [], "mean/1": []}
    adp_ranges = {"sample/1": [], "mean/1": []}

    for col, (ds, p2_lbl, hi_lbl, short) in enumerate(VALID5_TASKS):
        lbl_map = {"p2": p2_lbl, "hi": hi_lbl}
        for row, ev_mode in enumerate(("sample/1", "mean/1")):
            ax = axes[row, col]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle="--", alpha=0.40, linewidth=0.75)
            ax.set_xlim(0, 310)
            ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
            ax.tick_params(axis="x", labelsize=8.5)

            spec = BEST_TRIPLES[ev_mode][ds]
            curves = {}
            for prefix, triples in (("fix", spec["fix"]), ("adp", spec["adp"])):
                for suffix, (grp, lkey, src, _) in zip(("L", "C", "R"), triples):
                    curves[f"{prefix}_{suffix}"] = load_curve(
                        runs_dir, grp, lbl_map[lkey], src, ev_mode
                    )

            ymax = 10.0
            for key in ("fix_L", "fix_C", "fix_R", "adp_L", "adp_C", "adp_R"):
                col_hex, ls, lw = STYLES[key]
                ys = curves[key]
                ax.plot(XS, ys, color=col_hex, linestyle=ls, linewidth=lw)
                ymax = max(ymax, float(np.max(ys)))

            f_r = spread([curves["fix_L"][-1], curves["fix_C"][-1], curves["fix_R"][-1]])
            a_r = spread([curves["adp_L"][-1], curves["adp_C"][-1], curves["adp_R"][-1]])
            fix_ranges[ev_mode].append(f_r)
            adp_ranges[ev_mode].append(a_r)

            top = min(128.0, max(64.0, ymax * 1.28))
            ax.set_ylim(-3.0, top)
            if top > 100.0:
                ax.set_yticks([0, 20, 40, 60, 80, 100])
            if row == 0:
                ax.set_title(
                    short,
                    fontsize=11.0,
                    fontweight="bold",
                    fontfamily="monospace",
                    pad=7,
                )
            if col == 0:
                ax.set_ylabel(
                    f"Success Rate (%) — {ev_mode}", fontsize=10.2, fontweight="bold"
                )
            if row == 1:
                ax.set_xlabel("Training Step (k)", fontsize=9.8)

            f_str = "/".join(t[3] for t in spec["fix"])
            a_str = "/".join(t[3] for t in spec["adp"])
            extra = f"  [{spec['cross_run']}]" if spec["cross_run"] else ""
            badge = (
                f"α: {f_str}\n"
                f"tk: {a_str}\n"
                f"300k spread — Fix:{f_r:.0f} | Adp:{a_r:.0f} pp{extra}"
            )
            ax.text(
                0.03,
                0.975,
                badge,
                transform=ax.transAxes,
                fontsize=7.2,
                va="top",
                ha="left",
                bbox=dict(
                    boxstyle="round,pad=0.23",
                    facecolor="white",
                    edgecolor="#cccccc",
                    alpha=0.92,
                ),
            )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=STYLES["fix_L"][0],
            ls=STYLES["fix_L"][1],
            lw=2.2,
            label="Fixed Left (~1/3× α_opt, Looser)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["fix_C"][0],
            ls=STYLES["fix_C"][1],
            lw=2.6,
            label="Fixed Best (α_opt*)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["fix_R"][0],
            ls=STYLES["fix_R"][1],
            lw=2.2,
            label="Fixed Right (~3× α_opt, Tighter)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_L"][0],
            ls=STYLES["adp_L"][1],
            lw=2.2,
            label="Adapt Left (~3× tk_opt, Looser)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_C"][0],
            ls=STYLES["adp_C"][1],
            lw=2.6,
            label="Adapt Best (tk_opt*)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_R"][0],
            ls=STYLES["adp_R"][1],
            lw=2.2,
            label="Adapt Right (~0.3× tk_opt, Tighter)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=3,
        frameon=True,
        edgecolor="#cccccc",
        fontsize=8.6,
    )
    fig.suptitle(
        "Figure 2 — Per-Task Best-Centered Local Sensitivity (0→300k): "
        "[Left ~1/3×, Best*, Right ~3×] (5 Valid Tasks, seed=0)",
        fontsize=12.8,
        fontweight="bold",
        y=0.986,
    )
    adp_m1_no_floor = np.mean([r for i, r in enumerate(adp_ranges["mean/1"]) if i != 0])
    fig.text(
        0.5,
        0.010,
        f"5-task mean 300k Max−Min spread — sample/1: Fixed "
        f"{np.mean(fix_ranges['sample/1']):.1f} pp vs. Adaptive "
        f"{np.mean(adp_ranges['sample/1']):.1f} pp  |  "
        f"mean/1: Fixed {np.mean(fix_ranges['mean/1']):.1f} pp vs. Adaptive "
        f"{np.mean(adp_ranges['mean/1']):.1f} pp "
        f"(†{adp_m1_no_floor:.1f} pp on 4 tasks without puzzle-4x4-play "
        "tk=0.025 KL-floor blowup).\n"
        "Each row centers on that metric's interior peak (*) with closest measured "
        "~1/3× (Left) & ~3× (Right) neighbors. "
        "Note: where labeled, one neighbor is merged across Pass 2 (P2) & Phase 3A "
        "(3A) runs (same seed=0, 10/50 ep/goal CPU eval).",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    plt.tight_layout(rect=[0.008, 0.048, 0.994, 0.875])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=REPO_ROOT / "runs",
        help="Directory containing CVAE experiment run folders",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures",
        help="Output directory for generated PNG figures",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    f1 = args.out_dir / "cvae_fig14_shared_fixed_3alpha.png"
    f2 = args.out_dir / "cvae_fig14_best_centered_3alpha.png"
    plot_shared_grid_fig14(args.runs_dir, f1)
    plot_best_centered_fig14(args.runs_dir, f2)
    for p in (f1, f2):
        print("Wrote:", p)


if __name__ == "__main__":
    main()
