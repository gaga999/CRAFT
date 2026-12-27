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
    """Cross-task shared fixed {0.3, 1.0, 3.0} vs. per-task adaptive {3x, 1x, 0.3x}."""
    fig, axes = plt.subplots(2, 5, figsize=(17.6, 7.6), sharex=True, sharey=True)

    for col, (_ds, p2_lbl, hi_lbl, short) in enumerate(VALID5_TASKS):
        for row, ev_mode in enumerate(("sample/1", "mean/1")):
            ax = axes[row, col]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle="--", alpha=0.32, linewidth=0.75)
            ax.set_xlim(0, 308)
            ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
            ax.set_ylim(-3.0, 105.0)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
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

            for key in ("fix_L", "fix_C", "fix_R", "adp_L", "adp_C", "adp_R"):
                col_hex, ls, lw = STYLES[key]
                ax.plot(XS, curves[key], color=col_hex, linestyle=ls, linewidth=lw)

            if row == 0:
                ax.set_title(short, fontsize=11.0, fontweight="bold", pad=7)
            if col == 0:
                ax.set_ylabel(
                    f"Success Rate (%) — {ev_mode}", fontsize=10.2, fontweight="bold"
                )
            if row == 1:
                ax.set_xlabel("Training Step (k)", fontsize=9.8)

    # Column-major order for ncol=3: Row 1 = Shared Fixed, Row 2 = Per-Task Adaptive.
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=STYLES["fix_L"][0],
            ls=STYLES["fix_L"][1],
            lw=2.2,
            label="Shared Fixed α = 0.3 (Loose)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_L"][0],
            ls=STYLES["adp_L"][1],
            lw=2.2,
            label="Per-Task Adaptive 3×tk (Loose)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["fix_C"][0],
            ls=STYLES["fix_C"][1],
            lw=2.6,
            label="Shared Fixed α = 1.0 (Mid)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_C"][0],
            ls=STYLES["adp_C"][1],
            lw=2.6,
            label="Per-Task Adaptive 1×tk (Mid)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["fix_R"][0],
            ls=STYLES["fix_R"][1],
            lw=2.2,
            label="Shared Fixed α = 3.0 (Tight)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_R"][0],
            ls=STYLES["adp_R"][1],
            lw=2.2,
            label="Per-Task Adaptive 0.3×tk (Tight)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#dddddd",
        fontsize=9.0,
    )
    fig.suptitle(
        "Cross-Task Shared Fixed α {0.3, 1.0, 3.0} vs. Per-Task Adaptive target_kl "
        "{3×, 1×, 0.3×} (seed=0)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.008, 0.015, 0.994, 0.865])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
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
    """Per-task peak-centered [~1/3x, Peak, ~3x] local sensitivity curves."""
    fig, axes = plt.subplots(2, 5, figsize=(17.6, 7.6), sharex=True, sharey=True)

    for col, (ds, p2_lbl, hi_lbl, short) in enumerate(VALID5_TASKS):
        lbl_map = {"p2": p2_lbl, "hi": hi_lbl}
        for row, ev_mode in enumerate(("sample/1", "mean/1")):
            ax = axes[row, col]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle="--", alpha=0.32, linewidth=0.75)
            ax.set_xlim(0, 308)
            ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
            ax.set_ylim(-3.0, 105.0)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.tick_params(axis="x", labelsize=8.5)

            spec = BEST_TRIPLES[ev_mode][ds]
            curves = {}
            for prefix, triples in (("fix", spec["fix"]), ("adp", spec["adp"])):
                for suffix, (grp, lkey, src, _) in zip(("L", "C", "R"), triples):
                    curves[f"{prefix}_{suffix}"] = load_curve(
                        runs_dir, grp, lbl_map[lkey], src, ev_mode
                    )

            for key in ("fix_L", "fix_C", "fix_R", "adp_L", "adp_C", "adp_R"):
                col_hex, ls, lw = STYLES[key]
                ax.plot(XS, curves[key], color=col_hex, linestyle=ls, linewidth=lw)

            if row == 0:
                ax.set_title(short, fontsize=11.0, fontweight="bold", pad=7)
            if col == 0:
                ax.set_ylabel(
                    f"Success Rate (%) — {ev_mode}", fontsize=10.2, fontweight="bold"
                )
            if row == 1:
                ax.set_xlabel("Training Step (k)", fontsize=9.8)

    # Column-major order for ncol=3: Row 1 = Fixed α, Row 2 = Adaptive target_kl.
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=STYLES["fix_L"][0],
            ls=STYLES["fix_L"][1],
            lw=2.2,
            label="Fixed α: ~1/3× peak (Looser)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_L"][0],
            ls=STYLES["adp_L"][1],
            lw=2.2,
            label="Adaptive tk: ~3× peak (Looser)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["fix_C"][0],
            ls=STYLES["fix_C"][1],
            lw=2.6,
            label="Fixed α: peak",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_C"][0],
            ls=STYLES["adp_C"][1],
            lw=2.6,
            label="Adaptive tk: peak",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["fix_R"][0],
            ls=STYLES["fix_R"][1],
            lw=2.2,
            label="Fixed α: ~3× peak (Tighter)",
        ),
        Line2D(
            [0],
            [0],
            color=STYLES["adp_R"][0],
            ls=STYLES["adp_R"][1],
            lw=2.2,
            label="Adaptive tk: ~0.3× peak (Tighter)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#dddddd",
        fontsize=9.0,
    )
    fig.suptitle(
        "Per-Task Peak-Centered Local Sensitivity (~1/3×, Peak, ~3×) (seed=0)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.008, 0.015, 0.994, 0.865])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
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
