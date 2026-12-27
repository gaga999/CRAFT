"""Plot 3-seed (seed=0, 1, 2) CVAE sensitivity and learning-curve figures across 3 tasks.

Writes to `--out-dir` (default: `docs/figures/`):
  1. `cvae_multiseed_3tasks_sensitivity.png`
     Top row (3 panels): 3-seed Mean & Min-Max curves (+ individual seed markers)
       showing shared CVAE Fixed {0.3, 1.0, 3.0}, per-task CVAE Adaptive
       {3x, 1x, 0.3x target_kl}, and shared CRL+AC H=3/5 reference curves.
     Bottom row (2 panels): Per-seed Mean & Min-Max whiskers for Max-Min Spread
       and Best-Mean Penalty across the 3 tasks + 3-Task Mean.
  2. `cvae_multiseed_3tasks_eval_curves.png`
     2x3 grid of 3-seed Mean & Min-Max evaluation learning curves (0->300k steps,
     top: sample/1, bottom: mean/1) for all 6 heads on the 3 tasks.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]

CORE_TASKS = [
    (
        "puzzle-4x4-play-v0",
        "puzzle-4x4-play-p2-s0",
        "puzzle-4x4-play-hi-s0",
        "puzzle-4x4-play-ms",
        "puzzle-4x4-play",
        True,
    ),
    (
        "scene-play-v0",
        "scene-play-p2-s0",
        "scene-play-hi-s0",
        "scene-play-ms",
        "scene-play",
        False,
    ),
    (
        "cube-single-noisy-v0",
        "cube-single-noisy-p2-s0",
        "cube-single-noisy-hi-s0",
        "cube-single-noisy-ms",
        "cube-single-noisy",
        False,
    ),
]


def load_fig14(csv_path: Path):
    data = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            data[(row["dataset"], int(row["H"]))] = [
                float(row["alpha_1_pct"]),
                float(row["alpha_3_pct"]),
                float(row["alpha_10_pct"]),
            ]
    return data


def spread(vals):
    best = max(vals)
    return best - min(vals), best - (sum(vals) / len(vals))


def load_3seed_endpoint(
    runs_dir: Path, p2_lbl: str, hi_lbl: str, ms_pfx: str, mode: str
):
    p2_ev = json.loads(
        (
            runs_dir / "cvae-alpha-pass2-20261219/evaluations" / p2_lbl / "result.json"
        ).read_text()
    )
    hi_ev = json.loads(
        (
            runs_dir / "cvae-alpha-high-20261221/evaluations" / hi_lbl / "result.json"
        ).read_text()
    )
    ms1_ev = json.loads(
        (
            runs_dir
            / "cvae-alpha-multiseed-20261222/evaluations"
            / f"{ms_pfx}-s1"
            / "result.json"
        ).read_text()
    )
    ms2_ev = json.loads(
        (
            runs_dir
            / "cvae-alpha-multiseed-20261222/evaluations"
            / f"{ms_pfx}-s2"
            / "result.json"
        ).read_text()
    )

    def sc(ev, src):
        return (
            ev["modes"][f"{src}:{mode}"]["metrics"]["evaluation/overall_success"]
            * 100.0
        )

    fix = np.array(
        [
            [
                sc(hi_ev, "head:fixed_0p3"),
                sc(hi_ev, "head:fixed_1p0"),
                sc(hi_ev, "head:fixed_3p0"),
            ],
            [
                sc(ms1_ev, "head:fixed_0p3"),
                sc(ms1_ev, "head:fixed_1p0"),
                sc(ms1_ev, "head:fixed_3p0"),
            ],
            [
                sc(ms2_ev, "head:fixed_0p3"),
                sc(ms2_ev, "head:fixed_1p0"),
                sc(ms2_ev, "head:fixed_3p0"),
            ],
        ]
    )
    adp = np.array(
        [
            [
                sc(p2_ev, "head:adapt_3x"),
                sc(p2_ev, "actor"),
                sc(p2_ev, "head:adapt_0p3x"),
            ],
            [
                sc(ms1_ev, "head:adapt_3x"),
                sc(ms1_ev, "actor"),
                sc(ms1_ev, "head:adapt_0p3x"),
            ],
            [
                sc(ms2_ev, "head:adapt_3x"),
                sc(ms2_ev, "actor"),
                sc(ms2_ev, "head:adapt_0p3x"),
            ],
        ]
    )
    return fix, adp


def plot_multiseed_sensitivity(runs_dir: Path, fig14_csv: Path, out_path: Path):
    fig14 = load_fig14(fig14_csv)

    fig = plt.figure(figsize=(15.4, 9.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.10, 1.0], hspace=0.46, wspace=0.35)
    top_axes = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:4]),
        fig.add_subplot(gs[0, 4:6]),
    ]
    bot_ax1 = fig.add_subplot(gs[1, 0:3])
    bot_ax2 = fig.add_subplot(gs[1, 3:6])

    x = np.array([0.0, 1.0, 2.0])
    x_labels = [
        "Loose\n(1 | 0.3 | 3×tk)",
        "Mid\n(3 | 1.0 | 1×tk)",
        "Tight\n(10 | 3.0 | 0.3×tk)",
    ]
    colors = {
        "h3": "#7f7f7f",
        "h5": "#e67e22",
        "fix_s1": "#1b6ca8",
        "fix_m1": "#64a6db",
        "adp_s1": "#0e9aa7",
        "adp_m1": "#58c4c6",
    }

    bar_r = {k: [] for k in ("h3", "h5", "fix_s1", "fix_m1", "adp_s1", "adp_m1")}
    bar_b = {k: [] for k in ("h3", "h5", "fix_s1", "fix_m1", "adp_s1", "adp_m1")}
    err_r = {k: [[], []] for k in ("fix_s1", "fix_m1", "adp_s1", "adp_m1")}
    err_b = {k: [[], []] for k in ("fix_s1", "fix_m1", "adp_s1", "adp_m1")}
    ps_r_per_seed = {
        k: np.zeros((3, 3)) for k in ("fix_s1", "fix_m1", "adp_s1", "adp_m1")
    }
    ps_b_per_seed = {
        k: np.zeros((3, 3)) for k in ("fix_s1", "fix_m1", "adp_s1", "adp_m1")
    }

    handles = []

    for idx, (ax, (ds, p2_lbl, hi_lbl, ms_pfx, short, _has_m8)) in enumerate(
        zip(top_axes, CORE_TASKS)
    ):
        h3 = fig14[(ds, 3)]
        h5 = fig14[(ds, 5)]
        fix_s1, adp_s1 = load_3seed_endpoint(
            runs_dir, p2_lbl, hi_lbl, ms_pfx, "sample/1"
        )
        fix_m1, adp_m1 = load_3seed_endpoint(
            runs_dir, p2_lbl, hi_lbl, ms_pfx, "mean/1"
        )

        for key, vals in [("h3", h3), ("h5", h5)]:
            r, b = spread(vals)
            bar_r[key].append(r)
            bar_b[key].append(b)
        for key, arr in [
            ("fix_s1", fix_s1),
            ("fix_m1", fix_m1),
            ("adp_s1", adp_s1),
            ("adp_m1", adp_m1),
        ]:
            s_rs, s_bs = [], []
            for s in range(3):
                sr, sb = spread(arr[s].tolist())
                s_rs.append(sr)
                s_bs.append(sb)
                ps_r_per_seed[key][idx, s] = sr
                ps_b_per_seed[key][idx, s] = sb
            rm, bm = float(np.mean(s_rs)), float(np.mean(s_bs))
            bar_r[key].append(rm)
            bar_b[key].append(bm)
            err_r[key][0].append(rm - float(np.min(s_rs)))
            err_r[key][1].append(float(np.max(s_rs)) - rm)
            err_b[key][0].append(bm - float(np.min(s_bs)))
            err_b[key][1].append(float(np.max(s_bs)) - bm)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.32)
        ax.set_ylim(-3, 105)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_xlim(-0.22, 2.22)
        ax.set_title(short, fontsize=11.2, fontweight="bold", pad=7)

        (l1,) = ax.plot(
            x,
            h3,
            color=colors["h3"],
            ls=":",
            marker="s",
            ms=5.0,
            lw=1.7,
            label="CRL+AC H=3 (shared α ∈ {1, 3, 10})",
        )
        (l2,) = ax.plot(
            x,
            h5,
            color=colors["h5"],
            ls="-.",
            marker="^",
            ms=5.6,
            lw=2.0,
            label="CRL+AC H=5 (shared α ∈ {1, 3, 10})",
        )

        fm = fix_s1.mean(axis=0)
        ax.fill_between(
            x, fix_s1.min(axis=0), fix_s1.max(axis=0), color=colors["fix_s1"], alpha=0.14
        )
        (l3,) = ax.plot(
            x,
            fm,
            color=colors["fix_s1"],
            ls="-",
            marker="o",
            ms=5.8,
            lw=2.3,
            label="CVAE Shared Fixed α {0.3, 1, 3} (sample/1)",
        )
        for s_i, jit in enumerate((-0.05, 0.0, 0.05)):
            ax.scatter(
                x + jit, fix_s1[s_i], color=colors["fix_s1"], s=18, alpha=0.55, zorder=4
            )

        (l4,) = ax.plot(
            x,
            fix_m1.mean(axis=0),
            color=colors["fix_m1"],
            ls="--",
            marker="D",
            ms=4.6,
            lw=1.7,
            label="CVAE Shared Fixed α {0.3, 1, 3} (mean/1)",
        )

        am = adp_s1.mean(axis=0)
        ax.fill_between(
            x, adp_s1.min(axis=0), adp_s1.max(axis=0), color=colors["adp_s1"], alpha=0.15
        )
        (l5,) = ax.plot(
            x,
            am,
            color=colors["adp_s1"],
            ls="-",
            marker="o",
            ms=5.8,
            lw=2.3,
            label="CVAE Per-Task Adaptive {3×, 1×, 0.3×tk} (sample/1)",
        )
        for s_i, jit in enumerate((-0.05, 0.0, 0.05)):
            ax.scatter(
                x + jit, adp_s1[s_i], color=colors["adp_s1"], s=18, alpha=0.55, zorder=4
            )

        (l6,) = ax.plot(
            x,
            adp_m1.mean(axis=0),
            color=colors["adp_m1"],
            ls="--",
            marker="D",
            ms=4.6,
            lw=1.7,
            label="CVAE Per-Task Adaptive {3×, 1×, 0.3×tk} (mean/1)",
        )

        if not handles:
            handles = [l1, l2, l3, l4, l5, l6]
        if idx == 0:
            ax.set_ylabel("Success Rate (%)", fontsize=10.4, fontweight="bold")

    names = [t[4] for t in CORE_TASKS] + ["3-Task Mean"]
    bar_specs = [
        ("h3", "CRL+AC H=3", colors["h3"]),
        ("h5", "CRL+AC H=5", colors["h5"]),
        ("fix_s1", "Fixed s1", colors["fix_s1"]),
        ("fix_m1", "Fixed m1", colors["fix_m1"]),
        ("adp_s1", "Adapt s1", colors["adp_s1"]),
        ("adp_m1", "Adapt m1", colors["adp_m1"]),
    ]

    for key in bar_r:
        bar_r[key].append(float(np.mean(bar_r[key])))
        bar_b[key].append(float(np.mean(bar_b[key])))
    for key in err_r:
        seed_means_r = ps_r_per_seed[key].mean(axis=0)
        seed_means_b = ps_b_per_seed[key].mean(axis=0)
        rm, bm = float(np.mean(seed_means_r)), float(np.mean(seed_means_b))
        err_r[key][0].append(rm - float(np.min(seed_means_r)))
        err_r[key][1].append(float(np.max(seed_means_r)) - rm)
        err_b[key][0].append(bm - float(np.min(seed_means_b)))
        err_b[key][1].append(float(np.max(seed_means_b)) - bm)

    bx_pos = np.arange(len(names), dtype=float)
    bx_pos[-1] += 0.28
    width = 0.132

    for ax, data_dict, err_dict, title, ylabel in [
        (
            bot_ax1,
            bar_r,
            err_r,
            "Max − Min Spread Across 3 Settings (Mean & Min–Max)",
            "Range (pp)",
        ),
        (
            bot_ax2,
            bar_b,
            err_b,
            "Best − Mean Penalty Across 3 Settings (Mean & Min–Max)",
            "Best − Mean (pp)",
        ),
    ]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle="--", alpha=0.32)
        ymax = (
            max(
                max(
                    v + (err_dict[k][1][j] if k in err_dict else 0.0)
                    for j, v in enumerate(vals)
                )
                for k, vals in data_dict.items()
            )
            * 1.18
        )
        for i, (key, label, col) in enumerate(bar_specs):
            vals = data_dict[key]
            offset = (i - (len(bar_specs) - 1) / 2) * width
            yerr = np.array(err_dict[key]) if key in err_dict else None
            bars = ax.bar(
                bx_pos + offset,
                vals,
                width=width * 0.88,
                color=col,
                label=label,
                yerr=yerr,
                capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": "#333333", "alpha": 0.78},
            )
            mean_bar = bars[-1]
            top_y = (
                mean_bar.get_height()
                + (float(yerr[1, -1]) if yerr is not None else 0.0)
                + ymax * 0.015
            )
            ax.text(
                mean_bar.get_x() + mean_bar.get_width() / 2,
                top_y,
                f"{vals[-1]:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                rotation=90,
            )
        ax.axvline(len(names) - 1.36, color="#bbbbbb", linestyle="--", linewidth=1.0)
        ax.set_xticks(bx_pos)
        ax.set_xticklabels(names, fontsize=9.2)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=10.0, fontweight="bold")
        ax.set_ylim(0, ymax)

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#dddddd",
        fontsize=8.6,
    )
    fig.suptitle(
        "3-Seed Regularization Sensitivity (3 Tasks, Mean & Min–Max): "
        "Shared Fixed α vs. Per-Task Adaptive target_kl",
        fontsize=12.6,
        fontweight="bold",
        y=0.986,
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.845, bottom=0.065)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_multiseed_eval_curves(runs_dir: Path, out_path: Path):
    """2x3 grid of 3-seed Mean & Min-Max 0->300k evaluation curves."""
    steps = [50, 100, 150, 200, 250, 300]
    xs = np.array([0] + steps)

    head_styles = [
        ("fixed_0p3", "head:fixed_0p3", "#60a5fa", ":", "Shared Fixed α = 0.3"),
        ("fixed_1p0", "head:fixed_1p0", "#1d4ed8", "-", "Shared Fixed α = 1.0"),
        ("fixed_3p0", "head:fixed_3p0", "#1e3a8a", "--", "Shared Fixed α = 3.0"),
        ("adapt_3x", "head:adapt_3x", "#34d399", ":", "Per-Task Adaptive 3×tk"),
        ("adapt_1x", "actor", "#059669", "-", "Per-Task Adaptive 1×tk"),
        ("adapt_0p3x", "head:adapt_0p3x", "#064e3b", "--", "Per-Task Adaptive 0.3×tk"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 7.8), sharex=True, sharey=True)

    for col, (_ds, p2_lbl, hi_lbl, ms_pfx, short, _) in enumerate(CORE_TASKS):
        def load_seq(base_dir: Path, lbl: str):
            out = {}
            for st in steps:
                sub = lbl if st == 300 else f"{lbl}-step{st}k"
                out[st] = json.loads(
                    (base_dir / "evaluations" / sub / "result.json").read_text()
                )["modes"]
            return out

        p2_seq = load_seq(runs_dir / "cvae-alpha-pass2-20261219", p2_lbl)
        hi_seq = load_seq(runs_dir / "cvae-alpha-high-20261221", hi_lbl)
        s1_seq = load_seq(runs_dir / "cvae-alpha-multiseed-20261222", f"{ms_pfx}-s1")
        s2_seq = load_seq(runs_dir / "cvae-alpha-multiseed-20261222", f"{ms_pfx}-s2")

        for row, ev_mode in enumerate(("sample/1", "mean/1")):
            ax = axes[row, col]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(True, linestyle="--", alpha=0.32, linewidth=0.8)
            ax.set_xlim(0, 308)
            ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
            ax.set_ylim(-3.0, 105.0)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            if row == 0:
                ax.set_title(short, fontsize=11.2, fontweight="bold", pad=7)

            for hname, src, color, ls, _ in head_styles:
                s0_seq = p2_seq if hname.startswith("adapt_") else hi_seq
                curves = []
                for seq in (s0_seq, s1_seq, s2_seq):
                    ys = [0.0] + [
                        float(
                            seq[st][f"{src}:{ev_mode}"]["metrics"][
                                "evaluation/overall_success"
                            ]
                        )
                        * 100.0
                        for st in steps
                    ]
                    curves.append(ys)
                arr = np.array(curves)
                mean = arr.mean(axis=0)
                ax.fill_between(
                    xs,
                    arr.min(axis=0),
                    arr.max(axis=0),
                    color=color,
                    alpha=0.09,
                )
                ax.plot(xs, mean, color=color, ls=ls, lw=2.2)

            if col == 0:
                ax.set_ylabel(
                    f"Success Rate (%) — {ev_mode}", fontsize=10.2, fontweight="bold"
                )
            if row == 1:
                ax.set_xlabel("Training Step (k)", fontsize=10.0)

    # Column-major order for ncol=3: Row 1 = Shared Fixed, Row 2 = Per-Task Adaptive.
    legend_order = [0, 3, 1, 4, 2, 5]
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=head_styles[i][2],
            ls=head_styles[i][3],
            lw=2.3,
            label=head_styles[i][4],
        )
        for i in legend_order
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
        "3-Seed Learning Curves (0–300k, Mean & Min–Max): "
        "Shared Fixed α vs. Per-Task Adaptive target_kl",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.01, 0.015, 0.99, 0.865])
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
        "--fig14-csv",
        type=Path,
        default=REPO_ROOT / "docs" / "data" / "crl_ac_alpha_fig14.csv",
        help="Path to digitized CRL+AC Fig. 14 baseline CSV",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "figures",
        help="Output directory for generated PNG figures",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    f1 = args.out_dir / "cvae_multiseed_3tasks_sensitivity.png"
    f2 = args.out_dir / "cvae_multiseed_3tasks_eval_curves.png"
    plot_multiseed_sensitivity(args.runs_dir, args.fig14_csv, f1)
    plot_multiseed_eval_curves(args.runs_dir, f2)
    for p in (f1, f2):
        print("Wrote:", p)


if __name__ == "__main__":
    main()
