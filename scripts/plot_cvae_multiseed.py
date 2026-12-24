"""Plot 3-seed (seed=0, 1, 2) Core 3 CVAE sensitivity and learning-curve figures.

Writes to `--out-dir` (default: `docs/figures/`):
  1. `cvae_multiseed_3tasks_sensitivity.png`
     Top row (3 panels): 3-seed Mean ± SD curves (+ individual seed markers)
       showing CVAE Fixed {0.3, 1.0, 3.0}, CVAE Adaptive {3x, 1x, 0.3x target_kl},
       and CRL+AC H=3/5 reference curves.
     Bottom row (2 panels): 3-seed mean-curve spread and per-seed SD whiskers
       for Max-Min Range and Best-Mean Penalty across Core 3 + 3-Task Mean.
  2. `cvae_multiseed_3tasks_eval_curves.png`
     2x3 grid of 3-seed Mean ± SD evaluation learning curves (0->300k steps,
     top: sample/1, bottom: mean/1) for all 6 heads on Core 3 tasks.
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

    fig = plt.figure(figsize=(15.4, 9.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.12, 1.0], hspace=0.52, wspace=0.38)
    top_axes = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:4]),
        fig.add_subplot(gs[0, 4:6]),
    ]
    bot_ax1 = fig.add_subplot(gs[1, 0:3])
    bot_ax2 = fig.add_subplot(gs[1, 3:6])

    x = np.array([0.0, 1.0, 2.0])
    x_labels = [
        "Low\n(1 | 0.3 | 3×tk)",
        "Mid\n(3 | 1.0 | 1×tk)",
        "High\n(10 | 3.0 | 0.3×tk)",
    ]
    colors = {
        "h3": "#7f7f7f",
        "h5": "#e67e22",
        "fix_s1": "#1f77b4",
        "fix_m1": "#5dade2",
        "adp_s1": "#16a085",
        "adp_m1": "#76d7c4",
    }

    mc_r = {k: [] for k in ("h3", "h5", "fix_s1", "fix_m1", "adp_s1", "adp_m1")}
    mc_b = {k: [] for k in ("h3", "h5", "fix_s1", "fix_m1", "adp_s1", "adp_m1")}
    ps_r_sd = {k: [] for k in ("fix_s1", "fix_m1", "adp_s1", "adp_m1")}
    ps_b_sd = {k: [] for k in ("fix_s1", "fix_m1", "adp_s1", "adp_m1")}
    ps_r_per_seed = {
        k: np.zeros((3, 3)) for k in ("fix_s1", "fix_m1", "adp_s1", "adp_m1")
    }
    ps_b_per_seed = {
        k: np.zeros((3, 3)) for k in ("fix_s1", "fix_m1", "adp_s1", "adp_m1")
    }

    handles = []

    for idx, (ax, (ds, p2_lbl, hi_lbl, ms_pfx, short, has_m8)) in enumerate(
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
            mc_r[key].append(r)
            mc_b[key].append(b)
        for key, arr in [
            ("fix_s1", fix_s1),
            ("fix_m1", fix_m1),
            ("adp_s1", adp_s1),
            ("adp_m1", adp_m1),
        ]:
            r, b = spread(arr.mean(axis=0).tolist())
            mc_r[key].append(r)
            mc_b[key].append(b)
            s_rs, s_bs = [], []
            for s in range(3):
                sr, sb = spread(arr[s].tolist())
                s_rs.append(sr)
                s_bs.append(sb)
                ps_r_per_seed[key][idx, s] = sr
                ps_b_per_seed[key][idx, s] = sb
            ps_r_sd[key].append(float(np.std(s_rs, ddof=1)))
            ps_b_sd[key].append(float(np.std(s_bs, ddof=1)))

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.set_ylim(-3, 114)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.3)
        ax.set_xlim(-0.25, 2.25)
        ax.set_title(
            f"{short} (3 seeds)",
            fontsize=11.2,
            fontweight="bold",
            fontfamily="monospace",
            pad=6,
        )

        (l1,) = ax.plot(
            x,
            h3,
            color=colors["h3"],
            ls=":",
            marker="s",
            ms=5.0,
            lw=1.7,
            label="CRL+AC H=3 {1,3,10} (3 seeds)",
        )
        (l2,) = ax.plot(
            x,
            h5,
            color=colors["h5"],
            ls="-.",
            marker="^",
            ms=5.8,
            lw=2.0,
            label="CRL+AC H=5 {1,3,10} (3 seeds)",
        )

        fm, fs = fix_s1.mean(axis=0), fix_s1.std(axis=0, ddof=1)
        ax.fill_between(
            x,
            np.clip(fm - fs, 0, 100),
            np.clip(fm + fs, 0, 100),
            color=colors["fix_s1"],
            alpha=0.14,
        )
        (l3,) = ax.plot(
            x,
            fm,
            color=colors["fix_s1"],
            ls="-",
            marker="o",
            ms=6.0,
            lw=2.3,
            label="CVAE Fixed {0.3,1,3} s1 (Mean±SD)",
        )
        for s_i, jit in enumerate((-0.05, 0.0, 0.05)):
            ax.scatter(
                x + jit, fix_s1[s_i], color=colors["fix_s1"], s=18, alpha=0.55, zorder=4
            )

        fmm = fix_m1.mean(axis=0)
        (l4,) = ax.plot(
            x,
            fmm,
            color=colors["fix_s1"],
            ls="--",
            marker="D",
            ms=4.8,
            lw=1.7,
            alpha=0.82,
            label="CVAE Fixed {0.3,1,3} m1 (Mean)",
        )

        am, asd = adp_s1.mean(axis=0), adp_s1.std(axis=0, ddof=1)
        ax.fill_between(
            x,
            np.clip(am - asd, 0, 100),
            np.clip(am + asd, 0, 100),
            color=colors["adp_s1"],
            alpha=0.16,
        )
        (l5,) = ax.plot(
            x,
            am,
            color=colors["adp_s1"],
            ls="-",
            marker="o",
            ms=6.0,
            lw=2.3,
            label="CVAE Adapt {3×,1×,0.3×tk} s1 (Mean±SD)",
        )
        for s_i, jit in enumerate((-0.05, 0.0, 0.05)):
            ax.scatter(
                x + jit, adp_s1[s_i], color=colors["adp_s1"], s=18, alpha=0.55, zorder=4
            )

        amm = adp_m1.mean(axis=0)
        (l6,) = ax.plot(
            x,
            amm,
            color=colors["adp_s1"],
            ls="--",
            marker="D",
            ms=4.8,
            lw=1.7,
            alpha=0.82,
            label="CVAE Adapt {3×,1×,0.3×tk} m1 (Mean)",
        )

        if has_m8:
            fix_m8, _ = load_3seed_endpoint(
                runs_dir, p2_lbl, hi_lbl, ms_pfx, "mean/8"
            )
            (l7,) = ax.plot(
                x,
                fix_m8.mean(axis=0),
                color="#8e44ad",
                ls=":",
                marker="*",
                ms=8.5,
                lw=1.5,
                label="CVAE Fixed mean/8 (4×4, 3-seed Mean)",
            )
            if not handles:
                handles = [l1, l2, l3, l4, l5, l6, l7]

        badge = (
            f"3-seed mean-curve s1 range\n"
            f"H5: {mc_r['h5'][-1]:.1f} | Fix: {mc_r['fix_s1'][-1]:.1f} | "
            f"Adp: {mc_r['adp_s1'][-1]:.1f} pp"
        )
        if ds == "cube-single-noisy-v0":
            bx, by, ha, va = 0.03, 0.04, "left", "bottom"
        elif ds == "puzzle-4x4-play-v0":
            bx, by, ha, va = 0.50, 0.98, "center", "top"
        else:
            bx, by, ha, va = 0.97, 0.98, "right", "top"
        ax.text(
            bx,
            by,
            badge,
            transform=ax.transAxes,
            fontsize=7.8,
            ha=ha,
            va=va,
            bbox=dict(
                boxstyle="round,pad=0.26",
                facecolor="white",
                edgecolor="#cccccc",
                alpha=0.92,
            ),
        )
        if idx == 0:
            ax.set_ylabel("Success Rate (%)", fontsize=10.5, fontweight="bold")

    names = [t[4] for t in CORE_TASKS] + ["3-Task Mean"]
    bar_specs = [
        ("h3", "CRL+AC H=3 {1,3,10}", colors["h3"]),
        ("h5", "CRL+AC H=5 {1,3,10}", colors["h5"]),
        ("fix_s1", "CVAE Fixed {0.3,1,3} s1", colors["fix_s1"]),
        ("fix_m1", "CVAE Fixed {0.3,1,3} m1", colors["fix_m1"]),
        ("adp_s1", "CVAE Adapt {3×,1×,0.3×tk} s1", colors["adp_s1"]),
        ("adp_m1", "CVAE Adapt {3×,1×,0.3×tk} m1", colors["adp_m1"]),
    ]

    for key in mc_r:
        mc_r[key].append(float(np.mean(mc_r[key])))
        mc_b[key].append(float(np.mean(mc_b[key])))
    for key in ps_r_sd:
        seed_means_r = ps_r_per_seed[key].mean(axis=0)
        seed_means_b = ps_b_per_seed[key].mean(axis=0)
        ps_r_sd[key].append(float(np.std(seed_means_r, ddof=1)))
        ps_b_sd[key].append(float(np.std(seed_means_b, ddof=1)))

    bx_pos = np.arange(len(names), dtype=float)
    bx_pos[-1] += 0.28
    width = 0.132

    for ax, data_dict, sd_dict, title, ylabel in [
        (
            bot_ax1,
            mc_r,
            ps_r_sd,
            "3-Seed Mean-Curve Max − Min Spread (Whiskers = Per-Seed SD)",
            "Range (percentage points)",
        ),
        (
            bot_ax2,
            mc_b,
            ps_b_sd,
            "3-Seed Mean-Curve Best − Mean Penalty (Whiskers = Per-Seed SD)",
            "Best − Mean (percentage points)",
        ),
    ]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ymax = max(max(v) for v in data_dict.values()) * 1.24
        for i, (key, label, col) in enumerate(bar_specs):
            vals = data_dict[key]
            offset = (i - (len(bar_specs) - 1) / 2) * width
            yerr = sd_dict[key] if key in sd_dict else None
            bars = ax.bar(
                bx_pos + offset,
                vals,
                width=width * 0.88,
                color=col,
                label=label,
                yerr=yerr,
                capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": "#333333", "alpha": 0.8},
            )
            mean_bar = bars[-1]
            top_y = mean_bar.get_height() + (yerr[-1] if yerr else 0.0) + ymax * 0.015
            ax.text(
                mean_bar.get_x() + mean_bar.get_width() / 2,
                top_y,
                f"{vals[-1]:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.1,
                fontweight="bold",
                rotation=90,
            )
        ax.axvline(len(names) - 1.36, color="#bbbbbb", linestyle="--", linewidth=1.0)
        ax.set_xticks(bx_pos)
        ax.set_xticklabels(names, fontsize=9.2)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(0, ymax)

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=4,
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=8.3,
    )
    bar_handles, bar_labels = bot_ax1.get_legend_handles_labels()
    fig.legend(
        bar_handles,
        bar_labels,
        loc="center",
        bbox_to_anchor=(0.5, 0.478),
        ncol=6,
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=7.9,
    )
    fig.suptitle(
        "3-Seed Confirmation (seed=0, 1, 2): Shared Fixed α {0.3, 1, 3} "
        "vs. Adaptive target_kl vs. CRL+AC (Core 3 Tasks)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.010,
        "Each seed: 50 paired episodes/goal (750 ep/task over 3 seeds). Shared fixed "
        "α ≥ 1.0 collapses puzzle-4x4-play on every seed (60.1–67.7 pp drop), while "
        "Adapt 0.3×tk hits 89.7±3.3% (s1) / 84.3±6.6% (m1).\n"
        "Methodological note: CRL+AC {1,3,10} and CVAE Fixed {0.3,1,3} sweep shared "
        "linear α, whereas CVAE Adapt sweeps per-task centered target_kl (nonlinear "
        "dual map); bottom bars report per-grid spread, not equivalent linear widths.",
        ha="center",
        fontsize=8.0,
        color="#444444",
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.842, bottom=0.105)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_multiseed_eval_curves(runs_dir: Path, out_path: Path):
    """2x3 grid of 3-seed Mean ± SD 0->300k evaluation curves."""
    steps = [50, 100, 150, 200, 250, 300]
    xs = np.array([0] + steps)

    head_styles = [
        ("adapt_3x", "head:adapt_3x", "#16a085", ":", "Adapt 3×tk (loose)"),
        ("adapt_1x", "actor", "#0d9488", "--", "Adapt 1×tk (default)"),
        ("adapt_0p3x", "head:adapt_0p3x", "#065f46", "-", "Adapt 0.3×tk (tight)"),
        ("fixed_0p3", "head:fixed_0p3", "#60a5fa", ":", "Fixed α=0.3"),
        ("fixed_1p0", "head:fixed_1p0", "#2563eb", "--", "Fixed α=1.0"),
        ("fixed_3p0", "head:fixed_3p0", "#1e3a8a", "-", "Fixed α=3.0"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.0), sharex=True)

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
            ax.grid(True, linestyle="--", alpha=0.42, linewidth=0.8)
            ax.set_xlim(0, 310)
            ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
            if row == 0:
                ax.set_title(
                    f"{short} (3 seeds)",
                    fontsize=11.2,
                    fontweight="bold",
                    fontfamily="monospace",
                    pad=6,
                )

            ymax = 0.1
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
                        for st in steps
                    ]
                    curves.append(ys)
                arr = np.array(curves)
                mean = arr.mean(axis=0)
                sd = arr.std(axis=0, ddof=1)
                ax.fill_between(
                    xs,
                    np.clip(mean - sd, 0.0, 1.0),
                    np.clip(mean + sd, 0.0, 1.0),
                    color=color,
                    alpha=0.11,
                )
                ax.plot(xs, mean, color=color, ls=ls, lw=2.1)
                ymax = max(ymax, float(np.max(mean + sd)))

            top = min(1.06, max(0.45, ymax * 1.08))
            ax.set_ylim(-0.02 * top, top)
            if col == 0:
                ax.set_ylabel(
                    f"Success Rate ({ev_mode})", fontsize=10.2, fontweight="bold"
                )
            if row == 1:
                ax.set_xlabel("Step (k)", fontsize=10)

    legend_handles = [
        Line2D([0], [0], color=color, ls=ls, lw=2.2, label=lbl)
        for _, _, color, ls, lbl in head_styles
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=6,
        frameon=True,
        edgecolor="#bbbbbb",
        fontsize=8.6,
    )
    fig.suptitle(
        "3-Seed Evaluation Learning Curves (0–300k Steps, Mean ± SD): "
        "CVAE Fixed {0.3, 1, 3} vs. Adaptive target_kl",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        "Shaded bands show ±1 SD across seed=0, 1, 2 (50k–250k: 10 ep/goal; "
        "300k: 50 ep/goal paired CPU eval). Note universal slow-start of Fixed "
        "α=0.3 at 50k on cube-single-noisy & universal collapse of Fixed α≥1.0 "
        "on puzzle-4x4-play.",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )
    plt.tight_layout(rect=[0.01, 0.035, 0.99, 0.885])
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
