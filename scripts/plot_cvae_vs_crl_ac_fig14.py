"""Plot CVAE alpha sensitivity curves (Pass 2 + Phase 3A) and CRL+AC Fig. 14 references.

Reads verified local CSV/JSON artifacts directly (no hardcoded evaluation scores)
and writes PNG figures to `--out-dir` (default: `docs/figures/`).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

TASKS = [
    # Top row: Play (kl_weight=0.01)
    {
        "dataset": "puzzle-4x4-play-v0",
        "title": "puzzle-4x4-play (Play, H=5)",
        "label": "puzzle-4x4-play-p2-s0",
        "kl_w": 0.01,
        "tk_1x": 0.25,
        "alpha_star": 0.0535,
        "has_m8": True,
    },
    {
        "dataset": "scene-play-v0",
        "title": "scene-play (Play, H=5)",
        "label": "scene-play-p2-s0",
        "kl_w": 0.01,
        "tk_1x": 0.15,
        "alpha_star": 0.1442,
        "has_m8": False,
    },
    {
        "dataset": "cube-single-play-v0",
        "title": "cube-single-play (Play, H=5)",
        "label": "cube-single-play-p2-s0",
        "kl_w": 0.01,
        "tk_1x": 0.15,
        "alpha_star": 0.3172,
        "has_m8": False,
    },
    # Bottom row: Noisy (kl_weight=0.1)
    {
        "dataset": "puzzle-4x4-noisy-v0",
        "title": "puzzle-4x4-noisy (Noisy, H=5)",
        "label": "puzzle-4x4-noisy-p2-s0",
        "kl_w": 0.1,
        "tk_1x": 0.25,
        "alpha_star": 0.0922,
        "has_m8": True,
    },
    {
        "dataset": "cube-single-noisy-v0",
        "title": "cube-single-noisy (Noisy, H=5)",
        "label": "cube-single-noisy-p2-s0",
        "kl_w": 0.1,
        "tk_1x": 0.10,
        "alpha_star": 0.5622,
        "has_m8": False,
    },
    {
        "dataset": "puzzle-3x3-noisy-v0",
        "title": "puzzle-3x3-noisy (Noisy, H=5*)",
        "label": "puzzle-3x3-noisy-p2-s0",
        "kl_w": 0.1,
        "tk_1x": 0.15,
        "alpha_star": 0.6146,
        "has_m8": False,
    },
]


def load_fig14(csv_path: Path):
    data = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["H"]))
            vals = [
                float(row["alpha_1_pct"]),
                float(row["alpha_3_pct"]),
                float(row["alpha_10_pct"]),
            ]
            data[key] = {
                "vals": vals,
                "range": float(row["range_pp"]),
                "bmm": float(row["best_minus_mean_pp"]),
            }
    return data


def load_cvae_pass2(p2_root: Path):
    results = {}
    for spec in TASKS:
        label = spec["label"]
        ev = json.loads((p2_root / "evaluations" / label / "result.json").read_text())
        summ = json.loads((p2_root / "training" / label / "summary.json").read_text())

        def get_score(src, mode):
            return (
                ev["modes"][f"{src}:{mode}"]["metrics"]["evaluation/overall_success"]
                * 100.0
            )

        fixed_heads = ["fixed_0p3x", "fixed_1x", "fixed_3x"]
        # Ordered from Loose (high target_kl -> low alpha)
        # to Tight (low target_kl -> high alpha)
        adapt_heads = ["adapt_3x", "adapt_1x", "adapt_0p3x"]

        def src_name(h):
            return "actor" if h == "adapt_1x" else f"head:{h}"

        entry = {
            "fixed_alpha": [
                summ["heads"][h]["train"]["alpha_median"] for h in fixed_heads
            ],
            "adapt_alpha": [
                summ["heads"][h]["train"]["alpha_median"] for h in adapt_heads
            ],
            "fixed_s1": [get_score(src_name(h), "sample/1") for h in fixed_heads],
            "fixed_m1": [get_score(src_name(h), "mean/1") for h in fixed_heads],
            "adapt_s1": [get_score(src_name(h), "sample/1") for h in adapt_heads],
            "adapt_m1": [get_score(src_name(h), "mean/1") for h in adapt_heads],
            "prior_s1": summ["prior_eval_overall_success"]["sample/1"] * 100.0,
            "prior_m1": summ["prior_eval_overall_success"]["mean/1"] * 100.0,
        }
        if spec["has_m8"]:
            entry["fixed_m8"] = [get_score(src_name(h), "mean/8") for h in fixed_heads]
            entry["adapt_m8"] = [get_score(src_name(h), "mean/8") for h in adapt_heads]
        results[spec["dataset"]] = entry
    return results


def span_metrics(vals):
    best = max(vals)
    return best - min(vals), best - (sum(vals) / len(vals))


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.45, linewidth=0.8)
    ax.set_ylim(-3, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])


def plot_fig1_relative_span(fig14, cvae, out_path: Path):
    """2x3 grid comparing 10x regularization sweeps (Loose -> Mid -> Tight)."""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), sharey=True)
    x = np.array([0, 1, 2])
    short_labels = ["Loose\n(1 | 0.3×)", "Mid\n(3 | 1×)", "Tight\n(10 | 3×)"]

    colors = {
        "h3": "#7f7f7f",  # slate gray
        "h5": "#e67e22",  # orange
        "fix": "#1f77b4",  # blue
        "adp": "#16a085",  # teal
    }

    handles_for_legend = []

    for ax, spec in zip(axes.flat, TASKS):
        ds = spec["dataset"]
        h3 = fig14[(ds, 3)]["vals"]
        h5 = fig14[(ds, 5)]["vals"]
        cv = cvae[ds]

        style_axes(ax)
        (l_h3,) = ax.plot(
            x,
            h3,
            color=colors["h3"],
            linestyle=":",
            marker="s",
            markersize=5.5,
            linewidth=1.8,
            alpha=0.85,
            label="CRL+AC H=3 (paper, α=1/3/10)",
        )
        (l_h5,) = ax.plot(
            x,
            h5,
            color=colors["h5"],
            linestyle="-.",
            marker="^",
            markersize=6.0,
            linewidth=2.1,
            alpha=0.95,
            label="CRL+AC H=5 (paper, α=1/3/10)",
        )
        (l_fs1,) = ax.plot(
            x,
            cv["fixed_s1"],
            color=colors["fix"],
            linestyle="-",
            marker="o",
            markersize=6.2,
            linewidth=2.3,
            label="CVAE Fixed α (sample/1)",
        )
        (l_fm1,) = ax.plot(
            x,
            cv["fixed_m1"],
            color=colors["fix"],
            linestyle="--",
            marker="D",
            markersize=5.2,
            linewidth=1.7,
            alpha=0.85,
            label="CVAE Fixed α (mean/1)",
        )
        (l_as1,) = ax.plot(
            x,
            cv["adapt_s1"],
            color=colors["adp"],
            linestyle="-",
            marker="o",
            markersize=6.2,
            linewidth=2.3,
            label="CVAE Adaptive target_kl (sample/1)",
        )
        (l_am1,) = ax.plot(
            x,
            cv["adapt_m1"],
            color=colors["adp"],
            linestyle="--",
            marker="D",
            markersize=5.2,
            linewidth=1.7,
            alpha=0.85,
            label="CVAE Adaptive target_kl (mean/1)",
        )
        l_prior = ax.axhline(
            cv["prior_s1"],
            color="#95a5a6",
            linestyle=":",
            linewidth=1.1,
            alpha=0.8,
            label="CVAE Prior (sample/1)",
        )

        if spec["has_m8"]:
            (l_m8_f,) = ax.plot(
                x,
                cv["fixed_m8"],
                color=colors["fix"],
                linestyle="",
                marker="*",
                markersize=8.5,
                alpha=0.9,
                label="CVAE Fixed mean/8 (4×4)",
            )
            (l_m8_a,) = ax.plot(
                x,
                cv["adapt_m8"],
                color=colors["adp"],
                linestyle="",
                marker="*",
                markersize=8.5,
                alpha=0.9,
                label="CVAE Adaptive mean/8 (4×4)",
            )
            if not handles_for_legend:
                handles_for_legend = [
                    l_h3,
                    l_h5,
                    l_fs1,
                    l_fm1,
                    l_as1,
                    l_am1,
                    l_m8_f,
                    l_m8_a,
                    l_prior,
                ]

        ax.set_title(spec["title"], fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=9)
        ax.set_xlim(-0.22, 2.22)

        r_h5, _ = span_metrics(h5)
        r_fs1, _ = span_metrics(cv["fixed_s1"])
        r_as1, _ = span_metrics(cv["adapt_s1"])
        badge = f"10× range (s1)\nH=5: {r_h5:.0f} | Fix: {r_fs1:.0f} | Adp: {r_as1:.0f} pp"
        if ds == "cube-single-play-v0":
            bx, by, ha, va = 0.97, 0.04, "right", "bottom"
        elif ds == "cube-single-noisy-v0":
            bx, by, ha, va = 0.03, 0.04, "left", "bottom"
        else:
            bx, by, ha, va = 0.03, 0.96, "left", "top"
        ax.text(
            bx,
            by,
            badge,
            transform=ax.transAxes,
            fontsize=8.0,
            va=va,
            ha=ha,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor="white",
                edgecolor="#cccccc",
                alpha=0.88,
            ),
        )

    axes[0, 0].set_ylabel("Success Rate (%) — Play Tasks", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_ylabel(
        "Success Rate (%) — Noisy Tasks", fontsize=10.5, fontweight="bold"
    )
    fig.supxlabel(
        "Regularization Strength across 10× Span   "
        "(CRL+AC: shared α ∈ {1, 3, 10}  |  CVAE: per-task {0.3×, 1×, 3×} α* "
        "or {3×, 1×, 0.3×} target_kl)",
        fontsize=10,
        y=0.055,
    )
    fig.suptitle(
        "Regularization Sensitivity (10× Span): CVAE (Fixed α & Adaptive target_kl, "
        "seed=0) vs. CRL+AC (Paper Fig. 14)",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    fig.legend(
        handles=handles_for_legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=5,
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=8.6,
    )
    fig.text(
        0.5,
        0.012,
        "* Note: puzzle-3x3-noisy uses unified binary_nce (critic AUC 0.75, ceiling "
        "~19%) with Scheme B center target_kl=0.15. CRL+AC Fig. 14 uses a shared "
        "{1,3,10} grid (3 seeds, 1M); CVAE uses 6-head shared-rep (seed=0, 300k, "
        "50 ep/goal).",
        ha="center",
        fontsize=8.0,
        color="#555555",
    )
    plt.tight_layout(rect=[0.01, 0.075, 0.99, 0.87])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def load_cvae_high_alpha(hi_root: Path):
    """Load optional Phase 3A high-alpha runs (50-ep merged summary/result)."""
    mapping = {
        "puzzle-4x4-play-v0": (
            "puzzle-4x4-play-hi-s0",
            ["fixed_0p3", "fixed_0p5", "fixed_1p0", "fixed_3p0"],
        ),
        "scene-play-v0": (
            "scene-play-hi-s0",
            ["fixed_0p3", "fixed_1p0", "fixed_3p0", "fixed_10p0"],
        ),
        "cube-single-noisy-v0": (
            "cube-single-noisy-hi-s0",
            ["fixed_0p3", "fixed_1p0", "fixed_3p0", "fixed_10p0"],
        ),
        "puzzle-4x4-noisy-v0": (
            "puzzle-4x4-noisy-hi-s0",
            ["fixed_0p3", "fixed_1p0", "fixed_3p0", "fixed_10p0"],
        ),
        "cube-single-play-v0": (
            "cube-single-play-hi-s0",
            ["fixed_0p3", "fixed_1p0", "fixed_3p0", "fixed_10p0"],
        ),
    }
    out = {}
    if not hi_root.is_dir():
        return out
    for ds, (label, fixed_heads) in mapping.items():
        ev_path = hi_root / "evaluations" / label / "result.json"
        summ_path = hi_root / "training" / label / "summary.json"
        if not (ev_path.is_file() and summ_path.is_file()):
            continue
        ev = json.loads(ev_path.read_text())
        summ = json.loads(summ_path.read_text())

        def get_score(src, mode):
            return (
                ev["modes"][f"{src}:{mode}"]["metrics"]["evaluation/overall_success"]
                * 100.0
            )

        entry = {
            "fixed_alpha": [
                summ["heads"][h]["train"]["alpha_median"] for h in fixed_heads
            ],
            "fixed_s1": [get_score(f"head:{h}", "sample/1") for h in fixed_heads],
            "fixed_m1": [get_score(f"head:{h}", "mean/1") for h in fixed_heads],
            "adapt_0p1x_alpha": summ["heads"]["adapt_0p1x"]["train"]["alpha_median"],
            "adapt_0p1x_s1": get_score("head:adapt_0p1x", "sample/1"),
            "adapt_0p1x_m1": get_score("head:adapt_0p1x", "mean/1"),
        }
        if f"head:{fixed_heads[0]}:mean/8" in ev["modes"]:
            entry["fixed_m8"] = [get_score(f"head:{h}", "mean/8") for h in fixed_heads]
            entry["adapt_0p1x_m8"] = get_score("head:adapt_0p1x", "mean/8")
        out[ds] = entry
    return out


def plot_fig2_absolute_alpha(cvae, out_path: Path, hi=None):
    """2x3 grid on shared log-scale absolute alpha axis combining Pass 2 + Phase 3A."""
    hi = hi or {}
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.5), sharey=True, sharex=True)
    colors = {"fix": "#1f77b4", "adp": "#16a085"}
    handles = []

    for ax, spec in zip(axes.flat, TASKS):
        ds = spec["dataset"]
        cv = cvae[ds]
        hd = hi.get(ds)
        style_axes(ax)
        ax.set_xscale("log")
        ax.set_xlim(0.012, 14.0)
        ax.set_xticks([0.02, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))

        band = ax.axvspan(
            0.25,
            0.50,
            color="#f1c40f",
            alpha=0.14,
            label="Cross-task overlap band [0.25, 0.50]",
        )

        fix_pts = list(zip(cv["fixed_alpha"], cv["fixed_s1"], cv["fixed_m1"]))
        if hd:
            fix_pts.extend(zip(hd["fixed_alpha"], hd["fixed_s1"], hd["fixed_m1"]))
        fix_pts.sort(key=lambda t: t[0])
        fa, fs1, fm1 = zip(*fix_pts)

        adp_pts = list(zip(cv["adapt_alpha"], cv["adapt_s1"], cv["adapt_m1"]))
        diverged_note = None
        if hd:
            a01 = hd["adapt_0p1x_alpha"]
            if a01 <= 12.0:
                adp_pts.append((a01, hd["adapt_0p1x_s1"], hd["adapt_0p1x_m1"]))
            else:
                diverged_note = "adapt_0p1x: KL floor hit\nα→∞, s1/m1=0%"
        adp_pts.sort(key=lambda t: t[0])
        aa, as1, am1 = zip(*adp_pts)

        (l1,) = ax.plot(
            fa,
            fs1,
            color=colors["fix"],
            linestyle="-",
            marker="o",
            markersize=6.0,
            linewidth=2.2,
            label="Fixed α (sample/1)",
        )
        (l2,) = ax.plot(
            fa,
            fm1,
            color=colors["fix"],
            linestyle="--",
            marker="D",
            markersize=4.8,
            linewidth=1.7,
            alpha=0.85,
            label="Fixed α (mean/1)",
        )
        (l3,) = ax.plot(
            aa,
            as1,
            color=colors["adp"],
            linestyle="-",
            marker="o",
            markersize=6.0,
            linewidth=2.2,
            label="Adaptive at converged α* (sample/1)",
        )
        (l4,) = ax.plot(
            aa,
            am1,
            color=colors["adp"],
            linestyle="--",
            marker="D",
            markersize=4.8,
            linewidth=1.7,
            alpha=0.85,
            label="Adaptive at converged α* (mean/1)",
        )
        l5 = ax.axhline(
            cv["prior_s1"],
            color="#95a5a6",
            linestyle=":",
            linewidth=1.1,
            label="BC Prior (sample/1)",
        )

        if spec["has_m8"]:
            fm8_pts = list(zip(cv["fixed_alpha"], cv["fixed_m8"]))
            if hd and "fixed_m8" in hd:
                fm8_pts.extend(zip(hd["fixed_alpha"], hd["fixed_m8"]))
            fm8_pts.sort(key=lambda t: t[0])
            fm8_x, fm8_y = zip(*fm8_pts)
            (l6,) = ax.plot(
                fm8_x,
                fm8_y,
                color=colors["fix"],
                linestyle=":",
                marker="*",
                markersize=8.5,
                linewidth=1.4,
                alpha=0.9,
                label="Fixed α mean/8 (4×4)",
            )
            am8_pts = list(zip(cv["adapt_alpha"], cv["adapt_m8"]))
            if hd and "adapt_0p1x_m8" in hd and hd["adapt_0p1x_alpha"] <= 12.0:
                am8_pts.append((hd["adapt_0p1x_alpha"], hd["adapt_0p1x_m8"]))
            am8_pts.sort(key=lambda t: t[0])
            am8_x, am8_y = zip(*am8_pts)
            (l7,) = ax.plot(
                am8_x,
                am8_y,
                color=colors["adp"],
                linestyle=":",
                marker="*",
                markersize=8.5,
                linewidth=1.4,
                alpha=0.9,
                label="Adaptive mean/8 (4×4)",
            )
            if not handles:
                handles = [l1, l2, l3, l4, l6, l7, band, l5]

        ax.axvline(
            spec["alpha_star"], color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.5
        )
        ax.set_title(
            f"{spec['title']}\nPass-1 α*={spec['alpha_star']:.3f} (tk={spec['tk_1x']})",
            fontsize=10.2,
            fontweight="bold",
            pad=6,
        )

        if ds == "puzzle-4x4-play-v0":
            note = "Peak @0.3; cliff @0.5–3.0\n(m8 stays 84% @1.0)\n" + (
                diverged_note or ""
            )
            bx, by, ha, va = 0.98, 0.97, "right", "top"
        elif ds == "scene-play-v0":
            note = "Plateau 0.14–1.0;\ncliff @3.0–10.0\nadapt 0.1×tk → α=0.82 (m1 45%)"
            bx, by, ha, va = 0.03, 0.97, "left", "top"
        elif ds == "cube-single-noisy-v0":
            note = "s1 cliff @1.0–3.0;\nm1 holds 94% @3.0, drops @10"
            bx, by, ha, va = 0.03, 0.04, "left", "bottom"
        elif ds == "cube-single-play-v0":
            note = "Peak @1.0 (s1 94%, m1 95%);\ns1 cliff @3–10, m1 holds 90% @3"
            bx, by, ha, va = 0.03, 0.04, "left", "bottom"
        elif ds == "puzzle-4x4-noisy-v0":
            note = "Peak @0.09–0.3; cliff @1.0–3.0\n(m8 peaks 78% @0.3, 60% @1.0)"
            bx, by, ha, va = 0.97, 0.97, "right", "top"
        else:
            note = "Unified binary_nce\n(19% ceiling)"
            bx, by, ha, va = 0.97, 0.97, "right", "top"

        ax.text(
            bx,
            by,
            note,
            transform=ax.transAxes,
            fontsize=7.8,
            va=va,
            ha=ha,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                edgecolor="#cccccc",
                alpha=0.9,
            ),
        )

    axes[0, 0].set_ylabel("Success Rate (%) — Play Tasks", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_ylabel(
        "Success Rate (%) — Noisy Tasks", fontsize=10.5, fontweight="bold"
    )
    fig.supxlabel(
        "Absolute KL Weight α (log scale; adaptive heads plotted at tail-20% median α*)",
        fontsize=10.5,
        y=0.045,
    )
    fig.suptitle(
        "CVAE Full Left-to-Right Inverted-U vs. Absolute α "
        "(Pass 2 + Phase 3A High-α Probe, 50 ep/goal, seed=0)",
        fontsize=12.8,
        fontweight="bold",
        y=0.975,
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=4,
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=8.6,
    )
    plt.tight_layout(rect=[0.01, 0.06, 0.99, 0.865])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_fig3_range_summary(fig14, cvae, out_path: Path):
    """Side-by-side bar chart of Range (Max-Min) and Best-Mean across 5 valid tasks."""
    valid_tasks = [t for t in TASKS if t["dataset"] != "puzzle-3x3-noisy-v0"]
    names = [t["dataset"].replace("-v0", "") for t in valid_tasks] + ["5-Task Mean"]

    series = {
        "CRL+AC H=3 (1/3/10)": ([], []),
        "CRL+AC H=5 (1/3/10)": ([], []),
        "CVAE Fixed s1 (0.3/1/3×)": ([], []),
        "CVAE Fixed m1 (0.3/1/3×)": ([], []),
        "CVAE Adapt s1 (3/1/0.3×)": ([], []),
        "CVAE Adapt m1 (3/1/0.3×)": ([], []),
    }
    bar_colors = ["#95a5a6", "#e67e22", "#1f77b4", "#6baed6", "#16a085", "#76d7c4"]

    for t in valid_tasks:
        ds = t["dataset"]
        series["CRL+AC H=3 (1/3/10)"][0].append(fig14[(ds, 3)]["range"])
        series["CRL+AC H=3 (1/3/10)"][1].append(fig14[(ds, 3)]["bmm"])
        series["CRL+AC H=5 (1/3/10)"][0].append(fig14[(ds, 5)]["range"])
        series["CRL+AC H=5 (1/3/10)"][1].append(fig14[(ds, 5)]["bmm"])
        for k, key in [
            ("CVAE Fixed s1 (0.3/1/3×)", "fixed_s1"),
            ("CVAE Fixed m1 (0.3/1/3×)", "fixed_m1"),
            ("CVAE Adapt s1 (3/1/0.3×)", "adapt_s1"),
            ("CVAE Adapt m1 (3/1/0.3×)", "adapt_m1"),
        ]:
            rng, bmm = span_metrics(cvae[ds][key])
            series[k][0].append(rng)
            series[k][1].append(bmm)

    for k in series:
        r_vals, b_vals = series[k]
        r_vals.append(float(np.mean(r_vals)))
        b_vals.append(float(np.mean(b_vals)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))
    x = np.arange(len(names), dtype=float)
    x[-1] += 0.25
    n_s = len(series)
    width = 0.135

    for ax, metric_idx, title, ylabel in [
        (
            ax1,
            0,
            "Max − Min Spread over 10× Span (Lower = More Robust)",
            "Range (percentage points)",
        ),
        (
            ax2,
            1,
            "Best − Mean Penalty over 10× Span (Lower = More Robust)",
            "Best − Mean (percentage points)",
        ),
    ]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ymax = max(series["CRL+AC H=5 (1/3/10)"][metric_idx]) * 1.18
        for i, ((label, pair), col) in enumerate(zip(series.items(), bar_colors)):
            vals = pair[metric_idx]
            offset = (i - (n_s - 1) / 2) * width
            bars = ax.bar(x + offset, vals, width=width * 0.90, color=col, label=label)
            mean_bar = bars[-1]
            ax.text(
                mean_bar.get_x() + mean_bar.get_width() / 2,
                mean_bar.get_height() + ymax * 0.015,
                f"{vals[-1]:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                rotation=90,
            )
        ax.axvline(len(names) - 1.38, color="#bbbbbb", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=16, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(0, ymax)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=6,
        frameon=True,
        edgecolor="#dddddd",
        fontsize=8.5,
    )
    fig.suptitle(
        "Sensitivity Summary Across 5 Valid-Ceiling Tasks "
        "(Excluding puzzle-3x3-noisy 19% Ceiling)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.88])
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
    parser.add_argument(
        "--plots",
        choices=("all", "absolute", "relative", "bars"),
        default="absolute",
        help="Which figure(s) to render (default: absolute)",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cvae = load_cvae_pass2(args.runs_dir / "cvae-alpha-pass2-20261219")
    written = []

    if args.plots in ("all", "absolute"):
        hi = load_cvae_high_alpha(args.runs_dir / "cvae-alpha-high-20261221")
        f_abs = args.out_dir / "cvae_absolute_alpha_curves.png"
        plot_fig2_absolute_alpha(cvae, f_abs, hi=hi)
        written.append(f_abs)

    if args.plots in ("all", "relative", "bars"):
        fig14 = load_fig14(args.fig14_csv)
        if args.plots in ("all", "relative"):
            f_rel = args.out_dir / "cvae_vs_crl_ac_fig14_sensitivity.png"
            plot_fig1_relative_span(fig14, cvae, f_rel)
            written.append(f_rel)
        if args.plots in ("all", "bars"):
            f_bar = args.out_dir / "cvae_vs_crl_ac_range_bars.png"
            plot_fig3_range_summary(fig14, cvae, f_bar)
            written.append(f_bar)

    for p in written:
        print("Wrote:", p)


if __name__ == "__main__":
    main()
