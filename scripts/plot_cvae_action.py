"""Render exported CVAE action CSVs with Matplotlib (optional, no JAX required)."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

NAMES = {
    f"{family}_{data}": f"{family.replace('_', ' ').title().replace('X', '×')} {data.title()}"
    for family in (
        "cube_single",
        "cube_double",
        "cube_triple",
        "cube_quadruple",
        "puzzle_3x3",
        "puzzle_4x4",
        "puzzle_4x5",
        "puzzle_4x6",
        "scene",
    )
    for data in ("play", "noisy")
}
COLORS = {
    "baseline": "#3264ad",
    "half": "#13806f",
    "double": "#bb581d",
    "quad": "#a3275f",
    "oct": "#6b7f1a",
    "hex": "#222222",
    "slow": "#8555af",
}
LABELS = {
    "baseline": "Baseline",
    "half": "½ target KL",
    "double": "2× target KL",
    "quad": "4× target KL",
    "oct": "8× target KL",
    "hex": "16× target KL",
    "slow": "Actor LR 0.0001",
}
INK = "#16263e"
GRAY = "#617286"


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def curves(folder):
    rows = read(folder / "curves.csv")
    selected = {
        (r["environment"], r["setting"], int(r["step"]))
        for r in read(folder / "evaluations.csv")
        if r["phase"] == "fresh"
    }
    names = [n for n in NAMES if any(r["environment"] == n for r in rows)]
    count = len(names) // 4 + 1
    height = 4 * count
    fig, axes = plt.subplots(count, 4, figsize=(16, height), squeeze=False)
    fig.subplots_adjust(
        left=0.055,
        right=0.985,
        bottom=0.8 / height,
        top=1 - 1.68 / height,
        wspace=0.28,
        hspace=0.49,
    )
    fig.text(
        0.055,
        1 - 0.56 / height,
        "CVAE direct action  /  Training rollouts",
        size=21,
        weight="bold",
    )
    fig.text(
        0.055,
        1 - 0.96 / height,
        "Success across five tasks  ·  10 episodes per task every 50k steps  ·  Training and rollout seed 0",
        size=12,
        color=GRAY,
    )
    for ax in axes.flat[len(names) :]:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        subset = [r for r in rows if r["environment"] == name]
        ax.set_title(NAMES[name], loc="left", size=13, pad=9, weight="bold")
        ax.grid(axis="y", color="#e1e7ec")
        ax.set_axisbelow(True)
        for key, color in COLORS.items():
            points = [r for r in subset if r["setting"] == key]
            if not points:
                continue
            x = [int(r["step"]) / 1000 for r in points]
            y = [float(r["success_pct"]) for r in points]
            ax.plot(x, y, marker="o", color=color, ms=4, alpha=0.56, lw=1)
            ax.plot(
                x[2:], [float(r["mean3_pct"]) for r in points[2:]], color=color, lw=2.3
            )
            for u, v in zip(x, y, strict=True):
                if (name, key, int(u * 1000)) in selected:
                    ax.scatter(
                        u,
                        v,
                        facecolors="none",
                        edgecolors=INK,
                        s=68,
                        zorder=4,
                        clip_on=False,
                    )
        ax.set(
            xticks=range(0, 1001, 250),
            xlim=(0, 1020),
            ylim=(-3, 103),
            yticks=range(0, 101, 25),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xlabel("Updates (k)", color=GRAY)
    legend = axes.flat[-1]
    handles = [
        Line2D([], [], lw=3, color=color, label=LABELS[key])
        for key, color in COLORS.items()
        if any(r["setting"] == key for r in rows)
    ]
    handles.extend(
        [
            Line2D(
                [], [], lw=1, marker="o", color=GRAY, alpha=0.65, label="Single rollout"
            ),
            Line2D([], [], lw=2.3, color=GRAY, label="Trailing 3-rollout mean"),
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                markersize=8,
                markerfacecolor="none",
                markeredgecolor=INK,
                label="Checkpoint sent to Fresh",
            ),
        ]
    )
    legend.legend(
        handles=handles,
        loc="center left",
        frameon=False,
        fontsize=12,
        labelspacing=0.8,
    )
    fig.savefig(folder / "curves.png", dpi=160)
    plt.close(fig)


def comparison(folder):
    by_name = {r["environment"]: r for r in read(folder / "comparison.csv")}
    names = [n for n in NAMES if n in by_name]
    height = 2.6 + 0.98 * len(names)
    fig, ax = plt.subplots(figsize=(13, height))
    fig.subplots_adjust(
        left=0.20, right=0.93, bottom=1.05 / height, top=1 - 1.45 / height
    )
    fig.text(
        0.05,
        1 - 0.65 / height,
        "CVAE direct action vs. latent",
        size=21,
        weight="bold",
    )
    fig.text(
        0.05,
        1 - 1.05 / height,
        "Success over 250 episodes per environment  ·  Evaluation seed 777 for action, 12345 for latent  ·  Action bars show ±1 episode SE",
        size=12,
        color=GRAY,
    )
    series = [
        ("latent", "Latent", INK, "D"),
        ("baseline", "Untuned action", COLORS["baseline"], "o"),
        ("small", "Untuned small action", COLORS["double"], "s"),
        ("tuned", "Tuned action", COLORS["half"], "o"),
    ]
    # Scheduler reports have no small-network column.
    series = [s for s in series if s[0] + "_pct" in by_name[names[0]]]
    for i, (key, label, color, marker) in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * 0.69 / len(series)
        values = [float(by_name[n][key + "_pct"] or "nan") for n in names]
        errors = (
            [float(by_name[n][key + "_se_pp"]) for n in names]
            if key != "latent"
            else [0] * len(names)
        )
        y = [i + offset for i in range(len(names))]
        ax.errorbar(
            values,
            y,
            xerr=errors if key != "latent" else None,
            fmt=marker,
            capsize=3,
            color=color,
            label=label,
            ms=7,
            lw=1.6,
        )
        for v, e, h in zip(values, errors, y, strict=True):
            if math.isnan(v):
                ax.text(1.7, h, "no latent score", va="center", size=10, color=GRAY)
                continue
            ax.text(
                v + e + 1.7,
                h,
                f"{v:.1f}",
                ha="left",
                va="center",
                size=10,
                color=color,
                weight="bold",
            )
    ax.set(
        yticks=range(len(names)),
        yticklabels=[NAMES[n] for n in names],
        ylim=(len(names) - 0.5, -0.5),
        xticks=range(0, 101, 20),
        xlim=(-2, 110),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x", color="#dde6ef")
    for i in range(1, len(names), 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#f2f6f9", zorder=-1)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.4 / (height - 2.5)),
        ncol=4,
        frameon=False,
    )
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


def tasks(folder):
    """Compare fresh task scores, reusing the baseline when it won selection."""
    fresh = {name: [] for name in NAMES}
    for row in read(folder / "evaluations.csv"):
        if row["phase"] == "fresh":
            values = [
                float(row[k]) for k in sorted(row) if k.endswith("/success") and row[k]
            ]
            if len(values) != 5:
                raise ValueError(f"Missing task scores for {row['environment']}")
            fresh[row["environment"]].append(values)
    names = [n for n in NAMES if fresh[n]]
    if not names:
        return
    scores = [fresh[n][-1] for n in names]
    changes = [
        [v - b for v, b in zip(fresh[n][-1], fresh[n][0], strict=True)] for n in names
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 2.5 + 0.61 * len(names)), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.96, top=0.70, bottom=0.07, wspace=0.12)
    fig.text(0.05, 0.89, "Fresh action success by task", size=21, weight="bold")
    fig.text(
        0.05,
        0.82,
        "50 episodes per task  ·  Task numbers refer to the official tasks within each environment  ·  Seed 777",
        size=11,
        color=GRAY,
    )
    for ax, title, matrix, colors, low in (
        (axes[0], "Tuned action  (%)", scores, ["#f2f6f9", "#90bddf", "#174277"], 0),
        (
            axes[1],
            "Change from untuned  (pp)",
            changes,
            ["#9a390f", "#f5f6f7", "#00604d"],
            -100,
        ),
    ):
        palette = LinearSegmentedColormap.from_list("tasks", colors)
        ax.imshow(matrix, vmin=low, vmax=100, cmap=palette, aspect="auto")
        ax.set_title(title, weight="bold", loc="left", pad=10)
        ax.set_xticks(range(5), [f"Task {i}" for i in range(1, 6)])
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0, pad=7)
        ax.set_yticks(range(len(names)), [NAMES[n] for n in names])
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                label = f"{value:+.0f}" if low < 0 and value else f"{value:.0f}"
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    weight="bold",
                    color="white" if abs(value) >= 65 else INK,
                )
    fig.savefig(folder / "tasks.png", dpi=150)
    plt.close(fig)


def regularization(folder):
    """Inspect the three environments with a training segment interrupted early."""
    rows = read(folder / "curves.csv")
    names = ("cube_double_play", "cube_triple_play", "puzzle_4x4_play")
    if not all(any(r["environment"] == n for r in rows) for n in names):
        return
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex="col")
    fig.subplots_adjust(
        left=0.10, right=0.97, top=0.78, bottom=0.13, hspace=0.20, wspace=0.30
    )
    fig.text(0.05, 0.92, "Actor regularization during training", size=21, weight="bold")
    fig.text(
        0.05,
        0.87,
        "Environments with an early interruption  ·  10k-step averages at each snapshot  ·  Log scales and ranges vary by panel",
        size=11,
        color=GRAY,
    )
    labels = ("Training KL / target", "Training α", "Q / KL gradient ratio")
    handles = {}
    for col, name in enumerate(names):
        axes[0, col].set_title(NAMES[name], loc="left", pad=10, weight="bold")
        for ax in axes[:, col]:
            ax.grid(axis="y", color="#e1e7ec")
            ax.set_axisbelow(True)
            ax.margins(y=0.12)
        axes[0, col].axhline(1, color=GRAY, linestyle=":", lw=1)
        axes[1, col].set_yscale("log")
        axes[2, col].set_yscale("log")
        axes[2, col].set_xlabel("Updates (k)", color=GRAY)
        for key, color in COLORS.items():
            subset = [
                r for r in rows if r["environment"] == name and r["setting"] == key
            ]
            if not subset:
                continue
            x = [int(r["step"]) / 1000 for r in subset]
            values = (
                [float(r["actor/kl_train"]) / float(r["target_kl"]) for r in subset],
                [float(r["actor/alpha_train"]) for r in subset],
                [float(r["balance/q_to_kl_val"]) for r in subset],
            )
            for ax, y in zip(axes[:, col], values, strict=True):
                (handles[key],) = ax.plot(x, y, color=color, lw=2, marker="o", ms=4)
    for ax, label in zip(axes[:, 0], labels, strict=True):
        ax.set_ylabel(label)
    fig.legend(
        handles.values(),
        [LABELS[k] for k in handles],
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.savefig(folder / "regularization.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#dae2e8",
            "xtick.color": GRAY,
            "ytick.color": INK,
            "ytick.major.size": 0,
            "text.color": INK,
            "axes.titlecolor": INK,
            "font.size": 11,
        }
    )
    if (folder / "curves.csv").exists():
        curves(folder)
        regularization(folder)
    if (folder / "comparison.csv").exists():
        comparison(folder)
    if (folder / "evaluations.csv").exists():
        tasks(folder)
