"""Figures for the report and poster. Run from the repo root after the seed runs:

    python src/figures.py            # writes figures/*.png (300 dpi) and *.pdf
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("figures")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIRECTION_COLOR = {"A_to_B": "#257de0", "B_to_A": "#f47230"}
DIRECTION_LABEL = {"A_to_B": "Train A, deploy at B", "B_to_A": "Train B, deploy at A"}
MODEL_LABEL = {"lgbm": "LightGBM", "gru": "GRU", "winner": "Challenge winner"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 18, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
})


def transfer_dumbbell(summary_csv="phase2/seeds/summary.csv"):
    """Result 1: the source hospital's own test split (open circle) against the other
    hospital (filled circle), same threshold, mean and SD over five seeds."""
    s = pd.read_csv(summary_csv)
    s = s[s.variant == "full"]
    rows = [(d, m) for d in ["A_to_B", "B_to_A"] for m in ["lgbm", "gru", "winner"]]
    y = np.array([0, 1, 2, 3.6, 4.6, 5.6])[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    panels = [("alerts_per_patient_day", "Alerts per patient-day", 1, "{:.1f}", 0.8),
              ("case_sensitivity", "Septic patients caught (%)", 100, "{:.0f}%", 5)]
    for ax, (metric, title, scale, fmt, close_gap) in zip(axes, panels):
        for yi, (d, m) in zip(y, rows):
            src = s[(s.direction == d) & (s.model == m) & (s.role == "test")].iloc[0]
            ext = s[(s.direction == d) & (s.model == m) & (s.role == "external")].iloc[0]
            a, b = src[f"{metric}_mean"] * scale, ext[f"{metric}_mean"] * scale
            sa, sb = src[f"{metric}_std"] * scale, ext[f"{metric}_std"] * scale
            c = DIRECTION_COLOR[d]
            ax.annotate("", xy=(b, yi), xytext=(a, yi),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5, mutation_scale=22,
                                        shrinkA=9, shrinkB=9))
            ax.errorbar([a, b], [yi, yi], xerr=[sa, sb], fmt="none", ecolor=c, elinewidth=1.5,
                        capsize=5, alpha=0.55, zorder=2)
            ax.scatter([a], [yi], s=190, facecolor="white", edgecolor=c, linewidth=2.5, zorder=3)
            ax.scatter([b], [yi], s=190, facecolor=c, edgecolor="white", linewidth=2, zorder=4)
            # value labels above each point; spread them apart when the points are close
            close = abs(b - a) < close_gap
            ha_a, ha_b = ("right", "left") if (close and a <= b) else \
                ("left", "right") if close else ("center", "center")
            ax.text(a, yi + 0.33, fmt.format(a), ha=ha_a, va="bottom", fontsize=15, color=INK2)
            ax.text(b, yi + 0.33, fmt.format(b), ha=ha_b, va="bottom", fontsize=15,
                    color=INK, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=21, fontweight="bold", pad=14)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.7, 6.3)
    axes[0].set_xlim(0, 10.5)
    axes[1].set_xlim(40, 100)
    axes[0].set_yticks(y, [MODEL_LABEL[m] for _, m in rows])
    for d, yy in [("A_to_B", 6.05), ("B_to_A", 2.45)]:
        axes[0].text(-0.02, yy, DIRECTION_LABEL[d], transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontsize=18, fontweight="bold",
                     color=DIRECTION_COLOR[d])

    handles = [plt.scatter([], [], s=190, facecolor="white", edgecolor=INK2, linewidth=2.5),
               plt.scatter([], [], s=190, facecolor=INK2, edgecolor="white")]
    fig.legend(handles, ["Training hospital (held-out test)", "Other hospital, same threshold"],
               loc="lower center", ncol=2, frameon=False, fontsize=17, bbox_to_anchor=(0.55, -0.04))
    fig.text(0.55, -0.1, "Threshold chosen on the training hospital's validation split. "
             "Mean ± SD over 5 seeds, all features.", ha="center", fontsize=14, color=INK2)
    return fig


def utility_hides_tradeoff(summary_csv="phase2/seeds/summary.csv", direction="A_to_B"):
    """Result 2: at the deployment hospital, ranking models by Challenge utility and by the
    share of septic patients caught gives opposite orders. Mean and SD over five seeds."""
    s = pd.read_csv(summary_csv)
    s = s[(s.variant == "full") & (s.direction == direction) & (s.role == "external")]
    models = ["winner", "lgbm", "gru"]
    s = s.set_index("model").loc[models]
    c = DIRECTION_COLOR[direction]
    y = np.arange(len(models))[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    panels = [("challenge_utility", "Challenge utility", 1, "{:.2f}", (0, 0.4)),
              ("case_sensitivity", "Septic patients caught", 100, "{:.0f}%", (0, 100)),
              ("alerts_per_patient_day", "Alerts per patient-day", 1, "{:.1f}", (0, 5))]
    for ax, (metric, title, scale, fmt, lim) in zip(axes, panels):
        mean = s[f"{metric}_mean"].to_numpy() * scale
        sd = s[f"{metric}_std"].to_numpy() * scale
        ax.barh(y, mean, height=0.56, color=c, edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(mean, y, xerr=sd, fmt="none", ecolor=INK, elinewidth=1.4, capsize=5, zorder=3)
        for yi, m, e in zip(y, mean, sd):
            ax.text(m + e + 0.025 * lim[1], yi, fmt.format(m), va="center", fontsize=17,
                    fontweight="bold")
        ax.set_xlim(*lim)
        ax.set_title(title, loc="left", fontsize=21, fontweight="bold", pad=12)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [MODEL_LABEL[m] for m in models])
    fig.text(0.5, -0.06, f"{DIRECTION_LABEL[direction]}: each model at its A-validation threshold, "
             "evaluated at B. Mean ± SD over 5 seeds, all features.",
             ha="center", fontsize=14, color=INK2)
    return fig


def result2_table(summary_csv="phase2/seeds/summary.csv", direction="A_to_B"):
    """Result 2 as a table: models at the deployment hospital, mean ± SD over five seeds.
    The best value in each column is bold (highest, except lowest for alert volume)."""
    s = pd.read_csv(summary_csv)
    s = s[(s.variant == "full") & (s.direction == direction) & (s.role == "external")]
    models = ["winner", "lgbm", "gru"]
    s = s.set_index("model").loc[models]
    cols = [("auroc", "AUROC", 1, "{:.3f} ± {:.3f}", max),
            ("challenge_utility", "Challenge\nutility", 1, "{:.3f} ± {:.3f}", max),
            ("case_sensitivity", "Septic patients\ncaught on time", 100, "{:.1f}% ± {:.1f}", max),
            ("alerts_per_patient_day", "Alerts per\npatient-day", 1, "{:.2f} ± {:.2f}", min)]
    fig, ax = plt.subplots(figsize=(16, 3.6))
    ax.axis("off")
    xs = [0.0, 0.24, 0.45, 0.655, 0.85]
    ys = [0.82, 0.55, 0.33, 0.11]
    ax.text(xs[0], ys[0], "Model", fontsize=19, fontweight="bold", va="center")
    for x, (_, head, *_rest) in zip(xs[1:], cols):
        ax.text(x + 0.08, ys[0], head, fontsize=19, fontweight="bold", va="center", ha="center")
    ax.plot([0, 1], [0.68, 0.68], color=INK, lw=1.5, transform=ax.transAxes)
    for y, m in zip(ys[1:], models):
        ax.text(xs[0], y, MODEL_LABEL[m], fontsize=19, va="center")
    for x, (metric, _, scale, fmt, best_fn) in zip(xs[1:], cols):
        means = s[f"{metric}_mean"] * scale
        best = best_fn(means)
        for y, m in zip(ys[1:], models):
            mean, sd = means[m], s.loc[m, f"{metric}_std"] * scale
            ax.text(x + 0.08, y, fmt.format(mean, sd), fontsize=19, va="center", ha="center",
                    fontweight="bold" if mean == best else "normal",
                    color=INK if mean == best else INK2)
    ax.plot([0, 1], [-0.02, -0.02], color=INK, lw=1.5, transform=ax.transAxes)
    ax.set_xlim(0, 1); ax.set_ylim(-0.05, 0.95)
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    fig = transfer_dumbbell()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"result1_transfer.{ext}", dpi=300, bbox_inches="tight")
    fig = utility_hides_tradeoff()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"result2_utility_vs_patients.{ext}", dpi=300, bbox_inches="tight")
    fig = result2_table()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"result2_table.{ext}", dpi=300, bbox_inches="tight")
    print("wrote figures/result1_transfer, result2_utility_vs_patients, result2_table (.png, .pdf)")


if __name__ == "__main__":
    main()
